// SPDX-License-Identifier: Apache-2.0
// 1CatRT 2.0.0 — The output of one stage on its way to the next over a socket, through CPU RAM on both
// sides. The later stage opens the connection, on the port of the control connection. So the stage before
// it may sit in a virtual machine that reaches nothing outside, and the two need no common NCCL.

use std::io::{Read, Write};
use std::net::{Shutdown, TcpStream};
use std::sync::mpsc as std_mpsc;
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use anyhow::{Context, Result, anyhow, bail, ensure};
use r80_models::blocks::StageSender;
use r80_ops::mem as ops_mem;
use r80_ops::{DeviceMutPtr, DevicePtr, Event, OnecatStream, PinnedBuf, Session};
use tracing::{error, info, warn};

use super::stage_address::{StageListener, connect_with_retry, send_at_once};
use super::wire::{TAG_HELLO, read_frame, write_frame};

/// Before a port forward has somebody behind it, connections open and close again.
const JOIN_WINDOW: Duration = Duration::from_secs(600);
const RETRY: Duration = Duration::from_secs(1);
/// How long somebody on the port has to say what they want.
const GREETING: Duration = Duration::from_secs(10);

/// Sent by stage 0 instead of NCCL's ids: open a second connection for the data.
pub(super) const TAG_TCP_LINK: u8 = 8;
const TAG_TCP_LINK_HELLO: u8 = 9;

const PIECE_BYTES: usize = 4 << 20;
/// Together they hold the output of 4,096 tokens, so that the thread that sends goes on at once.
const PIECES: usize = 16;
/// In front of every message: its number and its length.
const HEAD_BYTES: usize = 64;

/// Tells stage 0 who this is and returns its first answer.
pub(super) fn join_master(master: &str, hello: &[u8]) -> Result<(TcpStream, u8, Vec<u8>)> {
    join_within(master, hello, JOIN_WINDOW)
}

fn join_within(master: &str, hello: &[u8], window: Duration) -> Result<(TcpStream, u8, Vec<u8>)> {
    let deadline = Instant::now() + window;
    loop {
        let left = deadline.saturating_duration_since(Instant::now());
        let mut wire = connect_with_retry(master, left)?;
        send_at_once(&wire);
        let answer = write_frame(&mut wire, TAG_HELLO, hello).and_then(|()| read_frame(&mut wire));
        match answer {
            Ok((tag, payload)) => return Ok((wire, tag, payload)),
            Err(e) if Instant::now() + RETRY < deadline => {
                info!(error = %e, "stage 0 is not there yet");
                thread::sleep(RETRY);
            }
            Err(e) => return Err(e.context(format!("stage 0 at {master} does not answer"))),
        }
    }
}

/// Stage 0's end of the link to stage 1, whose control connection is `control`.
pub(super) fn accept_link(listener: &StageListener, control: &mut TcpStream) -> Result<TcpStream> {
    write_frame(control, TAG_TCP_LINK, &[])?;
    loop {
        let (mut wire, from) = listener.accept()?;
        wire.set_read_timeout(Some(GREETING))?;
        match read_frame(&mut wire) {
            Ok((TAG_TCP_LINK_HELLO, _)) => {
                wire.set_read_timeout(None)?;
                send_at_once(&wire);
                info!(%from, "the next stage opened its link");
                return Ok(wire);
            }
            _ => warn!(%from, "not the next stage on the pipeline port"),
        }
    }
}

/// Stage 1's end, after stage 0 asked for it.
pub(super) fn open_link(master: &str) -> Result<TcpStream> {
    let mut wire = connect_with_retry(master, GREETING)?;
    send_at_once(&wire);
    write_frame(&mut wire, TAG_TCP_LINK_HELLO, &[])?;
    Ok(wire)
}

fn head(number: u64, bytes: usize) -> [u8; HEAD_BYTES] {
    let mut head = [0; HEAD_BYTES];
    head[..8].copy_from_slice(&number.to_le_bytes());
    head[8..16].copy_from_slice(&(bytes as u64).to_le_bytes());
    head
}

/// Both stages count the messages and know their lengths. If they disagree, one took another step.
fn read_head(wire: &mut impl Read, number: u64, bytes: usize) -> Result<()> {
    let mut got = [0; HEAD_BYTES];
    wire.read_exact(&mut got)
        .context("the stage before closed the link")?;
    if got != head(number, bytes) {
        let word = |at: usize| got[at..].first_chunk().map(|b| u64::from_le_bytes(*b));
        bail!(
            "expected message {number} of {bytes} bytes from the stage before, got {:?} of {:?}",
            word(0),
            word(8)
        );
    }
    Ok(())
}

/// A part of a message in CPU RAM, behind room for its head.
struct Piece {
    host: PinnedBuf<u8>,
    /// The last copy to or from the card.
    copied: Event,
}

impl Piece {
    fn new(sess: &Session) -> Result<Self> {
        Ok(Self {
            host: PinnedBuf::zeroed(HEAD_BYTES + PIECE_BYTES)?,
            copied: Event::new(sess, false)?,
        })
    }
}

struct Filled {
    piece: Piece,
    bytes: usize,
    /// The length of the message that starts here.
    message: Option<usize>,
}

pub(super) struct TcpSender {
    empty: std_mpsc::Receiver<Piece>,
    filled: Option<std_mpsc::Sender<Filled>>,
    wire: TcpStream,
    writer: Option<JoinHandle<()>>,
}

impl TcpSender {
    pub(super) fn new(sess: &Session, wire: TcpStream) -> Result<Self> {
        let (empty_tx, empty) = std_mpsc::channel();
        let (filled, filled_rx) = std_mpsc::channel();
        for _ in 0..PIECES {
            empty_tx
                .send(Piece::new(sess)?)
                .map_err(|_| anyhow!("no room for pieces"))?;
        }
        let mut out = wire.try_clone()?;
        let writer = thread::Builder::new()
            .name("onecat-stage-send".into())
            .spawn(move || {
                if let Err(e) = write_pieces(&mut out, &filled_rx, &empty_tx) {
                    error!(error = %e, "sending to the next stage failed");
                }
            })
            .context("no thread for the link to the next stage")?;
        Ok(Self {
            empty,
            filled: Some(filled),
            wire,
            writer: Some(writer),
        })
    }
}

fn write_pieces(
    wire: &mut TcpStream,
    filled: &std_mpsc::Receiver<Filled>,
    empty: &std_mpsc::Sender<Piece>,
) -> Result<()> {
    let mut number = 0;
    while let Ok(mut next) = filled.recv() {
        next.piece.copied.sync()?;
        let host = next.piece.host.as_mut_slice();
        let mut from = HEAD_BYTES;
        if let Some(bytes) = next.message {
            host[..HEAD_BYTES].copy_from_slice(&head(number, bytes));
            number += 1;
            from = 0;
        }
        wire.write_all(&host[from..HEAD_BYTES + next.bytes])?;
        if empty.send(next.piece).is_err() {
            break;
        }
    }
    Ok(())
}

impl StageSender for TcpSender {
    fn send(&self, from: DevicePtr, bytes: usize, stream: OnecatStream) -> Result<()> {
        let down = || anyhow!("the link to the next stage is down");
        let filled = self.filled.as_ref().ok_or_else(down)?;
        for at in (0..bytes).step_by(PIECE_BYTES) {
            let mut piece = self.empty.recv().map_err(|_| down())?;
            let part = PIECE_BYTES.min(bytes - at);
            let to = &mut piece.host.as_mut_slice()[HEAD_BYTES..HEAD_BYTES + part];
            ops_mem::memcpy_d2h_slice_async(to, from.byte_add(at), stream)?;
            piece.copied.record(stream)?;
            let next = Filled {
                piece,
                bytes: part,
                message: (at == 0).then_some(bytes),
            };
            filled.send(next).map_err(|_| down())?;
        }
        Ok(())
    }
}

impl Drop for TcpSender {
    fn drop(&mut self) {
        self.filled = None;
        let _ = self.wire.shutdown(Shutdown::Both);
        if let Some(writer) = self.writer.take() {
            let _ = writer.join();
        }
    }
}

pub(super) struct TcpReceiver {
    wire: TcpStream,
    pieces: Vec<Piece>,
    next: usize,
    number: u64,
}

impl TcpReceiver {
    pub(super) fn new(sess: &Session, wire: TcpStream) -> Result<Self> {
        Ok(Self {
            wire,
            pieces: (0..PIECES)
                .map(|_| Piece::new(sess))
                .collect::<Result<_>>()?,
            next: 0,
            number: 0,
        })
    }

    /// Shutting this down ends a `recv` that waits.
    pub(super) fn wire(&self) -> Result<TcpStream> {
        Ok(self.wire.try_clone()?)
    }

    /// Waits for the next message. What `stream` gets afterwards finds it at `to`.
    pub(super) fn recv(
        &mut self,
        to: DeviceMutPtr,
        bytes: usize,
        stream: OnecatStream,
    ) -> Result<()> {
        ensure!(bytes > 0, "an empty message between stages");
        read_head(&mut self.wire, self.number, bytes)?;
        self.number += 1;
        for at in (0..bytes).step_by(PIECE_BYTES) {
            let piece = &mut self.pieces[self.next];
            self.next = (self.next + 1) % PIECES;
            piece.copied.sync()?;
            let part = &mut piece.host.as_mut_slice()[..PIECE_BYTES.min(bytes - at)];
            self.wire
                .read_exact(part)
                .context("the stage before closed the link")?;
            ops_mem::memcpy_h2d_slice_async(to.byte_add(at), part, stream)?;
            piece.copied.record(stream)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use std::net::TcpListener;

    use super::*;

    fn listen() -> (StageListener, String) {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let address = format!("tcp://{}", listener.local_addr().unwrap());
        (StageListener::Tcp(listener), address)
    }

    #[test]
    fn a_message_must_be_the_one_that_was_expected() {
        let sent = head(7, 98_304);
        read_head(&mut sent.as_slice(), 7, 98_304).unwrap();
        for (number, bytes) in [(8, 98_304), (7, 12_288)] {
            let e = read_head(&mut sent.as_slice(), number, bytes).unwrap_err();
            assert!(e.to_string().contains("got Some(7) of Some(98304)"), "{e}");
        }
        assert!(read_head(&mut &sent[..20], 7, 98_304).is_err());
    }

    #[test]
    fn a_stage_joins_through_a_port_that_is_not_ready_and_opens_its_link() {
        let (listener, address) = listen();
        let first = thread::spawn(move || {
            // What a port forward does while nobody listens behind it.
            drop(listener.accept().unwrap());
            let (mut control, _) = listener.accept().unwrap();
            let hello = read_frame(&mut control).unwrap();
            let link = accept_link(&listener, &mut control).unwrap();
            (hello, control, link)
        });
        let (_control, tag, payload) = join_master(&address, &[1, 2, 3]).unwrap();
        assert_eq!((tag, payload.len()), (TAG_TCP_LINK, 0));
        // Somebody else on the port does not end up as the link.
        let mut other = connect_with_retry(&address, GREETING).unwrap();
        write_frame(&mut other, TAG_HELLO, &[]).unwrap();
        let mut link = open_link(&address).unwrap();
        let (hello, _control, mut theirs) = first.join().unwrap();
        assert_eq!(hello, (TAG_HELLO, vec![1, 2, 3]));
        theirs.write_all(&head(0, 5)).unwrap();
        read_head(&mut link, 0, 5).unwrap();
    }

    #[test]
    fn nobody_waits_for_a_stage_0_that_never_answers() {
        let (listener, address) = listen();
        thread::spawn(move || {
            while let Ok((wire, _)) = listener.accept() {
                drop(wire);
            }
        });
        let started = Instant::now();
        let e = join_within(&address, &[], Duration::from_millis(1500)).unwrap_err();
        assert!(e.to_string().contains("does not answer"), "{e}");
        assert!(started.elapsed() < Duration::from_secs(5));
    }

    /// Run with `ONECAT_STAGE_0=vsock://0:29500` in a virtual machine and with
    /// `ONECAT_STAGE_1=vsock://CID:29500` on its host: they join, then messages of a verify step
    /// and of a prompt chunk cross without a GPU.
    #[test]
    #[ignore = "needs a virtual machine"]
    fn two_machines_join_and_send() -> Result<()> {
        const MESSAGES: [(usize, usize); 2] = [(98_304, 500), (50_331_648, 10)];
        if let Ok(master) = std::env::var("ONECAT_STAGE_0") {
            let listener = StageListener::bind(Some(&master))?;
            let (mut control, _) = listener.accept()?;
            let hello = read_frame(&mut control)?;
            ensure!(hello == (TAG_HELLO, vec![1, 2, 3]), "{hello:?}");
            let mut wire = accept_link(&listener, &mut control)?;
            for (bytes, times) in MESSAGES {
                let data: Vec<u8> = (0..bytes).map(|i| (i * 7 + i / 251) as u8).collect();
                for number in 0..times {
                    wire.write_all(&head(number as u64, bytes))?;
                    wire.write_all(&data)?;
                    ensure!(read_frame(&mut control)?.0 == TAG_HELLO);
                }
            }
            return Ok(());
        }
        let master = std::env::var("ONECAT_STAGE_1")?;
        let (mut control, tag, _) = join_master(&master, &[1, 2, 3])?;
        ensure!(tag == TAG_TCP_LINK, "{tag}");
        let mut wire = open_link(&master)?;
        for (bytes, times) in MESSAGES {
            let mut data = vec![0u8; bytes];
            let mut took = Vec::with_capacity(times);
            for number in 0..times {
                let started = Instant::now();
                read_head(&mut wire, number as u64, bytes)?;
                wire.read_exact(&mut data)?;
                took.push(started.elapsed().as_secs_f64() * 1000.0);
                write_frame(&mut control, TAG_HELLO, &[])?;
            }
            let right = data
                .iter()
                .enumerate()
                .all(|(i, &b)| b == (i * 7 + i / 251) as u8);
            ensure!(right, "{bytes} bytes changed on the way");
            took.sort_by(f64::total_cmp);
            println!(
                "{bytes} bytes and an answer in {:.3} ms (median)",
                took[times / 2]
            );
        }
        Ok(())
    }

    /// Messages of a verify step, of a long one and of a prompt chunk, and how long each takes.
    #[test]
    #[ignore = "needs a GPU"]
    fn messages_arrive_whole_gpu() -> Result<()> {
        let (listener, address) = listen();
        let sessions = [Session::new(0)?, Session::new(0)?];
        let out = open_link(&address)?;
        let (incoming, _) = listener.accept()?;
        let mut incoming = incoming;
        read_frame(&mut incoming)?;
        let sender = TcpSender::new(&sessions[0], out)?;
        let mut receiver = TcpReceiver::new(&sessions[1], incoming)?;
        let (s, r) = (sessions[0].compute_stream(), sessions[1].compute_stream());
        for bytes in [98_304, 98_304, PIECE_BYTES + 4, 50_331_648, 98_304] {
            let words: Vec<u32> = (0..bytes / 4)
                .map(|i| (i as u32).wrapping_mul(2_654_435_761) ^ bytes as u32)
                .collect();
            let from = sessions[0].alloc_buffer(bytes)?;
            from.copy_from_host_slice(&words, s)?;
            ops_mem::stream_sync(s)?;
            let to = sessions[1].alloc_zeroed(bytes, r)?;
            let mut best = f64::MAX;
            for _ in 0..20 {
                ops_mem::memset_async(DeviceMutPtr::from_buf(&to), 0, bytes, r)?;
                ops_mem::stream_sync(r)?;
                let started = Instant::now();
                sender.send(DevicePtr::from_buf(&from), bytes, s)?;
                receiver.recv(DeviceMutPtr::from_buf(&to), bytes, r)?;
                ops_mem::stream_sync(r)?;
                best = best.min(started.elapsed().as_secs_f64() * 1000.0);
                let got: Vec<u32> =
                    ops_mem::read_device_vec(DevicePtr::from_buf(&to), bytes / 4, r)?;
                ensure!(got == words, "{bytes} bytes changed on the way");
            }
            println!("{bytes} bytes in {best:.3} ms");
        }
        Ok(())
    }
}
