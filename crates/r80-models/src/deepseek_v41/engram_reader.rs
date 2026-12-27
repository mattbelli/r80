// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Engram rows of decode rounds: a few threads that wake up, with the drive, just before a round asks.
//
// A round of new text needs about 100 scattered rows per table before the GPUs can go on. After
// 10 ms without work the drive takes 0.4 ms for its first answer, and waking a large thread pool
// takes as long again. Rounds come at a steady pace, so both are woken 1 ms ahead.

use std::collections::VecDeque;
use std::fs::File;
use std::os::unix::fs::FileExt;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError, Weak};
use std::time::{Duration, Instant};

use anyhow::{Context, Result};

use super::types::DSV41_ENGRAM_ROW_BYTES;

const THREADS: usize = 8;
/// How long before the expected round the threads and the drive wake up.
const LEAD: Duration = Duration::from_millis(1);
/// How long the threads wait awake for a round that is late.
const LINGER: Duration = Duration::from_micros(2500);
/// Longer pauses are not the pace of a running answer.
const MAX_PACE: Duration = Duration::from_millis(80);
const PACE_ROUNDS: usize = 4;

type Task = Box<dyn FnOnce() + Send>;

#[derive(Default)]
struct Schedule {
    /// Tasks of the first Engram layer, which the GPUs reach first, then all others.
    urgent: VecDeque<Task>,
    later: VecDeque<Task>,
    last_round: Option<Instant>,
    pace: VecDeque<Duration>,
    alarm: Option<Alarm>,
}

struct Alarm {
    at: Instant,
    file: Arc<File>,
    /// Rows all over the table: at least one of them is hardly ever in memory.
    rows: [u64; 4],
}

struct Shared {
    schedule: Mutex<Schedule>,
    changed: Condvar,
    queued: AtomicUsize,
    /// Microseconds after `start` until which idle threads stay awake.
    awake_until: AtomicU64,
    start: Instant,
    closed: AtomicBool,
}

pub(super) struct RoundReader(Arc<Shared>);

/// Rows of one table for one round, read in shares by whichever threads are free.
struct Burst {
    file: Arc<File>,
    ids: Vec<u64>,
    shares: Vec<Mutex<std::io::Result<Vec<u8>>>>,
    next: AtomicUsize,
    done: AtomicUsize,
}

impl RoundReader {
    /// One reader for all tables: they are on the same drive and must not compete.
    pub(super) fn shared() -> Result<Arc<Self>> {
        static READER: Mutex<Weak<RoundReader>> = Mutex::new(Weak::new());
        let mut slot = READER.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(reader) = slot.upgrade() {
            return Ok(reader);
        }
        let shared = Arc::new(Shared {
            schedule: Mutex::default(),
            changed: Condvar::new(),
            queued: AtomicUsize::new(0),
            awake_until: AtomicU64::new(0),
            start: Instant::now(),
            closed: AtomicBool::new(false),
        });
        let reader = Arc::new(Self(shared));
        for t in 0..THREADS {
            let shared = Arc::clone(&reader.0);
            std::thread::Builder::new()
                .name(format!("engram-round-{t}"))
                .spawn(move || shared.work())
                .context("cannot start an Engram reader thread")?;
        }
        *slot = Arc::downgrade(&reader);
        Ok(reader)
    }

    /// Notes that round number `round` starts now and sets the alarm for the next one. Reading a
    /// few rows of `file`, which has `rows`, wakes the drive then.
    pub(super) fn round_started(&self, file: &Arc<File>, rows: u64, round: u64) {
        let now = Instant::now();
        let mut s = self.0.lock();
        let gap = s.last_round.replace(now).map(|last| now - last);
        match gap {
            Some(gap) if gap <= MAX_PACE => {
                s.pace.push_back(gap);
                if s.pace.len() > PACE_ROUNDS {
                    s.pace.pop_front();
                }
            }
            _ => s.pace.clear(),
        }
        s.alarm = s.pace.iter().min().map(|&pace| Alarm {
            at: now + pace.saturating_sub(LEAD),
            file: Arc::clone(file),
            rows: std::array::from_fn(|i| {
                let k = round.wrapping_mul(4).wrapping_add(i as u64);
                k.wrapping_mul(0x9E37_79B9_7F4A_7C15) % rows.max(1)
            }),
        });
    }

    pub(super) fn submit(&self, urgent: bool, task: impl FnOnce() + Send + 'static) {
        self.0.push(urgent, [Box::new(task) as Task]);
    }

    /// Reads `ids` into `raw` in order. Every thread announces its share to the kernel first, so
    /// the drive works on all rows at once. The caller reads along.
    pub(super) fn read_rows(
        &self,
        urgent: bool,
        file: &Arc<File>,
        ids: &[u64],
        raw: &mut [u8],
    ) -> Result<()> {
        if ids.is_empty() {
            return Ok(());
        }
        let shares = ids.len().div_ceil(4).clamp(1, THREADS);
        let burst = Arc::new(Burst {
            file: Arc::clone(file),
            ids: ids.to_vec(),
            shares: (0..shares).map(|_| Mutex::new(Err(unread()))).collect(),
            next: AtomicUsize::new(0),
            done: AtomicUsize::new(0),
        });
        if shares > 1 {
            let help = (1..shares).map(|_| {
                let burst = Arc::clone(&burst);
                Box::new(move || {
                    burst.read_share();
                }) as Task
            });
            self.0.push(urgent, help);
        }
        while burst.read_share() {}
        while burst.done.load(Ordering::Acquire) < shares {
            std::hint::spin_loop();
        }
        let per = ids.len().div_ceil(shares) * DSV41_ENGRAM_ROW_BYTES;
        for (out, share) in raw.chunks_mut(per).zip(&burst.shares) {
            let mut share = share.lock().unwrap_or_else(PoisonError::into_inner);
            let rows = std::mem::replace(&mut *share, Err(unread()))?;
            out.copy_from_slice(&rows);
        }
        Ok(())
    }
}

impl Drop for RoundReader {
    fn drop(&mut self) {
        self.0.closed.store(true, Ordering::Release);
        drop(self.0.lock());
        self.0.changed.notify_all();
    }
}

fn unread() -> std::io::Error {
    std::io::Error::other("an Engram reader thread stopped before its rows were read")
}

/// Counts a share as done even if its reader panics, so that the caller gets an error and does
/// not wait forever.
struct Done<'a>(&'a AtomicUsize);

impl Drop for Done<'_> {
    fn drop(&mut self) {
        self.0.fetch_add(1, Ordering::Release);
    }
}

impl Burst {
    /// Reads the next free share; false if there is none.
    fn read_share(&self) -> bool {
        let i = self.next.fetch_add(1, Ordering::Relaxed);
        let Some(slot) = self.shares.get(i) else {
            return false;
        };
        let _done = Done(&self.done);
        let per = self.ids.len().div_ceil(self.shares.len());
        let ids = self.ids.chunks(per).nth(i).unwrap_or(&[]);
        let at = |id: u64| id * DSV41_ENGRAM_ROW_BYTES as u64;
        for &id in ids {
            r80_ops::host::fadvise_willneed(
                &self.file,
                at(id) as i64,
                DSV41_ENGRAM_ROW_BYTES as i64,
            );
        }
        let mut rows = vec![0u8; ids.len() * DSV41_ENGRAM_ROW_BYTES];
        let read = rows
            .chunks_mut(DSV41_ENGRAM_ROW_BYTES)
            .zip(ids)
            .try_for_each(|(out, &id)| self.file.read_exact_at(out, at(id)));
        *slot.lock().unwrap_or_else(PoisonError::into_inner) = read.map(|()| rows);
        true
    }
}

impl Shared {
    fn lock(&self) -> MutexGuard<'_, Schedule> {
        self.schedule.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn push(&self, urgent: bool, tasks: impl IntoIterator<Item = Task>) {
        let mut s = self.lock();
        let queue = if urgent { &mut s.urgent } else { &mut s.later };
        let before = queue.len();
        queue.extend(tasks);
        self.queued
            .fetch_add(queue.len() - before, Ordering::Release);
        drop(s);
        self.changed.notify_all();
    }

    fn work(&self) {
        while !self.closed.load(Ordering::Acquire) {
            if self.queued.load(Ordering::Acquire) > 0 {
                let mut s = self.lock();
                let task = s.urgent.pop_front().or_else(|| s.later.pop_front());
                drop(s);
                if let Some(task) = task {
                    self.queued.fetch_sub(1, Ordering::Relaxed);
                    task();
                }
            } else if (self.start.elapsed().as_micros() as u64)
                < self.awake_until.load(Ordering::Relaxed)
            {
                std::hint::spin_loop();
            } else {
                self.sleep();
            }
        }
    }

    /// Sleeps until there is a task or the alarm rings. The thread that takes the alarm wakes the
    /// drive; the others notice the alarm on their own.
    fn sleep(&self) {
        let mut s = self.lock();
        if self.queued.load(Ordering::Acquire) > 0 || self.closed.load(Ordering::Acquire) {
            return;
        }
        let now = Instant::now();
        match s.alarm.take_if(|alarm| alarm.at <= now) {
            Some(alarm) => {
                let until = self.start.elapsed() + LEAD + LINGER;
                self.awake_until
                    .store(until.as_micros() as u64, Ordering::Relaxed);
                drop(s);
                self.changed.notify_all();
                for row in alarm.rows {
                    let at = row * DSV41_ENGRAM_ROW_BYTES as u64;
                    let len = DSV41_ENGRAM_ROW_BYTES as i64;
                    r80_ops::host::fadvise_willneed(&alarm.file, at as i64, len);
                }
            }
            None => {
                let nap = s
                    .alarm
                    .as_ref()
                    .map_or(Duration::from_secs(3600), |a| a.at - now);
                drop(self.changed.wait_timeout(s, nap));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn table(tag: &str, rows: u64) -> (Arc<File>, std::path::PathBuf) {
        let path = std::env::temp_dir().join(format!(
            "onecat_engram_reader_{}_{tag}.rows",
            std::process::id()
        ));
        let mut raw = vec![0u8; rows as usize * DSV41_ENGRAM_ROW_BYTES];
        for (id, row) in raw.chunks_mut(DSV41_ENGRAM_ROW_BYTES).enumerate() {
            row.fill((id % 251) as u8);
            row[..8].copy_from_slice(&(id as u64).to_le_bytes());
        }
        std::fs::write(&path, raw).unwrap();
        (Arc::new(File::open(&path).unwrap()), path)
    }

    fn check(reader: &RoundReader, file: &Arc<File>, ids: &[u64]) {
        let mut raw = vec![0u8; ids.len() * DSV41_ENGRAM_ROW_BYTES];
        reader.read_rows(true, file, ids, &mut raw).unwrap();
        for (row, &id) in raw.chunks(DSV41_ENGRAM_ROW_BYTES).zip(ids) {
            assert_eq!(row[..8], id.to_le_bytes());
            assert!(row[8..].iter().all(|&b| b == (id % 251) as u8));
        }
    }

    #[test]
    fn rows_arrive_in_order_for_every_size_and_from_both_queues() {
        let (file, path) = table("order", 4096);
        let reader = RoundReader::shared().unwrap();
        for n in [1u64, 2, 3, 4, 5, 8, 31, 32, 33, 100, 144, 1000] {
            let ids: Vec<u64> = (0..n).map(|i| (i * 2654435761) % 4096).collect();
            check(&reader, &file, &ids);
        }
        // As the engine uses it: two tables per round, each from a task of its own.
        let (tx, rx) = std::sync::mpsc::channel();
        for round in 0..200u64 {
            reader.round_started(&file, 4096, round);
            for urgent in [true, false] {
                let (r, f, tx) = (Arc::clone(&reader), Arc::clone(&file), tx.clone());
                reader.submit(urgent, move || {
                    let ids: Vec<u64> = (0..100).map(|i| (round * 131 + i * 37) % 4096).collect();
                    check(&r, &f, &ids);
                    tx.send(()).unwrap();
                });
            }
            for _ in 0..2 {
                rx.recv_timeout(Duration::from_secs(10)).unwrap();
            }
        }
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn no_rows_are_no_work_and_a_panicking_reader_still_counts() {
        let (file, path) = table("lost", 8);
        let reader = RoundReader::shared().unwrap();
        reader.read_rows(true, &file, &[], &mut []).unwrap();
        reader.round_started(&file, 0, 1);

        let done = AtomicUsize::new(0);
        let panicked = std::thread::scope(|s| {
            s.spawn(|| {
                let _done = Done(&done);
                panic!("reader stops here");
            })
            .join()
            .is_err()
        });
        assert!(panicked);
        assert_eq!(done.load(Ordering::Acquire), 1);
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn missing_rows_are_an_error() {
        let (file, path) = table("short", 8);
        let reader = RoundReader::shared().unwrap();
        let mut raw = vec![0u8; 6 * DSV41_ENGRAM_ROW_BYTES];
        let ids = [0, 1, 2, 3, 4, 999];
        assert!(reader.read_rows(false, &file, &ids, &mut raw).is_err());
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn alarm_follows_the_pace_and_stops_with_the_answer() {
        let (file, path) = table("pace", 8);
        let s = Shared {
            schedule: Mutex::default(),
            changed: Condvar::new(),
            queued: AtomicUsize::new(0),
            awake_until: AtomicU64::new(0),
            start: Instant::now(),
            closed: AtomicBool::new(false),
        };
        let reader = RoundReader(Arc::new(s));
        reader.round_started(&file, 8, 0);
        assert!(reader.0.lock().alarm.is_none());
        std::thread::sleep(Duration::from_millis(5));
        let before = Instant::now();
        reader.round_started(&file, 8, 0);
        let at = reader.0.lock().alarm.as_ref().unwrap().at;
        assert!(at >= before + Duration::from_millis(4));
        std::thread::sleep(MAX_PACE + Duration::from_millis(5));
        reader.round_started(&file, 8, 0);
        assert!(reader.0.lock().alarm.is_none());
        std::fs::remove_file(path).unwrap();
    }
}
