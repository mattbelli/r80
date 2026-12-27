// SPDX-License-Identifier: Apache-2.0
// 1CatRT 2.0.0 — Where the stages of a pipeline meet. `--pp-master` is one of
//   host:port         NCCL carries the data between the stages,
//   tcp://host:port   a TCP connection of our own does,
//   vsock://CID:port  the direct socket between a virtual machine (its CID) and its host does. It
//                     needs no network and was ten times faster than a port forward into the
//                     machine: 0.13 ms instead of 1.2 ms for the 98 KB of a verify round.

use std::net::{SocketAddr, TcpListener, TcpStream, ToSocketAddrs};
use std::thread;
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail};
use socket2::{Domain, SockAddr, Socket, Type};

const DEFAULT_PORT: u16 = 29500;
const VSOCK_ANY_CID: u32 = u32::MAX;
const VSOCK_BACKLOG: i32 = 16;

/// Whether the stages carry their data themselves, without NCCL.
pub(super) fn has_own_link(master: Option<&str>) -> bool {
    master.is_some_and(|m| m.starts_with("tcp://") || m.starts_with("vsock://"))
}

/// Whether NCCL joins the stages: more than one, and no link of our own.
pub fn stages_use_nccl(stages: usize, master: Option<&str>) -> bool {
    stages > 1 && !has_own_link(master)
}

/// CID and port of `vsock://CID:port`, nothing for the other kinds.
fn vsock_address(master: &str) -> Result<Option<(u32, u32)>> {
    let Some(address) = master.strip_prefix("vsock://") else {
        return Ok(None);
    };
    let parts = address.split_once(':');
    let numbers = parts.and_then(|(cid, port)| Some((cid.parse().ok()?, port.parse().ok()?)));
    let found =
        numbers.with_context(|| format!("--pp-master '{master}' is not vsock://CID:port"))?;
    Ok(Some(found))
}

pub(super) fn parse_master_port(master: Option<&str>) -> Result<u16> {
    match master.and_then(|m| m.rsplit_once(':')) {
        Some((_, port)) => port
            .parse()
            .with_context(|| format!("invalid port in --pp-master {master:?}")),
        None => Ok(DEFAULT_PORT),
    }
}

/// Small frames go out at once. The direct socket always does that and has no such option.
pub(super) fn send_at_once(wire: &TcpStream) {
    let _ = wire.set_nodelay(true);
}

/// Stage 0's port for the later stages.
pub(super) enum StageListener {
    Tcp(TcpListener),
    Vsock(Socket),
}

impl StageListener {
    pub(super) fn bind(master: Option<&str>) -> Result<Self> {
        if let Some((_, port)) = vsock_address(master.unwrap_or_default())? {
            let socket = Socket::new(Domain::VSOCK, Type::STREAM, None)?;
            socket
                .bind(&SockAddr::vsock(VSOCK_ANY_CID, port))
                .and_then(|()| socket.listen(VSOCK_BACKLOG))
                .with_context(|| format!("stage 0 cannot listen on vsock port {port}"))?;
            return Ok(Self::Vsock(socket));
        }
        let port = parse_master_port(master)?;
        let listener = TcpListener::bind(("0.0.0.0", port))
            .with_context(|| format!("stage 0 cannot listen on port {port}"))?;
        Ok(Self::Tcp(listener))
    }

    /// The next connection and who opened it. Reading, writing and closing work the same on both
    /// kinds, so both come as a `TcpStream`.
    pub(super) fn accept(&self) -> Result<(TcpStream, String)> {
        Ok(match self {
            Self::Tcp(listener) => {
                let (wire, from) = listener.accept()?;
                (wire, from.to_string())
            }
            Self::Vsock(socket) => {
                let (wire, from) = socket.accept()?;
                let cid = from
                    .as_vsock_address()
                    .map_or(VSOCK_ANY_CID, |(cid, _)| cid);
                (wire.into(), format!("vsock CID {cid}"))
            }
        })
    }
}

enum Target {
    Ip(SocketAddr),
    Vsock(u32, u32),
}

impl Target {
    fn all(master: &str) -> Result<Vec<Self>> {
        if let Some((cid, port)) = vsock_address(master)? {
            return Ok(vec![Self::Vsock(cid, port)]);
        }
        let found = master
            .strip_prefix("tcp://")
            .unwrap_or(master)
            .to_socket_addrs()
            .with_context(|| format!("failed to resolve --pp-master '{master}'"))?;
        Ok(found.map(Self::Ip).collect())
    }

    fn connect(&self) -> std::io::Result<TcpStream> {
        match *self {
            Self::Ip(address) => TcpStream::connect_timeout(&address, Duration::from_secs(2)),
            Self::Vsock(cid, port) => {
                // The kernel gives up after 2 seconds by itself.
                let socket = Socket::new(Domain::VSOCK, Type::STREAM, None)?;
                socket.connect(&SockAddr::vsock(cid, port))?;
                Ok(socket.into())
            }
        }
    }
}

pub(super) fn connect_with_retry(master: &str, timeout: Duration) -> Result<TcpStream> {
    let deadline = Instant::now() + timeout;
    let targets = Target::all(master)?;
    if targets.is_empty() {
        bail!("--pp-master '{master}' resolved to no socket addresses");
    }
    let mut last_err = None;
    while Instant::now() < deadline {
        for target in &targets {
            match target.connect() {
                Ok(wire) => return Ok(wire),
                Err(e) => last_err = Some(e),
            }
        }
        thread::sleep(Duration::from_millis(200));
    }
    bail!(
        "timed out connecting to --pp-master '{master}' after {}s: {last_err:?}",
        timeout.as_secs()
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_address_says_which_link() {
        assert!(has_own_link(Some("tcp://10.0.0.2:29500")));
        assert!(has_own_link(Some("vsock://77:29500")));
        assert!(!has_own_link(Some("10.0.0.2:29500")));
        assert!(!has_own_link(None));
        assert!(!stages_use_nccl(1, None));
        assert!(!stages_use_nccl(2, Some("vsock://77:29500")));
        assert!(stages_use_nccl(2, Some("10.0.0.2:29500")));
    }

    #[test]
    fn ports_and_cids_are_read() {
        assert_eq!(
            vsock_address("vsock://77:29500").unwrap(),
            Some((77, 29500))
        );
        assert_eq!(vsock_address("tcp://77:29500").unwrap(), None);
        for wrong in [
            "vsock://77",
            "vsock://host:29500",
            "vsock://77:",
            "vsock://",
        ] {
            let e = vsock_address(wrong).unwrap_err();
            assert!(e.to_string().contains("is not vsock://CID:port"), "{e}");
        }
        assert_eq!(parse_master_port(None).unwrap(), 29500);
        assert_eq!(
            parse_master_port(Some("tcp://10.0.0.2:4000")).unwrap(),
            4000
        );
        assert_eq!(parse_master_port(Some("10.0.0.2")).unwrap(), 29500);
        assert!(parse_master_port(Some("10.0.0.2:port")).is_err());
    }

    /// Nobody has this CID: the connection fails at once or after the kernel's 2 seconds.
    #[test]
    fn a_machine_that_is_not_there_is_an_error() {
        let window = Duration::from_millis(300);
        let e = connect_with_retry("vsock://4294967000:1", window).unwrap_err();
        assert!(e.to_string().contains("timed out connecting"), "{e}");
    }
}
