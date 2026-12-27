// SPDX-License-Identifier: Apache-2.0
// 1CatRT 2.0.0 — Buffers whose addresses lead to memory of several kinds: the card's own, pinned CPU RAM that kernels
// reach over PCIe, and memory that another such buffer shows too.

use std::ffi::c_void;
use std::ptr;

use crate::{DeviceBuffer, OnecatError, Result, Session, check, ffi};

/// What lies behind a part of a [`DeviceBuffer::mapped`].
#[derive(Clone, Copy)]
pub enum MappedMemory<'a> {
    Card,
    Ram,
    /// The memory of the part of the same size that starts at this byte of another buffer. It lives until no buffer
    /// shows it any more.
    SameAs(&'a DeviceBuffer, usize),
    /// The same for a part that starts at this address, of a buffer that another card's thread may hold. It fails if no
    /// buffer has a part there.
    At(*const c_void),
}

#[derive(Clone, Copy)]
pub struct MappedPart<'a> {
    pub offset: usize,
    pub nbytes: usize,
    pub memory: MappedMemory<'a>,
}

impl Session {
    /// The unit of offsets and sizes of mapped parts, or `None` if the driver cannot map CPU RAM for this card.
    pub fn mapped_granule(&self) -> Result<Option<usize>> {
        let mut granule = 0usize;
        check(unsafe { ffi::onecat_vram_mapped_granule(self.raw(), &mut granule) })?;
        Ok((granule > 0).then_some(granule))
    }
}

impl DeviceBuffer {
    /// `nbytes` of addresses with memory behind `parts`, which are in order, and nothing behind the gaps between them.
    pub fn mapped(sess: &Session, parts: &[MappedPart<'_>], nbytes: usize) -> Result<Self> {
        let list = parts
            .iter()
            .map(|part| {
                let mut raw = ffi::OnecatMappedPart {
                    offset: part.offset,
                    nbytes: part.nbytes,
                    ..Default::default()
                };
                match part.memory {
                    MappedMemory::Card => {}
                    MappedMemory::Ram => raw.in_ram = 1,
                    MappedMemory::SameAs(buffer, at) => {
                        if at
                            .checked_add(part.nbytes)
                            .is_none_or(|end| end > buffer.len())
                        {
                            return Err(OnecatError::InvalidArg(format!(
                                "{} bytes at {at} are not in a DeviceBuffer of {} bytes",
                                part.nbytes,
                                buffer.len()
                            )));
                        }
                        raw.same_as = (buffer.as_ptr() as *const u8).wrapping_add(at).cast();
                    }
                    MappedMemory::At(address) => {
                        if address.is_null() {
                            return Err(OnecatError::InvalidArg(
                                "no address of memory to show again".into(),
                            ));
                        }
                        raw.same_as = address.cast();
                    }
                }
                Ok(raw)
            })
            .collect::<Result<Vec<_>>>()?;
        let mut start: *mut c_void = ptr::null_mut();
        check(unsafe {
            ffi::onecat_vram_alloc_mapped(
                sess.raw(),
                list.as_ptr(),
                list.len() as i32,
                nbytes,
                &mut start,
            )
        })?;
        Ok(Self {
            sess_raw: sess.raw(),
            ptr: start,
            nbytes,
            whole: None,
        })
    }
}
