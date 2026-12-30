// SPDX-License-Identifier: Apache-2.0
// r80 — What the output head keeps of its weight.

use r80_ops::DevicePtr;

use crate::LinearWeight;

/// Backing LM-head weight representation across all 5 model families.
#[derive(Debug, Clone, Copy)]
pub enum LmHeadWeight {
    /// Generic polymorphic `LinearWeight` (FP16 / FP8 / NVFP4 / WNA16 / GGUF).
    Linear(LinearWeight),
    /// Raw FP16 `[vocab_local, hidden_size]` device pointer (Qwen3.5 / Qwen4 / DeepSeek-V4.1).
    RawFp16(DevicePtr),
    /// The FP16 rows are given up, the 8-bit copy made from them scores every word.
    Only8Bit,
    /// Inactive pipeline stage with no LM head (DeepSeek-V4.1 PP stages `0..PP-1`).
    Inactive,
}

impl LmHeadWeight {
    #[inline]
    pub fn as_fp16_ptr(&self) -> Option<DevicePtr> {
        match *self {
            Self::RawFp16(p) if !p.is_null() => Some(p),
            Self::Linear(LinearWeight::Fp16 { weight, .. }) if !weight.is_null() => Some(weight),
            _ => None,
        }
    }

    #[inline]
    pub fn is_active(&self) -> bool {
        match *self {
            Self::Inactive => false,
            Self::RawFp16(p) => !p.is_null(),
            Self::Linear(_) | Self::Only8Bit => true,
        }
    }
}
