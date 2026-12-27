// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Safe, typed Rust primitive layer over lib1cat_sm70.so.
//
// All raw CUDA/C ABI `unsafe` blocks live inside `r80-ops` and `r80-sys`
// so `r80-models` and `r80-engine` execute every SM70 kernel, VRAM op,
// pinned buffer, and NVLink/NCCL collective with zero `unsafe` and zero `extern "C"`.

pub mod attention;
pub mod comm;
pub mod fp8_tiles;
pub mod host;
pub mod linear;
pub mod lm_head;
pub mod mem;
pub mod mhc;
pub mod mla;
pub mod mla_sparse;
pub mod moe;
pub mod norm_hc;
pub mod runtime;
pub mod sm8;
pub mod spec;
pub mod ssm;
pub mod tensor;
pub mod vision;

pub use comm::{DirectPushMailbox, P2pLlHandle};
pub use fp8_tiles::{Fp8Tiles, Fp8TilesLaunch, WholeNumbers};
pub use host::{HostMutPtr, HostPtr, MmapReadOnly};
pub use mem::{DeviceMutPtr, DevicePtr, PinnedBuf};
pub use norm_hc::HcPeerPool;
pub use sm8::{Sm8Act, Sm8HeadTopk, Sm8Matrix, Sm8Multi, Sm8ScanRows, Sm8ScanTopk};

pub use runtime::{
    AbortCoord, BackendInfo, Comm, DeviceBuffer, DeviceInfo, Event, GraphCache, LentBuffer,
    MappedMemory, MappedPart, ONECAT_ABI_VERSION, OnecatBackendCaps, OnecatBackendInfo,
    OnecatError, OnecatSmPartitionInfo, OnecatVramPoolStats, PinnedRing, Session, SmPartition,
    SmPartitionSupport, Stream, Tracer, VramPool, abi_version, device_count, device_query,
    last_error_message, probe_all_devices, query_backend_info, stream_sync, stream_wait_event,
    verify_abi_version,
};

/// Configures `CUDA_MODULE_LOADING=EAGER` once before the first CUDA driver/runtime call when
/// the caller did not already specify `CUDA_MODULE_LOADING`.
///
/// Called before `probe_all_devices()` / `Session::new()` so
/// CUDA 12 lazy module loading (`cuLibraryGetModule`) never acquires `libcudart`/context locks
/// while concurrent TP or Mini-PD NVLink P2P collectives are spinning on the same GPU: that hangs.
/// Intentionally skipped when NCCL joins the stages of a pipeline (it loads `libnccl.so.2` dynamically).
pub fn ensure_eager_cuda_module_loading() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        if std::env::var_os("CUDA_MODULE_LOADING").is_none() {
            // SAFETY: Invoked once during process startup before CUDA context creation.
            unsafe {
                std::env::set_var("CUDA_MODULE_LOADING", "EAGER");
            }
        }
    });
}

pub use r80_sys::ffi::{
    ONECAT_NCCL_ID_BYTES, ONECAT_NUCLEUS_WORDS, ONECAT_SPEC_SAMPLE_LIST, OnecatAttnResStackDesc,
    OnecatBoundedLmHeadDesc, OnecatC2PoolNormDesc, OnecatCommMoeRouteSumRmsNormDesc,
    OnecatCommRmsNormDesc, OnecatCommSandwichNormDesc, OnecatCommWideResDesc, OnecatConcat5WayDesc,
    OnecatDcpLseCombineDesc, OnecatDcpMqaKvWriteDesc, OnecatDcpPagedLseDesc, OnecatDcpSlotMapDesc,
    OnecatDcpTokenSparseMqaDesc, OnecatDecodeRingAdvanceDesc, OnecatDenseLinearExDesc,
    OnecatDequantNvfp4Desc, OnecatDequantWna16Desc, OnecatDsaIndexerPrepDesc, OnecatDtype,
    OnecatFitqRelu2Expert, OnecatFp8TilesCode, OnecatGdnSplitDesc, OnecatGdnStepDesc,
    OnecatGdnVerify3In1Desc, OnecatGdpStepDesc, OnecatGemmBf16Desc, OnecatGemmBf16GemvDesc,
    OnecatGemmFp8Desc, OnecatGemmFp16Desc, OnecatGemmFp16HmmaDesc, OnecatGemmFp16M8PackedDesc,
    OnecatGemmFp16MultiDesc, OnecatGemmGgufDesc, OnecatGemmInt8Qpn8Desc, OnecatGemmNvfp4Desc,
    OnecatGemmSm8LmHeadDesc, OnecatGemmSm8MultiDesc, OnecatGemmWna16Desc, OnecatGgmlType,
    OnecatHc1HopDesc, OnecatHcCollapseExpandDesc, OnecatHcCombineDesc, OnecatHcMixesDesc,
    OnecatHcNormDesc, OnecatHcPack1HopDesc, OnecatHcPeerReduceDesc, OnecatHcPeerUpMixDesc,
    OnecatHcTransitionDesc, OnecatHeadLinearDesc, OnecatHeadLinearPackDesc, OnecatKvBlockArray,
    OnecatKvBlockCopyManyDesc, OnecatKvBlockTransferDesc, OnecatKvClipNormWriteDesc, OnecatKvCodec,
    OnecatLayerNormDesc, OnecatLmHeadQpnDesc, OnecatLmHeadScanCopyDesc, OnecatLmHeadScanTopkDesc,
    OnecatLmHeadSm8TopkDesc, OnecatLocalTopkDesc, OnecatLogitSoftcapDesc, OnecatLoopControllerDesc,
    OnecatLoraBgmvDesc, OnecatMlaAttnDesc, OnecatMlaDcpCombineDesc, OnecatMlaDcpInt8AttnDesc,
    OnecatMlaIndexInt8Desc, OnecatMlaIndexPartialDesc, OnecatMlaIndexerDesc, OnecatMlaPrepDesc,
    OnecatMlaRingCommitDesc, OnecatMlaRingPrepDesc, OnecatMlaSparseInt4Desc,
    OnecatMlaSparseRowBank, OnecatMlaSparseRowCopyDesc, OnecatMlaSparseRowListDesc,
    OnecatMlaSparseRowWriteDesc, OnecatMlaSparseTiers, OnecatMlaTopkCausalDesc,
    OnecatMlaTopkLocalDesc, OnecatMlaTopkMergeDesc, OnecatMoeActivation, OnecatMoeDenseDesc,
    OnecatMoeDenseSoftcapDesc, OnecatMoeFitqDesc, OnecatMoeFitqRelu2Desc, OnecatMoeFusedDesc,
    OnecatMoeGgufDesc, OnecatMoeMxfp4ForwardDesc, OnecatMoeMxfp4LatentDesc,
    OnecatMoeMxfp4MarlinDesc, OnecatMoeMxfp4PrepackDesc, OnecatMoeNvfp4GroupedDesc,
    OnecatMoeNvfp4PrepackDesc, OnecatMoeNvfp4SoftcapDesc, OnecatMoeRouterDesc,
    OnecatMoeRouterPlanDesc, OnecatMoeRouterSqrtSpDesc, OnecatMoeSigmoidTopkDesc,
    OnecatMoeSkinnyNvfp4W2Desc, OnecatMoeSkinnyNvfp4W13Desc, OnecatMoeSkinnyPrefillDesc,
    OnecatMoeSkinnyW2Desc, OnecatMoeSkinnyW13Desc, OnecatMoeWna16Desc, OnecatMtpAdvanceDesc,
    OnecatMtpCommitSyncDesc, OnecatMtpPrepRoundDesc, OnecatNgramDilatedConvDesc,
    OnecatNgramGateDesc, OnecatNvfp4ArgmaxRemapDesc, OnecatNvfp4DirectPushDesc,
    OnecatNvfp4QkvzBaDesc, OnecatNvfp4Qpn2ExDesc, OnecatNvfp4Qpn2Split4Desc,
    OnecatP2pArConvRmsNormDesc, OnecatPagedAttnDesc, OnecatPagedLatentInt8WriteDesc,
    OnecatPagedLatentWriteDesc, OnecatPenaltyMaskDesc, OnecatQkNormMropeKvDesc,
    OnecatQkNormRopeKvDesc, OnecatQrClipScaleDesc, OnecatQsaDenseDecodeDesc,
    OnecatQsaFusedPrepDesc, OnecatQsaPreIndexDesc, OnecatQsaScorerDesc, OnecatQsaSparseAttnDesc,
    OnecatQsaTopkPagesDesc, OnecatQuantLayout, OnecatQuantizeNvfp4Desc, OnecatRelPagedAttnDesc,
    OnecatResidualGateDesc, OnecatRmsNormDesc, OnecatRopeAnglesDesc, OnecatRopeTailDesc,
    OnecatRotaryIndexPrepDesc, OnecatSampleDesc, OnecatSconvDynamicDesc, OnecatSconvResidualDesc,
    OnecatSconvStepDesc, OnecatSliceCopyDesc, OnecatSm8Part, OnecatSm8Segment,
    OnecatSpecConvPrepareDesc, OnecatSpecCtxKvWriteDesc, OnecatSpecDraftAttnDesc,
    OnecatSpecDraftPrepDesc, OnecatSpecGateUpSiluDesc, OnecatSpecGemmWmmaDesc,
    OnecatSpecGroupedConvDesc, OnecatSpecMarkovDesc, OnecatSpecMixRmsNormDesc,
    OnecatSpecPagedGqaDesc, OnecatSpecRejectionTopkDesc, OnecatSpecRingLayoutDesc,
    OnecatSpecRmsNormResDesc, OnecatSpecRnnMarkovDesc, OnecatSpecSampleDraftDesc,
    OnecatSpecSampleParams, OnecatSpecSampleVerifyDesc, OnecatSpecSelectorDesc,
    OnecatSplit4WayDesc, OnecatStatus, OnecatStream, OnecatTpMergeSampleDesc,
    OnecatVisionLayerNormDesc, OnecatVisionPatchifyDesc, OnecatVisionRope2dDesc,
    OnecatVisionSdpaDesc, OnecatVisionSpatialMergeDesc, OnecatWideResDesc,
};

#[cfg(test)]
mod tests {
    use super::ensure_eager_cuda_module_loading;

    #[test]
    fn ensure_eager_cuda_module_loading_sets_value_when_unset() {
        ensure_eager_cuda_module_loading();
        assert!(std::env::var_os("CUDA_MODULE_LOADING").is_some());
    }
}
