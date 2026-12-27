// SPDX-License-Identifier: Apache-2.0
// 1CatRT 2.0.0 — GLM-5.4 layer weights: found in the rank file and put into the order of the card in place.

use anyhow::{Result, bail, ensure};
use r80_ops::mem as ops_mem;
use r80_ops::mla_sparse as ops_sparse;
use r80_ops::{
    DeviceBuffer, DeviceMutPtr, DevicePtr, Fp8Tiles, Fp8TilesLaunch, OnecatFp8TilesCode,
    OnecatHeadLinearPackDesc, OnecatQuantLayout, OnecatStream, Session,
};
use r80_plan::GlmLoopSpec;
use r80_weights::WeightArena;
use r80_weights::gguf_dequant::f16_to_f32;

use crate::blocks::fitq_experts::{FitqExpertWeights, bind_fitq_layer};

/// The index search of a layer that picks tokens for itself and the layers behind it.
pub(super) struct IndexWeights {
    pub(super) wk: Fp8Tiles,
    pub(super) wq_b: Fp8Tiles,
    /// As the sum of two matrices.
    pub(super) head_weights: Fp8Tiles,
    pub(super) k_norm: DevicePtr, // [128] FP32
    pub(super) k_bias: DevicePtr, // [128] FP32
}

pub(super) struct SwigluWeights {
    /// 16 rows of the gate and 16 of the up matrix in every tile.
    pub(super) gate_up: Fp8Tiles,
    pub(super) down: Fp8Tiles,
}

impl SwigluWeights {
    fn bind(arena: &WeightArena, prefix: &str, stream: OnecatStream) -> Result<Self> {
        Ok(Self {
            gate_up: tiles(arena, &format!("{prefix}.gate_up_proj"), stream)?,
            down: tiles(arena, &format!("{prefix}.down_proj"), stream)?,
        })
    }

    pub(super) fn width(&self) -> i32 {
        self.down.cols()
    }
}

pub(super) struct MoeWeights {
    /// As the sum of two matrices.
    pub(super) router: Fp8Tiles,
    pub(super) router_bias: DevicePtr, // [experts] FP32
    pub(super) shared: SwigluWeights,
    pub(super) experts: FitqExpertWeights,
}

pub(super) enum FfnWeights {
    Dense(SwigluWeights),
    Moe(Box<MoeWeights>),
}

pub(super) struct GlmLayer {
    pub(super) attn_norm: DevicePtr,
    pub(super) ffn_norm: DevicePtr,
    pub(super) q_norm: DevicePtr,
    pub(super) kv_norm: DevicePtr,
    /// The usual scale of a context row's 4-bit values.
    pub(super) latent_scale: f32,
    pub(super) wq_a: Fp8Tiles,
    pub(super) wq_b: Fp8Tiles,
    pub(super) wkv: Fp8Tiles,
    pub(super) wo: Fp8Tiles,
    /// Key half of `kv_b`, transposed: takes the 192 plain query values of a head to the latent space.
    pub(super) key_fold: DevicePtr,
    /// Value half of `kv_b`: takes a head's latent output to its 256 values.
    pub(super) value_unfold: DevicePtr,
    /// Heads of this rank; they rotate over the ranks from layer to layer.
    pub(super) heads: i32,
    pub(super) index: Option<IndexWeights>,
    pub(super) ffn: FfnWeights,
}

/// A matrix in tiles, which this puts into the order of the card. Only once per matrix.
fn tiles(arena: &WeightArena, name: &str, stream: OnecatStream) -> Result<Fp8Tiles> {
    let (meta, raw) = arena.get(&format!("{name}.weight"))?;
    let shape = match *meta.shape {
        [rows, cols] => usize::try_from(rows).ok().zip(usize::try_from(cols).ok()),
        _ => None,
    };
    let code = match meta.layout {
        OnecatQuantLayout::ONECAT_LAYOUT_FP8_TILES => OnecatFp8TilesCode::ONECAT_FP8_TILES_E4M3,
        OnecatQuantLayout::ONECAT_LAYOUT_FP6_TILES => OnecatFp8TilesCode::ONECAT_FP8_TILES_E2M3,
        other => bail!("'{name}' is stored as {other:?}, not in tiles: pack the model again"),
    };
    let bytes = shape.and_then(|(rows, cols)| Fp8Tiles::bytes(rows, cols, code));
    let (Some((rows, cols)), true) = (shape, bytes.is_some_and(|b| b as u64 == meta.nbytes)) else {
        bail!("'{name}' does not consist of whole tiles: pack the model again");
    };
    let at = DeviceMutPtr::from_raw(raw.cast_mut());
    Fp8Tiles::prepare(at, [rows, cols], code, stream)
}

/// Memory in which the `kv_b` of a layer is turned.
pub(super) struct Turning {
    /// Hadamard matrix of as many rows as there are latent values: ones and minus ones in FP16.
    signs: DeviceBuffer,
    /// [latent values, rows of `kv_b`] FP32
    turned: DeviceBuffer,
    /// Heads that it has room for.
    heads: usize,
}

impl Turning {
    pub(super) fn new(
        sess: &Session,
        spec: &GlmLoopSpec,
        heads: usize,
        stream: OnecatStream,
    ) -> Result<Self> {
        let n = spec.kv_lora_rank;
        let one = |i: usize| {
            let negative = !((i / n) & (i % n)).count_ones().is_multiple_of(2);
            if negative { 0xBC00 } else { 0x3C00 }
        };
        let ones: Vec<u16> = (0..n * n).map(one).collect();
        let signs = sess.alloc_buffer(size_of_val(&ones[..]))?;
        ops_mem::memcpy_h2d_slice_async((&signs).into(), &ones, stream)?;
        // The host memory goes away with this function.
        ops_mem::stream_sync(stream)?;
        let rows = heads * (spec.qk_nope_head_dim + spec.v_head_dim);
        Ok(Self {
            signs,
            turned: sess.alloc_buffer(n * rows * size_of::<f32>())?,
            heads,
        })
    }
}

/// The halves of `kv_b`.
struct HeadHalves {
    key_fold: DevicePtr,
    value_unfold: DevicePtr,
    heads: usize,
}

/// Puts the halves of a `kv_b` into the order of the card, in 8 bits and in the memory of the matrix itself. Its latent
/// side takes the transform that the context rows are kept in.
fn split_kv_b(
    arena: &WeightArena,
    name: &str,
    spec: &GlmLoopSpec,
    turning: &Turning,
    stream: OnecatStream,
) -> Result<HeadHalves> {
    let (key, value, latent) = (spec.qk_nope_head_dim, spec.v_head_dim, spec.kv_lora_rank);
    let matrix = tiles(arena, name, stream)?;
    let rows = matrix.rows() as usize;
    let heads = rows / (key + value);
    ensure!(
        rows.is_multiple_of(key + value)
            && heads <= turning.heads
            && matrix.cols() as usize == latent,
        "'{name}' is {rows} x {}, expected {latent} columns and rows for up to {} heads",
        matrix.cols(),
        turning.heads
    );
    Fp8TilesLaunch::new(latent as i32)
        .plain_fp32(&matrix, (&turning.signs).into(), (&turning.turned).into())?
        .run(stream)?;
    let place = DeviceMutPtr::from_raw(arena.get(&format!("{name}.weight"))?.1.cast_mut());
    // Bytes of a half with its scales. Both are smaller than the tiles.
    let size = |outs: usize, ins: usize| heads * outs * (ins + size_of::<f32>());
    let pack = |first: usize, [out_dim, in_dim]: [usize; 2], strides: [usize; 2], to: usize| {
        let to = place.byte_add(to);
        let from = DevicePtr::from_buf_offset(&turning.turned, first * size_of::<f32>());
        let desc = OnecatHeadLinearPackDesc {
            src_fp32: from.as_typed_ptr::<f32>(),
            weight_packed: to.as_mut_ptr(),
            head_stride: (key + value) as i64,
            out_stride: strides[0] as i64,
            in_stride: strides[1] as i64,
            num_heads: heads as i32,
            in_dim: in_dim as i32,
            out_dim: out_dim as i32,
            factor: (latent as f32).sqrt().recip(),
        };
        ops_sparse::head_linear_pack_int8(&desc, stream)?;
        anyhow::Ok(DevicePtr::from(to))
    };
    // A head has a row for each of its keys, then one for each of its values.
    let key_bytes = size(latent, key).next_multiple_of(256);
    ensure!(
        key_bytes + size(value, latent) <= rows * latent / 32 * 33,
        "'{name}' leaves no room for the scales of its halves"
    );
    Ok(HeadHalves {
        key_fold: pack(0, [latent, key], [rows, 1], 0)?,
        value_unfold: pack(key, [value, latent], [1, rows], key_bytes)?,
        heads,
    })
}

/// The step of the 4-bit values in a row of the usual size: rows have a root mean square of one
/// before the weights of their norm, and the row writer steps by this share of what comes out.
fn usual_scale(norm: DevicePtr, latent: usize, stream: OnecatStream) -> Result<f32> {
    const STEP: f64 = 0.38;
    let weights: Vec<u16> = ops_mem::read_device_vec(norm, latent, stream)?;
    let squares: f64 = weights
        .iter()
        .map(|&w| f64::from(f16_to_f32(w)).powi(2))
        .sum();
    let scale = STEP * (squares / latent as f64).sqrt();
    ensure!(scale.is_finite() && scale > 0.0, "a norm without weights");
    Ok(scale as f32)
}

fn pointer(arena: &WeightArena, name: &str) -> Result<DevicePtr> {
    Ok(DevicePtr::from_raw(arena.get(name)?.1))
}

impl GlmLayer {
    /// Finds a layer's weights and puts them into the order of the card.
    pub(super) fn bind(
        sess: &Session,
        arena: &WeightArena,
        spec: &GlmLoopSpec,
        id: usize,
        num_experts: i32,
        turning: &Turning,
        stream: OnecatStream,
    ) -> Result<Self> {
        let lp = format!("layers.{id}");
        let ptr = |name: &str| pointer(arena, &format!("{lp}.{name}"));
        let matrix = |name: &str| tiles(arena, &format!("{lp}.{name}"), stream);
        let halves = split_kv_b(arena, &format!("{lp}.attn.wkv_b"), spec, turning, stream)?;
        let (wq_b, wo, heads) = (matrix("attn.wq_b")?, matrix("attn.wo")?, halves.heads);
        let kv_norm = ptr("attn.kv_norm.weight")?;
        let query = spec.qk_nope_head_dim + spec.qk_rope_head_dim;
        ensure!(
            heads > 0
                && wq_b.rows() as usize == heads * query
                && wo.cols() as usize == heads * spec.v_head_dim,
            "layer {id}: kv_b has {heads} heads, q_b {} rows and o {} columns, which do not match",
            wq_b.rows(),
            wo.cols()
        );
        let index = if spec.searches[id] {
            Some(IndexWeights {
                wk: matrix("attn.indexer.wk")?,
                wq_b: matrix("attn.indexer.wq_b")?,
                head_weights: matrix("attn.indexer.weights_proj")?,
                k_norm: ptr("attn.indexer.k_norm.weight")?,
                k_bias: ptr("attn.indexer.k_norm.bias")?,
            })
        } else {
            None
        };
        let ffn = if id < spec.dense_layers {
            FfnWeights::Dense(SwigluWeights::bind(arena, &format!("{lp}.ffn"), stream)?)
        } else {
            FfnWeights::Moe(Box::new(MoeWeights {
                router: matrix("ffn.gate")?,
                router_bias: ptr("ffn.gate.bias")?,
                shared: SwigluWeights::bind(arena, &format!("{lp}.ffn.shared_experts"), stream)?,
                experts: bind_fitq_layer(sess, arena, &lp, num_experts, stream)?,
            }))
        };
        Ok(Self {
            attn_norm: ptr("attn_norm.weight")?,
            ffn_norm: ptr("ffn_norm.weight")?,
            q_norm: ptr("attn.q_norm.weight")?,
            kv_norm,
            latent_scale: usual_scale(kv_norm, spec.kv_lora_rank, stream)?,
            wq_a: matrix("attn.wq_a")?,
            wq_b,
            wkv: matrix("attn.wkv")?,
            wo,
            key_fold: halves.key_fold,
            value_unfold: halves.value_unfold,
            heads: heads as i32,
            index,
            ffn,
        })
    }

    pub(super) fn ffn_width(&self) -> i32 {
        match &self.ffn {
            FfnWeights::Dense(w) => w.width(),
            FfnWeights::Moe(w) => w.shared.width(),
        }
    }
}

/// The gate that mixes the input of a loop cycle back into its output.
pub(super) struct LoopGate {
    pub(super) weight: DevicePtr, // [hidden] FP16
    pub(super) bias: DevicePtr,   // [1] FP32
}
