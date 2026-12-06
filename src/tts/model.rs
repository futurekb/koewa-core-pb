//! Irodori-TTS の RF-DiT（TextToLatentRFDiT）推論部分の candle 移植。
//! 元: koewa-suite/irodori_tts/model.py。重みは model.safetensors をそのまま読む。
//! 学習用の分岐（dropout・checkpoint・speaker inversion・caption）は持たない。

use anyhow::{Result, bail};
use candle_core::{D, DType, Device, Tensor};
use candle_nn::{Embedding, Linear, Module, VarBuilder, linear, linear_no_bias};

#[derive(Debug, Clone)]
pub struct ModelConfig {
    pub latent_dim: usize,
    pub latent_patch_size: usize,
    pub model_dim: usize,
    pub num_layers: usize,
    pub num_heads: usize,
    pub mlp_ratio: f64,
    pub text_mlp_ratio: f64,
    pub speaker_mlp_ratio: f64,
    pub text_vocab_size: usize,
    pub text_dim: usize,
    pub text_layers: usize,
    pub text_heads: usize,
    pub speaker_dim: usize,
    pub speaker_layers: usize,
    pub speaker_heads: usize,
    pub speaker_patch_size: usize,
    pub timestep_embed_dim: usize,
    pub adaln_rank: usize,
    pub norm_eps: f64,
    pub meanflow: bool,
    /// テキストのトークン列の長さ（右を PAD で埋める）。train config の max_text_len、無ければ 256
    pub max_text_len: usize,
    /// トークナイザの HF リポジトリ（v3 は llm-jp/llm-jp-3-150m）
    pub text_tokenizer_repo: String,
    /// 長さの予測器（無ければ None。そのチェックポイントは長さを外から与える）
    pub duration: Option<DurationConfig>,
}

#[derive(Debug, Clone)]
pub struct DurationConfig {
    pub hidden_dim: usize,
    pub layers: usize,
}

/// train config に max_text_len が無いときの長さ（inference_runtime.py の default_text_max_len）
const DEFAULT_MAX_TEXT_LEN: usize = 256;

impl ModelConfig {
    /// safetensors の metadata `config_json` から読む。
    pub fn from_json(s: &str) -> Result<Self> {
        let v: serde_json::Value = serde_json::from_str(s)?;
        let u = |k: &str| -> Result<usize> {
            v[k].as_u64().map(|x| x as usize).ok_or_else(|| anyhow::anyhow!("config: {k}"))
        };
        let f = |k: &str, d: f64| v[k].as_f64().unwrap_or(d);
        if v["use_caption_condition"].as_bool().unwrap_or(false) {
            bail!("caption 条件つきのチェックポイントは未対応");
        }
        let mlp_ratio = f("mlp_ratio", 4.0);
        if !v["text_add_bos"].as_bool().unwrap_or(true) {
            bail!("text_add_bos = false のチェックポイントは未対応");
        }
        let duration = if v["use_duration_predictor"].as_bool().unwrap_or(false) {
            let arch = v["duration_architecture"].as_str().unwrap_or("");
            if arch != super::duration::SUPPORTED_ARCHITECTURE {
                bail!("長さの予測器の構成 {arch:?} は未対応（{} だけ）", super::duration::SUPPORTED_ARCHITECTURE);
            }
            Some(DurationConfig { hidden_dim: u("duration_hidden_dim")?, layers: u("duration_layers")? })
        } else {
            None
        };
        Ok(Self {
            latent_dim: u("latent_dim")?,
            latent_patch_size: u("latent_patch_size")?,
            model_dim: u("model_dim")?,
            num_layers: u("num_layers")?,
            num_heads: u("num_heads")?,
            mlp_ratio,
            text_mlp_ratio: f("text_mlp_ratio", mlp_ratio),
            speaker_mlp_ratio: f("speaker_mlp_ratio", mlp_ratio),
            text_vocab_size: u("text_vocab_size")?,
            text_dim: u("text_dim")?,
            text_layers: u("text_layers")?,
            text_heads: u("text_heads")?,
            speaker_dim: u("speaker_dim")?,
            speaker_layers: u("speaker_layers")?,
            speaker_heads: u("speaker_heads")?,
            speaker_patch_size: u("speaker_patch_size")?,
            timestep_embed_dim: u("timestep_embed_dim")?,
            adaln_rank: u("adaln_rank")?,
            norm_eps: f("norm_eps", 1e-5),
            meanflow: v["flow_parameterization"].as_str() == Some("meanflow"),
            max_text_len: v["max_text_len"].as_u64().map(|x| x as usize).unwrap_or(DEFAULT_MAX_TEXT_LEN),
            text_tokenizer_repo: v["text_tokenizer_repo"].as_str().unwrap_or("").to_string(),
            duration,
        })
    }
    pub fn patched_latent_dim(&self) -> usize {
        self.latent_dim * self.latent_patch_size
    }
    /// サンプラーの出力 (B, S, D*patch) → デコーダの入力 (B, S*patch, D)（codec.py の unpatchify_latent）
    pub fn unpatchify(&self, x: &Tensor) -> Result<Tensor> {
        let (b, s, _) = x.dims3()?;
        Ok(x.reshape((b, s * self.latent_patch_size, self.latent_dim))?)
    }
    pub fn speaker_patched_latent_dim(&self) -> usize {
        self.patched_latent_dim() * self.speaker_patch_size
    }
}

// ---------------------------------------------------------------- 基本部品

/// RoPE の cos/sin（seq, dim/2）。PyTorch 版の precompute_freqs_cis と同じ値。
pub fn rope_tables(dim: usize, seq: usize, dev: &Device) -> Result<(Tensor, Tensor)> {
    let half = dim / 2;
    let inv: Vec<f32> = (0..half)
        .map(|i| 1.0 / 10000f32.powf((2 * i) as f32 / dim as f32))
        .collect();
    let mut ang = Vec::with_capacity(seq * half);
    for t in 0..seq {
        for f in &inv {
            ang.push(t as f32 * f);
        }
    }
    let ang = Tensor::from_vec(ang, (seq, half), dev)?;
    Ok((ang.cos()?, ang.sin()?))
}

/// fused.rs のまとめた演算を使うか（CUDA の f32・bf16 だけ。CPU は組み合わせ版）
fn use_fused(x: &Tensor) -> bool {
    x.device().is_cuda() && matches!(x.dtype(), DType::F32 | DType::BF16)
}

/// x: (B, S, H, Dh) の先頭 rot_heads 個のヘッドに RoPE を掛ける（残りのヘッドはそのまま）。
fn rope_heads(x: &Tensor, cos: &Tensor, sin: &Tensor, rot_heads: usize) -> Result<Tensor> {
    let h = x.dim(2)?;
    if use_fused(x) {
        let op = super::fused::RopeOp { rot_heads };
        return Ok(x.contiguous()?.apply_op3_no_bwd(&cos.contiguous()?, &sin.contiguous()?, &op)?);
    }
    if rot_heads >= h {
        return apply_rope(x, cos, sin);
    }
    let a = apply_rope(&x.narrow(2, 0, rot_heads)?, cos, sin)?;
    let b = x.narrow(2, rot_heads, h - rot_heads)?;
    Ok(Tensor::cat(&[&a, &b], 2)?)
}

/// x: (B, S, H, Dh)。隣り合う2要素を複素数として回す（view_as_complex と同じ並び）。組み合わせ版。
fn apply_rope(x: &Tensor, cos: &Tensor, sin: &Tensor) -> Result<Tensor> {
    let dt = x.dtype();
    let s = x.dim(1)?;
    let xt = x.to_dtype(DType::F32)?.transpose(1, 2)?.contiguous()?; // (B,H,S,Dh)
    let y = candle_nn::rotary_emb::rope_i(&xt, &cos.narrow(0, 0, s)?, &sin.narrow(0, 0, s)?)?;
    Ok(y.transpose(1, 2)?.to_dtype(dt)?)
}

fn rms(x: &Tensor, eps: f64) -> Result<Tensor> {
    let x = x.to_dtype(DType::F32)?;
    let ms = x.sqr()?.mean_keepdim(D::Minus1)?;
    Ok(x.broadcast_mul(&(ms + eps)?.sqrt()?.recip()?)?)
}

pub struct RmsNorm {
    weight: Tensor,
    eps: f64,
}
impl RmsNorm {
    pub(crate) fn new(shape: &[usize], eps: f64, vb: VarBuilder) -> Result<Self> {
        Ok(Self { weight: vb.get(shape, "weight")?.to_dtype(DType::F32)?, eps })
    }
    pub(crate) fn forward(&self, x: &Tensor) -> Result<Tensor> {
        if use_fused(x) {
            let op = super::fused::RmsNormOp { eps: self.eps as f32 };
            return Ok(x.contiguous()?.apply_op2_no_bwd(&self.weight, &op)?);
        }
        self.forward_ops(x)
    }
    /// 組み合わせ版（CPU 用・テストの基準）
    fn forward_ops(&self, x: &Tensor) -> Result<Tensor> {
        let dt = x.dtype();
        Ok(rms(x, self.eps)?.broadcast_mul(&self.weight)?.to_dtype(dt)?)
    }
}

/// mask (B, K) の bool(u8) → 加算マスク (B, 1, 1, K)。
fn additive_mask(mask: &Tensor, dt: DType) -> Result<Tensor> {
    let (b, k) = mask.dims2()?;
    let zeros = Tensor::zeros((b, k), dt, mask.device())?;
    let neg = Tensor::full(f32::NEG_INFINITY, (b, k), mask.device())?.to_dtype(dt)?;
    Ok(mask.where_cond(&zeros, &neg)?.reshape((b, 1, 1, k))?)
}

/// q: (B,S,H,Dh) k,v: (B,K,H,Dh) → (B,S,H*Dh)
fn sdpa(q: &Tensor, k: &Tensor, v: &Tensor, mask: Option<&Tensor>) -> Result<Tensor> {
    let (b, s, h, dh) = q.dims4()?;
    let q = q.transpose(1, 2)?.contiguous()?;
    let k = k.transpose(1, 2)?.contiguous()?;
    let v = v.transpose(1, 2)?.contiguous()?;
    let att = q.matmul(&k.t()?)?;
    let att = match mask {
        // CUDA ではスケール・マスク・softmax を1回のカーネルで行う（fused.rs）
        Some(m) if use_fused(&att) => {
            let op = super::fused::ScaledMaskedSoftmax { scale: 1.0 / (dh as f32).sqrt() };
            att.apply_op2_no_bwd(&m.contiguous()?, &op)?
        }
        _ => softmax_ops(&att, mask, dh, v.dtype())?,
    };
    let y = att.matmul(&v)?; // (B,H,S,Dh)
    Ok(y.transpose(1, 2)?.reshape((b, s, h * dh))?)
}

/// スケール → 加算マスク → softmax（f32）→ out_dtype を candle の演算の組み合わせで行う（CPU 用・テストの基準）
fn softmax_ops(att: &Tensor, mask: Option<&Tensor>, dh: usize, out_dtype: DType) -> Result<Tensor> {
    let mut att = (att / (dh as f64).sqrt())?;
    if let Some(m) = mask {
        att = att.broadcast_add(m)?;
    }
    Ok(candle_nn::ops::softmax_last_dim(&att.to_dtype(DType::F32)?)?.to_dtype(out_dtype)?)
}

pub struct SwiGlu {
    w1: Linear,
    w2: Linear,
    w3: Linear,
}
impl SwiGlu {
    pub(crate) fn new(dim: usize, hidden: usize, vb: VarBuilder) -> Result<Self> {
        Ok(Self {
            w1: linear_no_bias(dim, hidden, vb.pp("w1"))?,
            w2: linear_no_bias(hidden, dim, vb.pp("w2"))?,
            w3: linear_no_bias(dim, hidden, vb.pp("w3"))?,
        })
    }
    pub(crate) fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let a = candle_nn::ops::silu(&self.w1.forward(x)?)?;
        Ok(self.w2.forward(&(a * self.w3.forward(x)?)?)?)
    }
}

// ---------------------------------------------------------------- テキスト・話者エンコーダ

pub struct SelfAttention {
    wq: Linear,
    wk: Linear,
    wv: Linear,
    wo: Linear,
    gate: Linear,
    q_norm: RmsNorm,
    k_norm: RmsNorm,
    heads: usize,
    head_dim: usize,
}
impl SelfAttention {
    fn new(dim: usize, heads: usize, eps: f64, vb: VarBuilder) -> Result<Self> {
        let hd = dim / heads;
        Ok(Self {
            wq: linear_no_bias(dim, dim, vb.pp("wq"))?,
            wk: linear_no_bias(dim, dim, vb.pp("wk"))?,
            wv: linear_no_bias(dim, dim, vb.pp("wv"))?,
            wo: linear_no_bias(dim, dim, vb.pp("wo"))?,
            gate: linear_no_bias(dim, dim, vb.pp("gate"))?,
            q_norm: RmsNorm::new(&[heads, hd], eps, vb.pp("q_norm"))?,
            k_norm: RmsNorm::new(&[heads, hd], eps, vb.pp("k_norm"))?,
            heads,
            head_dim: hd,
        })
    }
    fn forward(&self, x: &Tensor, mask: &Tensor, cos: &Tensor, sin: &Tensor) -> Result<Tensor> {
        let (b, s, _) = x.dims3()?;
        let sh = (b, s, self.heads, self.head_dim);
        let q = self.q_norm.forward(&self.wq.forward(x)?.reshape(sh)?)?;
        let k = self.k_norm.forward(&self.wk.forward(x)?.reshape(sh)?)?;
        let v = self.wv.forward(x)?.reshape(sh)?;
        let q = rope_heads(&q, cos, sin, self.heads)?;
        let k = rope_heads(&k, cos, sin, self.heads)?;
        let m = additive_mask(mask, q.dtype())?;
        let y = sdpa(&q, &k, &v, Some(&m))?;
        let y = (y * candle_nn::ops::sigmoid(&self.gate.forward(x)?)?)?;
        Ok(self.wo.forward(&y)?)
    }
}

pub struct TextBlock {
    attention_norm: RmsNorm,
    attention: SelfAttention,
    mlp_norm: RmsNorm,
    mlp: SwiGlu,
}
impl TextBlock {
    fn new(dim: usize, heads: usize, mlp_ratio: f64, eps: f64, vb: VarBuilder) -> Result<Self> {
        Ok(Self {
            attention_norm: RmsNorm::new(&[dim], eps, vb.pp("attention_norm"))?,
            attention: SelfAttention::new(dim, heads, eps, vb.pp("attention"))?,
            mlp_norm: RmsNorm::new(&[dim], eps, vb.pp("mlp_norm"))?,
            mlp: SwiGlu::new(dim, (dim as f64 * mlp_ratio) as usize, vb.pp("mlp"))?,
        })
    }
    fn forward(&self, x: &Tensor, mask: &Tensor, cos: &Tensor, sin: &Tensor) -> Result<Tensor> {
        let x = (x + self.attention.forward(&self.attention_norm.forward(x)?, mask, cos, sin)?)?;
        Ok((&x + self.mlp.forward(&self.mlp_norm.forward(&x)?)?)?)
    }
}

fn mask_f(mask: &Tensor, dt: DType) -> Result<Tensor> {
    Ok(mask.to_dtype(dt)?.unsqueeze(D::Minus1)?)
}

pub struct TextEncoder {
    emb: Embedding,
    blocks: Vec<TextBlock>,
    head_dim: usize,
}
impl TextEncoder {
    fn new(cfg: &ModelConfig, vb: VarBuilder) -> Result<Self> {
        let emb = candle_nn::embedding(cfg.text_vocab_size, cfg.text_dim, vb.pp("text_embedding"))?;
        let blocks = (0..cfg.text_layers)
            .map(|i| {
                TextBlock::new(cfg.text_dim, cfg.text_heads, cfg.text_mlp_ratio, cfg.norm_eps, vb.pp(format!("blocks.{i}")))
            })
            .collect::<Result<_>>()?;
        Ok(Self { emb, blocks, head_dim: cfg.text_dim / cfg.text_heads })
    }
    /// ids: (B,S) u32, mask: (B,S) u8
    pub fn forward(&self, ids: &Tensor, mask: &Tensor) -> Result<Tensor> {
        let mut x = self.emb.forward(ids)?;
        let mf = mask_f(mask, x.dtype())?;
        x = x.broadcast_mul(&mf)?;
        let (cos, sin) = rope_tables(self.head_dim, ids.dim(1)?, ids.device())?;
        for b in &self.blocks {
            x = b.forward(&x, mask, &cos, &sin)?.broadcast_mul(&mf)?;
        }
        Ok(x)
    }
}

pub struct ReferenceLatentEncoder {
    in_proj: Linear,
    blocks: Vec<TextBlock>,
    head_dim: usize,
}
impl ReferenceLatentEncoder {
    fn new(cfg: &ModelConfig, vb: VarBuilder) -> Result<Self> {
        let blocks = (0..cfg.speaker_layers)
            .map(|i| {
                TextBlock::new(cfg.speaker_dim, cfg.speaker_heads, cfg.speaker_mlp_ratio, cfg.norm_eps, vb.pp(format!("blocks.{i}")))
            })
            .collect::<Result<_>>()?;
        Ok(Self {
            in_proj: linear(cfg.speaker_patched_latent_dim(), cfg.speaker_dim, vb.pp("in_proj"))?,
            blocks,
            head_dim: cfg.speaker_dim / cfg.speaker_heads,
        })
    }
    pub fn forward(&self, latent: &Tensor, mask: &Tensor) -> Result<Tensor> {
        let mut x = (self.in_proj.forward(latent)? / 6.0)?;
        let mf = mask_f(mask, x.dtype())?;
        x = x.broadcast_mul(&mf)?;
        let (cos, sin) = rope_tables(self.head_dim, x.dim(1)?, x.device())?;
        for b in &self.blocks {
            x = b.forward(&x, mask, &cos, &sin)?.broadcast_mul(&mf)?;
        }
        Ok(x)
    }
}

// ---------------------------------------------------------------- 拡散ブロック

pub struct LowRankAdaLn {
    shift_down: Linear,
    scale_down: Linear,
    gate_down: Linear,
    shift_up: Linear,
    scale_up: Linear,
    gate_up: Linear,
    eps: f64,
}
impl LowRankAdaLn {
    fn new(dim: usize, rank: usize, eps: f64, vb: VarBuilder) -> Result<Self> {
        let r = rank.clamp(1, dim);
        Ok(Self {
            shift_down: linear_no_bias(dim, r, vb.pp("shift_down"))?,
            scale_down: linear_no_bias(dim, r, vb.pp("scale_down"))?,
            gate_down: linear_no_bias(dim, r, vb.pp("gate_down"))?,
            shift_up: linear(r, dim, vb.pp("shift_up"))?,
            scale_up: linear(r, dim, vb.pp("scale_up"))?,
            gate_up: linear(r, dim, vb.pp("gate_up"))?,
            eps,
        })
    }
    /// 戻り値: (変調後の x, tanh(gate))
    fn forward(&self, x: &Tensor, cond: &Tensor) -> Result<(Tensor, Tensor)> {
        let c = cond.chunk(3, D::Minus1)?;
        let up = |down: &Linear, up: &Linear, t: &Tensor| -> Result<Tensor> {
            Ok((up.forward(&down.forward(&candle_nn::ops::silu(t)?)?)? + t)?)
        };
        let shift = up(&self.shift_down, &self.shift_up, &c[0])?.to_dtype(DType::F32)?;
        let scale = up(&self.scale_down, &self.scale_up, &c[1])?.to_dtype(DType::F32)?;
        let gate = up(&self.gate_down, &self.gate_up, &c[2])?;
        let dt = x.dtype();
        if use_fused(x) {
            let op = super::fused::RmsModulateOp { eps: self.eps as f32 };
            let h = x.contiguous()?.apply_op3_no_bwd(&scale.contiguous()?, &shift.contiguous()?, &op)?;
            return Ok((h, gate.tanh()?));
        }
        let h = rms(x, self.eps)?.broadcast_mul(&(scale + 1.0)?)?.broadcast_add(&shift)?;
        Ok((h.to_dtype(dt)?, gate.tanh()?))
    }
}

/// 条件（テキスト・話者）の K/V。サンプリングの全ステップで使い回す。
pub struct ContextKv {
    pub k_text: Tensor,
    pub v_text: Tensor,
    pub k_spk: Tensor,
    pub v_spk: Tensor,
}

pub struct JointAttention {
    wq: Linear,
    wk: Linear,
    wv: Linear,
    wk_text: Linear,
    wv_text: Linear,
    wk_speaker: Linear,
    wv_speaker: Linear,
    gate: Linear,
    wo: Linear,
    q_norm: RmsNorm,
    k_norm: RmsNorm,
    heads: usize,
    head_dim: usize,
}
impl JointAttention {
    fn new(cfg: &ModelConfig, vb: VarBuilder) -> Result<Self> {
        let (d, h) = (cfg.model_dim, cfg.num_heads);
        let hd = d / h;
        Ok(Self {
            wq: linear_no_bias(d, d, vb.pp("wq"))?,
            wk: linear_no_bias(d, d, vb.pp("wk"))?,
            wv: linear_no_bias(d, d, vb.pp("wv"))?,
            wk_text: linear_no_bias(cfg.text_dim, d, vb.pp("wk_text"))?,
            wv_text: linear_no_bias(cfg.text_dim, d, vb.pp("wv_text"))?,
            wk_speaker: linear_no_bias(cfg.speaker_dim, d, vb.pp("wk_speaker"))?,
            wv_speaker: linear_no_bias(cfg.speaker_dim, d, vb.pp("wv_speaker"))?,
            gate: linear_no_bias(d, d, vb.pp("gate"))?,
            wo: linear_no_bias(d, d, vb.pp("wo"))?,
            q_norm: RmsNorm::new(&[h, hd], cfg.norm_eps, vb.pp("q_norm"))?,
            k_norm: RmsNorm::new(&[h, hd], cfg.norm_eps, vb.pp("k_norm"))?,
            heads: h,
            head_dim: hd,
        })
    }
    fn split(&self, t: &Tensor) -> Result<Tensor> {
        let (b, s, _) = t.dims3()?;
        Ok(t.reshape((b, s, self.heads, self.head_dim))?)
    }
    pub fn project_context_kv(&self, text: &Tensor, spk: &Tensor) -> Result<ContextKv> {
        Ok(ContextKv {
            k_text: self.k_norm.forward(&self.split(&self.wk_text.forward(text)?)?)?,
            v_text: self.split(&self.wv_text.forward(text)?)?,
            k_spk: self.k_norm.forward(&self.split(&self.wk_speaker.forward(spk)?)?)?,
            v_spk: self.split(&self.wv_speaker.forward(spk)?)?,
        })
    }
    /// 先頭半分のヘッドだけ RoPE を掛ける（_apply_rotary_half）。
    fn rope_half(&self, x: &Tensor, cos: &Tensor, sin: &Tensor) -> Result<Tensor> {
        rope_heads(x, cos, sin, self.heads / 2)
    }
    fn forward(&self, x: &Tensor, kv: &ContextKv, mask: &Tensor, cos: &Tensor, sin: &Tensor) -> Result<Tensor> {
        let q = self.q_norm.forward(&self.split(&self.wq.forward(x)?)?)?;
        let k = self.k_norm.forward(&self.split(&self.wk.forward(x)?)?)?;
        let v = self.split(&self.wv.forward(x)?)?;
        let q = self.rope_half(&q, cos, sin)?;
        let k = self.rope_half(&k, cos, sin)?;
        let k = Tensor::cat(&[&k, &kv.k_text, &kv.k_spk], 1)?;
        let v = Tensor::cat(&[&v, &kv.v_text, &kv.v_spk], 1)?;
        let y = sdpa(&q, &k, &v, Some(mask))?;
        let y = (y * candle_nn::ops::sigmoid(&self.gate.forward(x)?)?)?;
        Ok(self.wo.forward(&y)?)
    }
}

pub struct DiffusionBlock {
    pub attention: JointAttention,
    mlp: SwiGlu,
    attention_adaln: LowRankAdaLn,
    mlp_adaln: LowRankAdaLn,
}
impl DiffusionBlock {
    fn new(cfg: &ModelConfig, vb: VarBuilder) -> Result<Self> {
        let d = cfg.model_dim;
        Ok(Self {
            attention: JointAttention::new(cfg, vb.pp("attention"))?,
            mlp: SwiGlu::new(d, (d as f64 * cfg.mlp_ratio) as usize, vb.pp("mlp"))?,
            attention_adaln: LowRankAdaLn::new(d, cfg.adaln_rank, cfg.norm_eps, vb.pp("attention_adaln"))?,
            mlp_adaln: LowRankAdaLn::new(d, cfg.adaln_rank, cfg.norm_eps, vb.pp("mlp_adaln"))?,
        })
    }
    fn forward(&self, x: &Tensor, cond: &Tensor, kv: &ContextKv, mask: &Tensor, cos: &Tensor, sin: &Tensor) -> Result<Tensor> {
        let (h, g) = self.attention_adaln.forward(x, cond)?;
        let x = (x + g.broadcast_mul(&self.attention.forward(&h, kv, mask, cos, sin)?)?)?;
        let (h, g) = self.mlp_adaln.forward(&x, cond)?;
        Ok((&x + g.broadcast_mul(&self.mlp.forward(&h)?)?)?)
    }
}

/// get_timestep_embedding と同じ。t: (B,) f32 → (B, dim)
pub fn timestep_embedding(t: &Tensor, dim: usize) -> Result<Tensor> {
    let half = dim / 2;
    let freqs: Vec<f32> = (0..half)
        .map(|i| 1000.0 * (-(10000f32.ln()) * i as f32 / half as f32).exp())
        .collect();
    let freqs = Tensor::from_vec(freqs, (1, half), t.device())?;
    let args = t.to_dtype(DType::F32)?.unsqueeze(1)?.broadcast_mul(&freqs)?;
    Ok(Tensor::cat(&[args.cos()?, args.sin()?], 1)?)
}

struct CondMlp {
    l0: Linear,
    l2: Linear,
    l4: Linear,
}
impl CondMlp {
    fn new(cfg: &ModelConfig, vb: VarBuilder) -> Result<Self> {
        let d = cfg.model_dim;
        Ok(Self {
            l0: linear_no_bias(cfg.timestep_embed_dim, d, vb.pp("0"))?,
            l2: linear_no_bias(d, d, vb.pp("2"))?,
            l4: linear_no_bias(d, d * 3, vb.pp("4"))?,
        })
    }
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let x = candle_nn::ops::silu(&self.l0.forward(x)?)?;
        let x = candle_nn::ops::silu(&self.l2.forward(&x)?)?;
        Ok(self.l4.forward(&x)?)
    }
}

/// エンコード済みの条件。1回の合成で1度だけ作る（話者は声ごとにキャッシュできる）。
pub struct EncodedConditions {
    pub text_state: Tensor,
    pub text_mask: Tensor,
    pub speaker_state: Tensor,
    pub speaker_mask: Tensor,
}

pub struct RfDit {
    pub cfg: ModelConfig,
    text_encoder: TextEncoder,
    text_norm: RmsNorm,
    speaker_encoder: ReferenceLatentEncoder,
    speaker_norm: RmsNorm,
    cond_module: CondMlp,
    delta_cond_module: Option<CondMlp>,
    in_proj: Linear,
    pub blocks: Vec<DiffusionBlock>,
    out_norm: RmsNorm,
    out_proj: Linear,
    rope: (Tensor, Tensor),
    /// 長さの予測器（config に無ければ None）
    pub duration: Option<super::duration::DurationPredictor>,
    /// 重みの精度（VarBuilder の dtype）。入力はこの精度にそろえて流す。
    pub dtype: DType,
}

impl RfDit {
    pub fn new(cfg: ModelConfig, vb: VarBuilder, max_seq: usize) -> Result<Self> {
        let pl = cfg.patched_latent_dim();
        let blocks = (0..cfg.num_layers)
            .map(|i| DiffusionBlock::new(&cfg, vb.pp(format!("blocks.{i}"))))
            .collect::<Result<_>>()?;
        let delta_cond_module = if cfg.meanflow { Some(CondMlp::new(&cfg, vb.pp("delta_cond_module"))?) } else { None };
        let rope = rope_tables(cfg.model_dim / cfg.num_heads, max_seq, vb.device())?;
        let duration = match &cfg.duration {
            Some(d) => Some(super::duration::DurationPredictor::new(
                cfg.text_dim,
                cfg.speaker_dim,
                d.hidden_dim,
                d.layers,
                cfg.norm_eps,
                vb.pp("duration_predictor"),
            )?),
            None => None,
        };
        Ok(Self {
            text_encoder: TextEncoder::new(&cfg, vb.pp("text_encoder"))?,
            text_norm: RmsNorm::new(&[cfg.text_dim], cfg.norm_eps, vb.pp("text_norm"))?,
            speaker_encoder: ReferenceLatentEncoder::new(&cfg, vb.pp("speaker_encoder"))?,
            speaker_norm: RmsNorm::new(&[cfg.speaker_dim], cfg.norm_eps, vb.pp("speaker_norm"))?,
            cond_module: CondMlp::new(&cfg, vb.pp("cond_module"))?,
            delta_cond_module,
            in_proj: linear(pl, cfg.model_dim, vb.pp("in_proj"))?,
            blocks,
            out_norm: RmsNorm::new(&[cfg.model_dim], cfg.norm_eps, vb.pp("out_norm"))?,
            out_proj: linear(cfg.model_dim, pl, vb.pp("out_proj"))?,
            rope,
            duration,
            dtype: vb.dtype(),
            cfg,
        })
    }

    /// 話者の参照潜在 → 話者状態。先頭に masked mean のトークンを足す。
    /// 声ごとに1回だけ計算してキャッシュすれば、毎回の合成で省ける。
    pub fn encode_speaker(&self, ref_latent: &Tensor, ref_mask: &Tensor) -> Result<(Tensor, Tensor)> {
        if self.cfg.speaker_patch_size != 1 {
            bail!("speaker_patch_size != 1 は未対応");
        }
        let ref_latent = ref_latent.to_dtype(self.dtype)?;
        let s = self.speaker_norm.forward(&self.speaker_encoder.forward(&ref_latent, ref_mask)?)?;
        let mf = mask_f(ref_mask, s.dtype())?;
        let denom = mf.sum_keepdim(1)?.clamp(1.0, f64::MAX)?;
        let mean = s.broadcast_mul(&mf)?.sum_keepdim(1)?.broadcast_div(&denom)?;
        let has_any = ref_mask.max_keepdim(1)?;
        Ok((Tensor::cat(&[&mean, &s], 1)?, Tensor::cat(&[&has_any, ref_mask], 1)?))
    }

    pub fn encode_text(&self, ids: &Tensor, mask: &Tensor) -> Result<Tensor> {
        self.text_norm.forward(&self.text_encoder.forward(ids, mask)?)
    }

    pub fn build_context_kv(&self, c: &EncodedConditions) -> Result<Vec<ContextKv>> {
        self.blocks
            .iter()
            .map(|b| b.attention.project_context_kv(&c.text_state, &c.speaker_state))
            .collect()
    }

    /// v（速度）の予測。x_t: (B,S,patched_latent_dim), t: (B,)
    pub fn forward(
        &self,
        x_t: &Tensor,
        t: &Tensor,
        c: &EncodedConditions,
        kv: &[ContextKv],
        latent_mask: Option<&Tensor>,
        delta_t: Option<&Tensor>,
    ) -> Result<Tensor> {
        let dt = x_t.dtype();
        let te = timestep_embedding(t, self.cfg.timestep_embed_dim)?.to_dtype(dt)?;
        let mut cond = self.cond_module.forward(&te)?;
        if let Some(m) = &self.delta_cond_module {
            let d = delta_t.ok_or_else(|| anyhow::anyhow!("MeanFlow には delta_t が要る"))?;
            cond = (cond + m.forward(&timestep_embedding(d, self.cfg.timestep_embed_dim)?.to_dtype(dt)?)?)?;
        }
        let cond = cond.unsqueeze(1)?;
        let (b, s, _) = x_t.dims3()?;
        let self_mask = match latent_mask {
            Some(m) => m.clone(),
            None => Tensor::ones((b, s), DType::U8, x_t.device())?,
        };
        let mask = Tensor::cat(&[&self_mask, &c.text_mask, &c.speaker_mask], 1)?;
        let mask = additive_mask(&mask, dt)?;
        let (cos, sin) = (&self.rope.0, &self.rope.1);
        let mut x = self.in_proj.forward(x_t)?;
        for (blk, kv) in self.blocks.iter().zip(kv) {
            x = blk.forward(&x, &cond, kv, &mask, cos, sin)?;
        }
        Ok(self.out_proj.forward(&self.out_norm.forward(&x)?)?.to_dtype(dt)?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// まとめた版（fused.rs）と組み合わせ版の差の最大。CUDA が無ければ何もしない。
    /// bf16 は出力の丸め1回ぶん（相対 2^-8）までずれうるので、許す差を精度ごとに変える。
    #[test]
    fn fused_ops_match_ops() -> Result<()> {
        let Ok(dev) = Device::new_cuda(0) else { return Ok(()) };
        let diff = |a: &Tensor, b: &Tensor| -> Result<f32> {
            Ok((a.to_dtype(DType::F32)? - b.to_dtype(DType::F32)?)?.abs()?.max_all()?.to_scalar::<f32>()?)
        };
        for (dt, tol) in [(DType::F32, 1e-5f32), (DType::BF16, 3e-2)] {
            let (b, s, h, dh, k) = (2usize, 37usize, 6usize, 16usize, 53usize);
            // RMSNorm（重み (H, Dh) と (D)）
            let x = Tensor::randn(0f32, 2.0, (b, s, h, dh), &dev)?.to_dtype(dt)?;
            for shape in [vec![h, dh], vec![dh]] {
                let norm = RmsNorm { weight: Tensor::randn(1f32, 0.3, shape.as_slice(), &dev)?, eps: 1e-6 };
                let d = diff(&norm.forward(&x)?, &norm.forward_ops(&x)?)?;
                assert!(d < tol * 2.0, "{dt:?} rms {shape:?}: {d}");
            }
            // AdaLN の正規化
            let x3 = x.reshape((b, s, h * dh))?;
            let scale = Tensor::randn(0f32, 0.5, (b, 1, h * dh), &dev)?;
            let shift = Tensor::randn(0f32, 0.5, (b, 1, h * dh), &dev)?;
            let op = super::super::fused::RmsModulateOp { eps: 1e-6 };
            let got = x3.apply_op3_no_bwd(&scale, &shift, &op)?;
            let want = rms(&x3, 1e-6)?.broadcast_mul(&(&scale + 1.0)?)?.broadcast_add(&shift)?.to_dtype(dt)?;
            let d = diff(&got, &want)?;
            assert!(d < tol * 4.0, "{dt:?} rms-modulate: {d}");
            // RoPE（全部のヘッドと半分）
            let (cos, sin) = rope_tables(dh, s + 5, &dev)?;
            for rot in [h, h / 2] {
                let got = rope_heads(&x, &cos, &sin, rot)?;
                let a = apply_rope(&x.narrow(2, 0, rot)?, &cos, &sin)?;
                let want = if rot == h { a } else { Tensor::cat(&[&a, &x.narrow(2, rot, h - rot)?], 2)? };
                let d = diff(&got, &want)?;
                assert!(d < tol * 4.0, "{dt:?} rope {rot}: {d}");
            }
            // softmax（最後の数列をマスク）
            let att = Tensor::randn(0f32, 3.0, (b, h, s, k), &dev)?.to_dtype(dt)?;
            let keep: Vec<u8> = (0..b * k).map(|i| u8::from(i % k < k - 7)).collect();
            let mask = additive_mask(&Tensor::from_vec(keep, (b, k), &dev)?, dt)?;
            let op = super::super::fused::ScaledMaskedSoftmax { scale: 1.0 / (dh as f32).sqrt() };
            let got = att.apply_op2_no_bwd(&mask, &op)?;
            let want = softmax_ops(&att, Some(&mask), dh, dt)?;
            let d = diff(&got, &want)?;
            assert!(d < tol, "{dt:?} softmax: {d}");
        }
        Ok(())
    }
}
