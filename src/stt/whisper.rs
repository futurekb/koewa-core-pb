//! Whisper のモデル（エンコーダ＋デコーダ、HF の safetensors）。
//! candle-transformers の whisper を元に、次を変えた。
//! - 精度を選べる（f16 / bf16 / f32）。candle-transformers は f32 でしか動かない（マスクと位置埋め込みを f32 で作るため）。
//!   large-v3-turbo は f16 で重みが 1.6 GB、f32 だと 3.2 GB になる。
//! - デコーダの自己注意にキャッシュを持つ（candle-transformers は 1 トークンごとに全体を計算し直す）。
//! - ビーム（バッチ）の並べ替えと、音声側の注意をビームで使い回す（K・V は 1 本だけ持つ）。
//! - GELU は誤差関数を使う正確な形（HF と同じ。candle-transformers は tanh の近似）。
//!
//! softmax は f32 で計算する。CUDA の bf16 / f32 では、softmax・バイアス + GELU・バイアス + 残差を tts/fused.rs の 1 回のカーネルで行う。

use anyhow::{Result, bail};
use candle_core::{D, DType, Device, Module, Tensor};
use candle_nn::{Conv1d, Conv1dConfig, Embedding, LayerNorm, Linear, VarBuilder, linear, linear_no_bias};

/// LayerNorm の eps（HF の WhisperConfig は固定で 1e-5）
const LN_EPS: f64 = 1e-5;

#[derive(Debug, Clone, PartialEq)]
pub struct WhisperConfig {
    pub num_mel_bins: usize,
    pub d_model: usize,
    pub encoder_heads: usize,
    pub encoder_layers: usize,
    pub encoder_ffn_dim: usize,
    pub decoder_heads: usize,
    pub decoder_layers: usize,
    pub decoder_ffn_dim: usize,
    pub vocab_size: usize,
    /// エンコーダの出力の長さ（1500 = 30 秒）
    pub max_source_positions: usize,
    /// デコーダが扱えるトークンの数（448）
    pub max_target_positions: usize,
}

impl WhisperConfig {
    /// HF の config.json から読む
    pub fn from_json(s: &str) -> Result<Self> {
        let v: serde_json::Value = serde_json::from_str(s)?;
        let u = |k: &str| -> Result<usize> {
            v[k].as_u64().map(|x| x as usize).ok_or_else(|| anyhow::anyhow!("whisper config: {k}"))
        };
        if v["activation_function"].as_str().is_some_and(|a| a != "gelu") {
            bail!("whisper config: activation_function {} は未対応（gelu だけ）", v["activation_function"]);
        }
        if v["scale_embedding"].as_bool().unwrap_or(false) {
            bail!("whisper config: scale_embedding = true は未対応");
        }
        Ok(Self {
            num_mel_bins: u("num_mel_bins")?,
            d_model: u("d_model")?,
            encoder_heads: u("encoder_attention_heads")?,
            encoder_layers: u("encoder_layers")?,
            encoder_ffn_dim: u("encoder_ffn_dim")?,
            decoder_heads: u("decoder_attention_heads")?,
            decoder_layers: u("decoder_layers")?,
            decoder_ffn_dim: u("decoder_ffn_dim")?,
            vocab_size: u("vocab_size")?,
            max_source_positions: u("max_source_positions")?,
            max_target_positions: u("max_target_positions")?,
        })
    }
}

fn layer_norm(size: usize, vb: VarBuilder) -> Result<LayerNorm> {
    Ok(LayerNorm::new(vb.get(size, "weight")?, vb.get(size, "bias")?, LN_EPS))
}

/// (B, T, H·Dh) → (B, H, T, Dh)
fn split_heads(x: &Tensor, heads: usize) -> Result<Tensor> {
    let (b, t, d) = x.dims3()?;
    Ok(x.reshape((b, t, heads, d / heads))?.transpose(1, 2)?.contiguous()?)
}

/// (B, H, T, Dh) → (B, T, H·Dh)
fn merge_heads(x: &Tensor) -> Result<Tensor> {
    let (b, h, t, dh) = x.dims4()?;
    Ok(x.transpose(1, 2)?.reshape((b, t, h * dh))?)
}

/// softmax(q·kᵀ + mask)·v。q はスケール済み。mask は (T, S) の f32 の加算マスク。
/// CUDA の bf16 / f32 でマスクが無いときは、softmax を 1 回のカーネルで行う（tts/fused.rs。
/// エンコーダのスコアは 1 層 20 × 1500 × 1500 あり、f32 への変換と softmax を別々に行うと行列積より重い）
fn attend(q: &Tensor, k: &Tensor, v: &Tensor, mask: Option<&Tensor>) -> Result<Tensor> {
    let att = q.matmul(&k.t()?)?;
    let w = match mask {
        None if att.device().is_cuda() && matches!(att.dtype(), DType::BF16 | DType::F32) => fused_softmax(&att)?,
        _ => {
            let att = att.to_dtype(DType::F32)?;
            let att = match mask {
                Some(m) => att.broadcast_add(m)?,
                None => att,
            };
            candle_nn::ops::softmax_last_dim(&att)?.to_dtype(v.dtype())?
        }
    };
    Ok(w.matmul(v)?)
}

/// att: (..., T, S) の最後の次元の softmax（f32 で計算して att の精度で返す）
fn fused_softmax(att: &Tensor) -> Result<Tensor> {
    let dims = att.dims().to_vec();
    let (t, s) = (dims[dims.len() - 2], dims[dims.len() - 1]);
    let lead: usize = dims[..dims.len() - 2].iter().product();
    let a4 = att.reshape((1, lead, t, s))?;
    let zero = Tensor::zeros((1, 1, 1, s), att.dtype(), att.device())?;
    let op = crate::tts::fused::ScaledMaskedSoftmax { scale: 1.0 };
    Ok(a4.apply_op2_no_bwd(&zero, &op)?.reshape(dims)?)
}

/// CUDA の bf16 / f32 なら、バイアスの足し算を次の処理と 1 回のカーネルにまとめる（tts/fused.rs）
fn use_fused(x: &Tensor) -> bool {
    x.device().is_cuda() && matches!(x.dtype(), DType::BF16 | DType::F32)
}

/// x·wᵀ（バイアスは足さない）。x: (..., in)
fn matmul_weight(x: &Tensor, l: &Linear) -> Result<Tensor> {
    let mut dims = x.dims().to_vec();
    let inner = dims.pop().unwrap_or(1);
    let w = l.weight();
    dims.push(w.dim(0)?);
    Ok(x.reshape(((), inner))?.matmul(&w.t()?)?.reshape(dims)?)
}

/// res + l(x)
fn linear_residual(l: &Linear, x: &Tensor, res: &Tensor) -> Result<Tensor> {
    if let Some(b) = l.bias().filter(|_| use_fused(x)) {
        return Ok(matmul_weight(x, l)?.apply_op3_no_bwd(b, &res.contiguous()?, &crate::tts::fused::BiasResidualOp)?);
    }
    Ok((res + l.forward(x)?)?)
}

/// gelu(l(x))
fn linear_gelu(l: &Linear, x: &Tensor) -> Result<Tensor> {
    if let Some(b) = l.bias().filter(|_| use_fused(x)) {
        return Ok(matmul_weight(x, l)?.apply_op2_no_bwd(b, &crate::tts::fused::BiasGeluOp)?);
    }
    Ok(l.forward(x)?.gelu_erf()?)
}

struct Attention {
    /// q は 1/√Dh を重みに掛けておく（Dh = 64 なら 1/8 で、bf16 でも丸めが起きない）
    q: Linear,
    k: Linear,
    v: Linear,
    out: Linear,
    heads: usize,
}

impl Attention {
    fn new(d: usize, heads: usize, vb: VarBuilder) -> Result<Self> {
        let scale = ((d / heads) as f64).powf(-0.5);
        let q = linear(d, d, vb.pp("q_proj"))?;
        let q = Linear::new((q.weight() * scale)?, q.bias().map(|b| b * scale).transpose()?);
        Ok(Self {
            q,
            k: linear_no_bias(d, d, vb.pp("k_proj"))?,
            v: linear(d, d, vb.pp("v_proj"))?,
            out: linear(d, d, vb.pp("out_proj"))?,
            heads,
        })
    }

    /// x の q（スケール済み）
    fn query(&self, x: &Tensor) -> Result<Tensor> {
        split_heads(&self.q.forward(x)?, self.heads)
    }

    fn key_value(&self, x: &Tensor) -> Result<(Tensor, Tensor)> {
        Ok((split_heads(&self.k.forward(x)?, self.heads)?, split_heads(&self.v.forward(x)?, self.heads)?))
    }
}

struct Mlp {
    fc1: Linear,
    fc2: Linear,
    ln: LayerNorm,
}

impl Mlp {
    fn new(d: usize, ffn: usize, vb: &VarBuilder) -> Result<Self> {
        Ok(Self {
            fc1: linear(d, ffn, vb.pp("fc1"))?,
            fc2: linear(ffn, d, vb.pp("fc2"))?,
            ln: layer_norm(d, vb.pp("final_layer_norm"))?,
        })
    }
    /// x + fc2(gelu(fc1(ln(x))))
    fn residual(&self, x: &Tensor) -> Result<Tensor> {
        let h = linear_gelu(&self.fc1, &self.ln.forward(x)?)?;
        linear_residual(&self.fc2, &h, x)
    }
}

struct EncoderLayer {
    attn: Attention,
    attn_ln: LayerNorm,
    mlp: Mlp,
}

impl EncoderLayer {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let h = self.attn_ln.forward(x)?;
        let q = self.attn.query(&h)?;
        let (k, v) = self.attn.key_value(&h)?;
        let x = linear_residual(&self.attn.out, &merge_heads(&attend(&q, &k, &v, None)?)?, x)?;
        self.mlp.residual(&x)
    }
}

struct DecoderLayer {
    self_attn: Attention,
    self_ln: LayerNorm,
    cross_attn: Attention,
    cross_ln: LayerNorm,
    mlp: Mlp,
}

#[derive(Clone)]
/// デコーダの状態（ビームの数 B ぶん）。音声側の K・V はビームで同じなので 1 本だけ持つ
pub struct DecoderState {
    /// 層ごとの自己注意の K・V: (B, H, これまでの長さ, Dh)
    self_kv: Vec<Option<(Tensor, Tensor)>>,
    /// 層ごとの音声側の K・V: (H, S, Dh)
    cross_kv: Vec<(Tensor, Tensor)>,
    /// これまでに入れたトークンの数
    pub len: usize,
    pub batch: usize,
}

impl DecoderState {
    /// ビームを並べ替える（新しい i 番目のビームは、いまの src[i] 番目から続く）。数が変わってもよい
    pub fn reorder(&mut self, src: &[u32]) -> Result<()> {
        let Some(Some((k0, _))) = self.self_kv.first() else {
            self.batch = src.len();
            return Ok(());
        };
        let idx = Tensor::new(src, k0.device())?;
        for kv in self.self_kv.iter_mut().flatten() {
            *kv = (kv.0.index_select(&idx, 0)?, kv.1.index_select(&idx, 0)?);
        }
        self.batch = src.len();
        Ok(())
    }
}

pub struct Whisper {
    pub cfg: WhisperConfig,
    conv1: Conv1d,
    conv2: Conv1d,
    enc_pos: Tensor,
    enc_layers: Vec<EncoderLayer>,
    enc_ln: LayerNorm,
    tok_emb: Embedding,
    dec_pos: Tensor,
    dec_layers: Vec<DecoderLayer>,
    dec_ln: LayerNorm,
    dtype: DType,
    device: Device,
}

impl Whisper {
    pub fn new(cfg: WhisperConfig, vb: VarBuilder) -> Result<Self> {
        let d = cfg.d_model;
        let (enc, dec) = (vb.pp("model.encoder"), vb.pp("model.decoder"));
        let conv = |cin: usize, stride: usize, vb: VarBuilder| -> Result<Conv1d> {
            let c = Conv1dConfig { padding: 1, stride, dilation: 1, groups: 1, cudnn_fwd_algo: None };
            Ok(Conv1d::new(vb.get((d, cin, 3), "weight")?, Some(vb.get(d, "bias")?), c))
        };
        let enc_layers = (0..cfg.encoder_layers)
            .map(|i| {
                let vb = enc.pp(format!("layers.{i}"));
                Ok(EncoderLayer {
                    attn: Attention::new(d, cfg.encoder_heads, vb.pp("self_attn"))?,
                    attn_ln: layer_norm(d, vb.pp("self_attn_layer_norm"))?,
                    mlp: Mlp::new(d, cfg.encoder_ffn_dim, &vb)?,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let dec_layers = (0..cfg.decoder_layers)
            .map(|i| {
                let vb = dec.pp(format!("layers.{i}"));
                Ok(DecoderLayer {
                    self_attn: Attention::new(d, cfg.decoder_heads, vb.pp("self_attn"))?,
                    self_ln: layer_norm(d, vb.pp("self_attn_layer_norm"))?,
                    cross_attn: Attention::new(d, cfg.decoder_heads, vb.pp("encoder_attn"))?,
                    cross_ln: layer_norm(d, vb.pp("encoder_attn_layer_norm"))?,
                    mlp: Mlp::new(d, cfg.decoder_ffn_dim, &vb)?,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(Self {
            conv1: conv(cfg.num_mel_bins, 1, enc.pp("conv1"))?,
            conv2: conv(d, 2, enc.pp("conv2"))?,
            enc_pos: enc.get((cfg.max_source_positions, d), "embed_positions.weight")?,
            enc_layers,
            enc_ln: layer_norm(d, enc.pp("layer_norm"))?,
            tok_emb: Embedding::new(dec.get((cfg.vocab_size, d), "embed_tokens.weight")?, d),
            dec_pos: dec.get((cfg.max_target_positions, d), "embed_positions.weight")?,
            dec_layers,
            dec_ln: layer_norm(d, dec.pp("layer_norm"))?,
            dtype: vb.dtype(),
            device: vb.device().clone(),
            cfg,
        })
    }

    pub fn dtype(&self) -> DType {
        self.dtype
    }
    pub fn device(&self) -> &Device {
        &self.device
    }

    /// mel: (n_mels × 3000) の行優先（f32）→ エンコーダの出力 (1, 1500, D)
    pub fn encode(&self, mel: &[f32]) -> Result<Tensor> {
        let frames = 2 * self.cfg.max_source_positions;
        if mel.len() != self.cfg.num_mel_bins * frames {
            bail!("メルの大きさが {}（{} × {} のはず）", mel.len(), self.cfg.num_mel_bins, frames);
        }
        let x = Tensor::from_slice(mel, (1, self.cfg.num_mel_bins, frames), &self.device)?.to_dtype(self.dtype)?;
        let x = self.conv1.forward(&x)?.gelu_erf()?;
        let x = self.conv2.forward(&x)?.gelu_erf()?.transpose(1, 2)?;
        let mut x = x.broadcast_add(&self.enc_pos)?;
        for l in &self.enc_layers {
            x = l.forward(&x)?;
        }
        Ok(self.enc_ln.forward(&x)?)
    }

    /// エンコーダの出力から、デコーダの状態（ビーム 1 本）を作る
    pub fn start(&self, audio: &Tensor) -> Result<DecoderState> {
        let cross_kv = self
            .dec_layers
            .iter()
            .map(|l| {
                let (k, v) = l.cross_attn.key_value(audio)?;
                Ok((k.squeeze(0)?, v.squeeze(0)?))
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(DecoderState { self_kv: vec![None; self.dec_layers.len()], cross_kv, len: 0, batch: 1 })
    }

    /// tokens: (B, T) の続きを入れて、最後の層の出力 (B, T, D) を返す
    pub fn decode(&self, tokens: &Tensor, st: &mut DecoderState) -> Result<Tensor> {
        let (b, t) = tokens.dims2()?;
        if b != st.batch {
            bail!("ビームの数が合わない（入力 {b}・状態 {}）", st.batch);
        }
        if st.len + t > self.cfg.max_target_positions {
            bail!("デコーダの長さの上限 {} を超える", self.cfg.max_target_positions);
        }
        let mut x = self.tok_emb.forward(tokens)?.broadcast_add(&self.dec_pos.narrow(0, st.len, t)?)?;
        // 2 つ以上まとめて入れるときだけ、後ろを見ないマスクが要る
        let mask = if t > 1 { Some(causal_mask(t, st.len, &self.device)?) } else { None };
        for (l, (kv, cross)) in self.dec_layers.iter().zip(st.self_kv.iter_mut().zip(&st.cross_kv)) {
            let h = l.self_ln.forward(&x)?;
            let q = l.self_attn.query(&h)?;
            let (k, v) = l.self_attn.key_value(&h)?;
            let (k, v) = match kv.take() {
                Some((pk, pv)) => (Tensor::cat(&[&pk, &k], 2)?, Tensor::cat(&[&pv, &v], 2)?),
                None => (k, v),
            };
            let a = attend(&q, &k, &v, mask.as_ref())?;
            *kv = Some((k, v));
            x = linear_residual(&l.self_attn.out, &merge_heads(&a)?, &x)?;

            let h = l.cross_ln.forward(&x)?;
            let a = cross_attend(&l.cross_attn.query(&h)?, &cross.0, &cross.1)?;
            x = linear_residual(&l.cross_attn.out, &a, &x)?;
            x = l.mlp.residual(&x)?;
        }
        st.len += t;
        Ok(self.dec_ln.forward(&x)?)
    }

    /// デコーダの出力 (B, T, D) → 語彙の対数オッズ (B, T, V)（f32）
    pub fn logits(&self, h: &Tensor) -> Result<Tensor> {
        let (b, t, d) = h.dims3()?;
        let y = h.reshape((b * t, d))?.matmul(&self.tok_emb.embeddings().t()?)?;
        Ok(y.reshape((b, t, self.cfg.vocab_size))?.to_dtype(DType::F32)?)
    }
}

/// q: (B, H, T, Dh)、k・v: (H, S, Dh)（ビームで共通）→ (B, T, H·Dh)
fn cross_attend(q: &Tensor, k: &Tensor, v: &Tensor) -> Result<Tensor> {
    let (b, h, t, dh) = q.dims4()?;
    // ビームと時刻をまとめて 1 つの行列にする: (H, B·T, Dh)
    let q = q.transpose(0, 1)?.contiguous()?.reshape((h, b * t, dh))?;
    let y = attend(&q, k, v, None)?; // (H, B·T, Dh)
    Ok(y.reshape((h, b, t, dh))?.permute((1, 2, 0, 3))?.reshape((b, t, h * dh))?)
}

/// 新しい t 個のトークン（前に past 個ある）が、自分より後ろを見ないための (t, past + t) の加算マスク
fn causal_mask(t: usize, past: usize, dev: &Device) -> Result<Tensor> {
    let m: Vec<f32> =
        (0..t).flat_map(|i| (0..past + t).map(move |j| if j > past + i { f32::NEG_INFINITY } else { 0.0 })).collect();
    Ok(Tensor::from_vec(m, (t, past + t), dev)?)
}

/// (B, V) の f32 を行ごとの Vec に
pub fn rows(x: &Tensor) -> Result<Vec<Vec<f32>>> {
    Ok(x.to_dtype(DType::F32)?.to_vec2::<f32>()?)
}

/// (B, T, V) の t 番目 → (B, V)
pub fn at(x: &Tensor, t: usize) -> Result<Tensor> {
    Ok(x.narrow(1, t, 1)?.squeeze(1)?)
}

/// 最後の次元の softmax（f32）
pub fn softmax(x: &Tensor) -> Result<Tensor> {
    Ok(candle_nn::ops::softmax(&x.to_dtype(DType::F32)?, D::Minus1)?)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// CUDA の融合した演算（バイアス + GELU・バイアス + 残差・softmax）が、CPU の組み合わせ版と同じ値になる。CUDA が無ければ何もしない
    #[test]
    fn fused_ops_match_cpu() -> Result<()> {
        let Ok(gpu) = crate::device::parse_device("cuda") else { return Ok(()) };
        let cpu = Device::Cpu;
        let x = Tensor::randn(0f32, 1.0, (2, 7, 48), &cpu)?;
        let r = Tensor::randn(0f32, 1.0, (2, 7, 32), &cpu)?;
        let l1 = Linear::new(Tensor::randn(0f32, 0.3, (32, 48), &cpu)?, Some(Tensor::randn(0f32, 1.0, 32, &cpu)?));
        let on = |t: &Tensor| t.to_device(&gpu);
        let lg = Linear::new(on(l1.weight())?, l1.bias().map(on).transpose()?);
        let diff = |a: &Tensor, b: &Tensor| -> Result<f32> {
            Ok((a.to_device(&cpu)? - b)?.abs()?.max_all()?.to_scalar::<f32>()?)
        };
        let d = diff(&linear_gelu(&lg, &on(&x)?)?, &linear_gelu(&l1, &x)?)?;
        assert!(d < 1e-4, "bias + gelu: {d}");
        let d = diff(&linear_residual(&lg, &on(&x)?, &on(&r)?)?, &linear_residual(&l1, &x, &r)?)?;
        assert!(d < 1e-4, "bias + residual: {d}");
        let q = Tensor::randn(0f32, 1.0, (1, 3, 5, 8), &cpu)?;
        let k = Tensor::randn(0f32, 1.0, (1, 3, 9, 8), &cpu)?;
        let d = diff(&attend(&on(&q)?, &on(&k)?, &on(&k)?, None)?, &attend(&q, &k, &k, None)?)?;
        assert!(d < 1e-5, "softmax: {d}");
        Ok(())
    }

    #[test]
    fn causal_mask_hides_future() -> Result<()> {
        let m = causal_mask(2, 1, &Device::Cpu)?.to_vec2::<f32>()?;
        assert_eq!(m[0], vec![0.0, 0.0, f32::NEG_INFINITY]);
        assert_eq!(m[1], vec![0.0, 0.0, 0.0]);
        Ok(())
    }

    /// 小さな乱数の重みで、キャッシュを使って 1 つずつ入れた結果と、まとめて入れた結果が同じ
    #[test]
    fn incremental_decode_matches_full() -> Result<()> {
        let dev = Device::Cpu;
        let cfg = WhisperConfig {
            num_mel_bins: 4,
            d_model: 8,
            encoder_heads: 2,
            encoder_layers: 1,
            encoder_ffn_dim: 16,
            decoder_heads: 2,
            decoder_layers: 2,
            decoder_ffn_dim: 16,
            vocab_size: 11,
            max_source_positions: 5,
            max_target_positions: 8,
        };
        let varmap = candle_nn::VarMap::new();
        let vb = VarBuilder::from_varmap(&varmap, DType::F32, &dev);
        let m = Whisper::new(cfg.clone(), vb)?;
        // VarMap は 0 で作るので、乱数で上書きする（モデルの中のテンソルは同じ記憶域を指している）
        for var in varmap.all_vars() {
            var.set(&Tensor::randn(0f32, 0.5, var.shape(), &dev)?)?;
        }
        let mel: Vec<f32> = (0..4 * 10).map(|i| (i as f32 * 0.37).sin()).collect();
        let audio = m.encode(&mel)?;
        let toks = [1u32, 4, 7, 2];

        let mut st = m.start(&audio)?;
        let full = m.decode(&Tensor::new(&toks[..], &dev)?.unsqueeze(0)?, &mut st)?;
        let mut st = m.start(&audio)?;
        let mut parts = Vec::new();
        for &t in &toks {
            parts.push(m.decode(&Tensor::new(&[t], &dev)?.unsqueeze(0)?, &mut st)?);
        }
        let inc = Tensor::cat(&parts, 1)?;
        let diff = (&full - inc)?.abs()?.max_all()?.to_scalar::<f32>()?;
        assert!(diff < 1e-5, "{diff}");

        // ビームを 1 → 3 に増やして並べ替えても、同じ入力なら同じ出力
        let mut st = m.start(&audio)?;
        m.decode(&Tensor::new(&toks[..2], &dev)?.unsqueeze(0)?, &mut st)?;
        st.reorder(&[0, 0, 0])?;
        let y = m.decode(&Tensor::new(&[[toks[2]], [toks[2]], [toks[2]]], &dev)?, &mut st)?;
        let want = full.narrow(1, 2, 1)?;
        for i in 0..3 {
            let d = (y.narrow(0, i, 1)? - &want)?.abs()?.max_all()?.to_scalar::<f32>()?;
            assert!(d < 1e-5, "beam {i}: {d}");
        }
        Ok(())
    }
}
