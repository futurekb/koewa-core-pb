//! DACVAE のデコーダ（潜在 → 波形）とエンコーダ（波形 → 潜在）の candle 移植。
//! 元: facebookresearch/dacvae の Decoder と、koewa-suite/irodori_tts/codec.py の使い方
//! （透かしの枝は通さず、wm_model.encoder_block.forward_no_conv だけを通す）。
//! 重みは tools/export_dacvae_decoder.py で weight_norm を畳み込んだ safetensors。
//!
//! 順伝播で通るのは DecoderBlock の偶数番目のまとまり（Snake → 転置畳み込み → 残差 d=1,3,9）だけ。
//! ELU の枝（透かし用のアップ/ダウンサンプラ）は使わないので読まない。

use anyhow::Result;
use candle_core::{Module, Tensor};
use candle_nn::{Conv1d, Conv1dConfig, ConvTranspose1d, ConvTranspose1dConfig, VarBuilder};

struct Snake {
    alpha: Tensor,
    inv: Tensor,
}
impl Snake {
    fn new(ch: usize, vb: VarBuilder) -> Result<Self> {
        let alpha = vb.get((1, ch, 1), "alpha")?;
        let inv = (&alpha + 1e-9)?.recip()?;
        Ok(Self { alpha, inv })
    }
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        // 空の入力（長さ 0）はまとめた版に渡さない（CPU は chunks(0)、CUDA は要素 0 の起動になる）
        let f32_in = x.dtype() == candle_core::DType::F32 && self.alpha.dtype() == candle_core::DType::F32;
        if f32_in && x.elem_count() > 0 {
            return Ok(x.contiguous()?.apply_op2_no_bwd(&self.alpha.contiguous()?, &super::snake::SnakeOp)?);
        }
        self.forward_ops(x)
    }
    /// candle の演算を組み合わせる版（f32 以外で使う。テストの基準にもする）
    fn forward_ops(&self, x: &Tensor) -> Result<Tensor> {
        let s = x.broadcast_mul(&self.alpha)?.sin()?.sqr()?;
        Ok((x + s.broadcast_mul(&self.inv)?)?)
    }
}

fn conv(cin: usize, cout: usize, k: usize, dil: usize, vb: VarBuilder) -> Result<Conv1d> {
    let cfg = Conv1dConfig { padding: (k - 1) * dil / 2, stride: 1, dilation: dil, groups: 1, cudnn_fwd_algo: None };
    let w = vb.get((cout, cin, k), "weight")?;
    let b = vb.get(cout, "bias")?;
    Ok(Conv1d::new(w, Some(b), cfg))
}

/// カーネル幅 1 の畳み込みを行列積 W (Cout, Cin) @ x (Cin, L) で計算する。
/// candle の conv1d は im2col → 行列積 → 転置コピーを通るので、幅 1 では行列積だけのほうが 4〜5 倍速い
/// （RTX 3060、96ch × 159360 で 4.1 ms → 0.9 ms）。
struct Pointwise {
    w: Tensor,
    b: Tensor,
}
impl Pointwise {
    fn new(cin: usize, cout: usize, vb: VarBuilder) -> Result<Self> {
        let w = vb.get((cout, cin, 1), "weight")?.reshape((1, cout, cin))?;
        let b = vb.get(cout, "bias")?.reshape((1, cout, 1))?;
        Ok(Self { w, b })
    }
    /// x: (B, Cin, L) → (B, Cout, L)
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        Ok(self.w.broadcast_matmul(x)?.broadcast_add(&self.b)?)
    }
    /// forward(x) + res。CUDA の f32 ではバイアスと残差を1回で足す（codec_ops.rs）。
    fn forward_residual(&self, x: &Tensor, res: &Tensor) -> Result<Tensor> {
        if cuda_f32(x) {
            let y = self.w.broadcast_matmul(x)?;
            let b = self.b.flatten_all()?;
            return Ok(y.apply_op3_no_bwd(&b, &res.contiguous()?, &super::codec_ops::BiasResidual)?);
        }
        Ok((self.forward(x)? + res)?)
    }
}

/// codec_ops.rs のまとめた演算を使うか（CUDA の f32 だけ）
fn cuda_f32(x: &Tensor) -> bool {
    x.device().is_cuda() && x.dtype() == candle_core::DType::F32
}

/// ResidualUnit（Snake・k7 dilation → Snake・k1、長さは変わらない）
struct ResUnit {
    a0: Snake,
    c1: Conv1d,
    a2: Snake,
    c3: Pointwise,
}
impl ResUnit {
    fn new(dim: usize, dil: usize, vb: VarBuilder) -> Result<Self> {
        let b = vb.pp("block");
        Ok(Self {
            a0: Snake::new(dim, b.pp("0"))?,
            c1: conv(dim, dim, 7, dil, b.pp("1"))?,
            a2: Snake::new(dim, b.pp("2"))?,
            c3: Pointwise::new(dim, dim, b.pp("3"))?,
        })
    }
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let y = self.c1.forward(&self.a0.forward(x)?)?;
        self.c3.forward_residual(&self.a2.forward(&y)?, x)
    }
}

/// 転置畳み込み（padding・output_padding つき）。
/// candle の CUDA 版は padding = 0 のときだけ行列積＋col2im の速い経路を使い、それ以外は素朴なカーネルになる
/// （RTX 3060 でデコード全体が 1970 ms → PyTorch は 63 ms）。
/// そこで padding 0 で計算してから両端を切り落とす。出力の各位置の値は padding つきと同じになる。
/// candle 0.9.2 の padding 0 の経路はバッチが 2 以上だと値が合わない（CPU のテストで確認）ので、1件ずつ計算する。
///
/// CUDA の f32 では別の計算にする。カーネル幅が 2s なので、出力の位置 q·s + r（位相 r）には
/// w[:, :, r]ᵀ x[q] と w[:, :, r+s]ᵀ x[q-1] の2つだけが効く。これは「幅 2・出力 s×Cout チャネルの普通の畳み込み」で、
/// その出力を位相ごとに並べ替えれば転置畳み込みになる（並べ替え・切り落とし・バイアスは codec_ops.rs で1回）。
/// col2im の大きな中間テンソル（L × k × Cout）を作らずに済む。
struct ConvTr {
    inner: ConvTranspose1d,
    /// 幅 2 の畳み込みの重み (s×Cout, Cin, 2)。[r×Cout + co, ci, 0] = w[ci, co, r+s]、[.., 1] = w[ci, co, r]
    poly_w: Tensor,
    bias: Tensor,
    stride: usize,
    padding: usize,
    output_padding: usize,
}
impl ConvTr {
    fn new(cin: usize, cout: usize, stride: usize, vb: VarBuilder) -> Result<Self> {
        let k = 2 * stride;
        let padding = stride.div_ceil(2);
        let output_padding = stride % 2;
        // 切り落とすだけで済むのは、output_padding の分が padding 0 の出力の内側に収まるとき
        anyhow::ensure!(output_padding <= padding, "convtr: output_padding {output_padding} > padding {padding}");
        let w = vb.get((cin, cout, k), "weight")?;
        let bias = vb.get(cout, "bias")?;
        // (Cin, Cout, s) → (s×Cout, Cin)
        let pack = |t: Tensor| -> Result<Tensor> { Ok(t.permute((2, 1, 0))?.reshape((stride * cout, cin))?) };
        let poly_w = Tensor::stack(&[pack(w.narrow(2, stride, stride)?)?, pack(w.narrow(2, 0, stride)?)?], 2)?;
        let cfg = ConvTranspose1dConfig { padding: 0, output_padding: 0, stride, dilation: 1, groups: 1 };
        let inner = ConvTranspose1d::new(w, Some(bias.clone()), cfg);
        Ok(Self { inner, poly_w, bias, stride, padding, output_padding })
    }
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        if cuda_f32(x) {
            return self.forward_poly(x);
        }
        let outs = (0..x.dim(0)?)
            .map(|i| self.forward_one(&x.narrow(0, i, 1)?))
            .collect::<Result<Vec<_>>>()?;
        Ok(Tensor::cat(&outs, 0)?)
    }
    /// x: (1, C, L)
    fn forward_one(&self, x: &Tensor) -> Result<Tensor> {
        let full = self.inner.forward(x)?;
        // padding つきの長さ = (L-1)*s + k - 2p + op
        let len = full.dim(2)? - 2 * self.padding + self.output_padding;
        Ok(full.narrow(2, self.padding, len)?.contiguous()?)
    }
    /// 幅 2 の畳み込み → 並べ替え（CUDA の f32）
    fn forward_poly(&self, x: &Tensor) -> Result<Tensor> {
        let l = x.dim(2)?;
        // 両端に 0 を 1 つずつ足すと、出力の長さは L+1（padding 0 の転置畳み込みの (L+1)·s 個に対応）
        let y = x.conv1d(&self.poly_w, 1, 1, 1, 1)?;
        let len = (l + 1) * self.stride - 2 * self.padding + self.output_padding;
        let op = super::codec_ops::Interleave { stride: self.stride, padding: self.padding, len };
        Ok(y.apply_op2_no_bwd(&self.bias, &op)?)
    }
}

struct DecoderBlock {
    snake: Snake,
    up: ConvTr,
    res: [ResUnit; 3],
}
impl DecoderBlock {
    fn new(cin: usize, cout: usize, stride: usize, vb: VarBuilder) -> Result<Self> {
        let b = vb.pp("block");
        let up = ConvTr::new(cin, cout, stride, b.pp("1"))?;
        Ok(Self {
            snake: Snake::new(cin, b.pp("0"))?,
            up,
            res: [
                ResUnit::new(cout, 1, b.pp("4"))?,
                ResUnit::new(cout, 3, b.pp("5"))?,
                ResUnit::new(cout, 9, b.pp("8"))?,
            ],
        })
    }
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let mut x = self.up.forward(&self.snake.forward(x)?)?;
        for r in &self.res {
            x = r.forward(&x)?;
        }
        Ok(x)
    }
}

/// 時間を stride 分の 1 にする畳み込み（カーネル幅 2s・padding s/2）
fn down_conv(cin: usize, cout: usize, stride: usize, vb: VarBuilder) -> Result<Conv1d> {
    let cfg = Conv1dConfig { padding: stride / 2, stride, dilation: 1, groups: 1, cudnn_fwd_algo: None };
    let w = vb.get((cout, cin, 2 * stride), "weight")?;
    let b = vb.get(cout, "bias")?;
    Ok(Conv1d::new(w, Some(b), cfg))
}

struct EncoderBlock {
    res: [ResUnit; 3],
    snake: Snake,
    down: Conv1d,
}
impl EncoderBlock {
    fn new(dim: usize, stride: usize, vb: VarBuilder) -> Result<Self> {
        let b = vb.pp("block");
        let half = dim / 2;
        Ok(Self {
            res: [ResUnit::new(half, 1, b.pp("0"))?, ResUnit::new(half, 3, b.pp("1"))?, ResUnit::new(half, 9, b.pp("2"))?],
            snake: Snake::new(half, b.pp("3"))?,
            down: down_conv(half, dim, stride, b.pp("4"))?,
        })
    }
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let mut x = x.clone();
        for r in &self.res {
            x = r.forward(&x)?;
        }
        Ok(self.down.forward(&self.snake.forward(&x)?)?)
    }
}

/// 波形の長さを hop の倍数にする、右側の折り返しの詰め物（PyTorch の reflect）
fn reflect_pad_right(samples: &[f32], hop: usize) -> Vec<f32> {
    let mut out = samples.to_vec();
    let rest = samples.len() % hop;
    if rest != 0 {
        let n = samples.len();
        // 端の値は繰り返さない。詰める長さは n より短いこと（呼び出し側が確かめる）
        out.extend((0..hop - rest).map(|i| samples[n - 2 - i]));
    }
    out
}

/// DACVAE のエンコーダ（48kHz の波形 → 潜在の平均）。参照音声から声を作るときだけ使う。
/// 重みは tools/export_dacvae_encoder.py で書き出した safetensors。
pub struct DacvaeEncoder {
    first: Conv1d,
    blocks: Vec<EncoderBlock>,
    last_snake: Snake,
    last_conv: Conv1d,
    in_proj: Pointwise,
    latent_dim: usize,
    pub sample_rate: u32,
    /// 潜在1フレームあたりのサンプル数
    pub hop: usize,
    dev: candle_core::Device,
    dtype: candle_core::DType,
}

impl DacvaeEncoder {
    /// meta: export_dacvae_encoder.py が書く metadata
    pub fn new(vb: VarBuilder, meta: &std::collections::HashMap<String, String>) -> Result<Self> {
        let get = |k: &str| meta.get(k).ok_or_else(|| anyhow::anyhow!("metadata に {k} が無い"));
        let latent_dim: usize = get("latent_dim")?.parse()?;
        let out_dim: usize = get("enc_latent_dim")?.parse()?;
        let mut dim: usize = get("encoder_dim")?.parse()?;
        let rates: Vec<usize> = serde_json::from_str(get("encoder_rates")?)?;
        let sample_rate: u32 = get("sample_rate")?.parse()?;
        let m = vb.pp("block");
        let first = conv(1, dim, 7, 1, m.pp("0"))?;
        let mut blocks = Vec::new();
        for (i, &s) in rates.iter().enumerate() {
            dim *= 2;
            blocks.push(EncoderBlock::new(dim, s, m.pp((i + 1).to_string()))?);
        }
        let n = rates.len();
        Ok(Self {
            first,
            blocks,
            last_snake: Snake::new(dim, m.pp((n + 1).to_string()))?,
            last_conv: conv(dim, out_dim, 3, 1, m.pp((n + 2).to_string()))?,
            // 平均と広がりの 2 つ分を出す
            in_proj: Pointwise::new(out_dim, 2 * latent_dim, vb.pp("in_proj"))?,
            latent_dim,
            sample_rate,
            hop: rates.iter().product(),
            dev: vb.device().clone(),
            dtype: vb.dtype(),
        })
    }

    /// samples（モノラル・sample_rate）→ 潜在 (1, T, D)。乱数は使わず平均を返す（koewa-suite の deterministic_encode）
    pub fn encode(&self, samples: &[f32]) -> Result<Tensor> {
        anyhow::ensure!(samples.len() >= self.hop, "参照音声が短すぎる（{} サンプル以上）", self.hop);
        let padded = reflect_pad_right(samples, self.hop);
        let len = padded.len();
        let x = Tensor::from_vec(padded, (1, 1, len), &self.dev)?.to_dtype(self.dtype)?;
        let mut x = self.first.forward(&x)?;
        for b in &self.blocks {
            x = b.forward(&x)?;
        }
        let z = self.last_conv.forward(&self.last_snake.forward(&x)?)?;
        let mean = self.in_proj.forward(&z)?.narrow(1, 0, self.latent_dim)?;
        Ok(mean.transpose(1, 2)?.contiguous()?)
    }
}

pub struct DacvaeDecoder {
    out_proj: Pointwise,
    first: Conv1d,
    blocks: Vec<DecoderBlock>,
    wm_snake: Snake,
    wm_conv: Conv1d,
    pub sample_rate: u32,
    /// 潜在1フレームあたりのサンプル数
    pub hop: usize,
    /// 重みの精度。koewa-suite の既定は fp32（codec_precision）。
    pub dtype: candle_core::DType,
}

impl DacvaeDecoder {
    /// meta: export_dacvae_decoder.py が書く metadata
    pub fn new(vb: VarBuilder, meta: &std::collections::HashMap<String, String>) -> Result<Self> {
        let get = |k: &str| meta.get(k).ok_or_else(|| anyhow::anyhow!("metadata に {k} が無い"));
        let latent_dim: usize = get("latent_dim")?.parse()?;
        let enc_dim: usize = get("enc_latent_dim")?.parse()?;
        let dec_dim: usize = get("decoder_dim")?.parse()?;
        let rates: Vec<usize> = serde_json::from_str(get("decoder_rates")?)?;
        let sample_rate: u32 = get("sample_rate")?.parse()?;
        let m = vb.pp("model");
        let mut blocks = Vec::new();
        for (i, &s) in rates.iter().enumerate() {
            blocks.push(DecoderBlock::new(dec_dim >> i, dec_dim >> (i + 1), s, m.pp((i + 1).to_string()))?);
        }
        let last = dec_dim >> rates.len();
        Ok(Self {
            out_proj: Pointwise::new(latent_dim, enc_dim, vb.pp("out_proj"))?,
            first: conv(enc_dim, dec_dim, 7, 1, m.pp("0"))?,
            blocks,
            wm_snake: Snake::new(last, vb.pp("wm_pre.0"))?,
            wm_conv: conv(last, 1, 7, 1, vb.pp("wm_pre.1"))?,
            sample_rate,
            hop: rates.iter().product(),
            dtype: vb.dtype(),
        })
    }

    /// latent: (B, T, D) → 波形 (B, 1, T*hop)
    pub fn decode(&self, latent: &Tensor) -> Result<Tensor> {
        let z = latent.to_dtype(self.dtype)?.transpose(1, 2)?.contiguous()?;
        let mut x = self.first.forward(&self.out_proj.forward(&z)?)?;
        for b in &self.blocks {
            x = b.forward(&x)?;
        }
        Ok(self.wm_conv.forward(&self.wm_snake.forward(&x)?)?.tanh()?.to_dtype(candle_core::DType::F32)?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::{DType, Device};
    use std::collections::HashMap;

    /// PyTorch の定義どおりの転置畳み込み: out[o] += x[i] * w[k]（o = i*s - p + k）
    #[allow(clippy::needless_range_loop)]
    fn naive_convtr(x: &Tensor, w: &Tensor, b: &Tensor, stride: usize, padding: usize, output_padding: usize) -> Result<Tensor> {
        let (bs, cin, l) = x.dims3()?;
        let (_, cout, k) = w.dims3()?;
        let lo = (l - 1) * stride + k - 2 * padding + output_padding;
        let (xv, wv, bv) = (x.to_vec3::<f32>()?, w.to_vec3::<f32>()?, b.to_vec1::<f32>()?);
        let mut out = vec![0f32; bs * cout * lo];
        for bi in 0..bs {
            for co in 0..cout {
                let row = &mut out[(bi * cout + co) * lo..(bi * cout + co + 1) * lo];
                row.fill(bv[co]);
                for ci in 0..cin {
                    for i in 0..l {
                        for kk in 0..k {
                            let o = (i * stride + kk) as isize - padding as isize;
                            if (0..lo as isize).contains(&o) {
                                row[o as usize] += xv[bi][ci][i] * wv[ci][co][kk];
                            }
                        }
                    }
                }
            }
        }
        Ok(Tensor::from_vec(out, (bs, cout, lo), x.device())?)
    }

    #[test]
    fn reflect_pad_matches_pytorch() {
        // torch.nn.functional.pad([1,2,3,4,5], (0, 3), "reflect") = [1,2,3,4,5,4,3,2]
        assert_eq!(reflect_pad_right(&[1.0, 2.0, 3.0, 4.0, 5.0], 8), [1.0, 2.0, 3.0, 4.0, 5.0, 4.0, 3.0, 2.0]);
        assert_eq!(reflect_pad_right(&[1.0, 2.0], 2), [1.0, 2.0]);
    }

    /// padding 0 で計算して切り落とした結果が、定義どおりの転置畳み込みと一致する（バッチ 2 も）
    #[test]
    fn convtr_matches_definition() -> Result<()> {
        let dev = Device::Cpu;
        for stride in [2usize, 3, 8, 10, 12] {
            let (cin, cout, k) = (5, 4, 2 * stride);
            let w = Tensor::randn(0f32, 1.0, (cin, cout, k), &dev)?;
            let b = Tensor::randn(0f32, 1.0, cout, &dev)?;
            let ts = HashMap::from([("weight".to_string(), w.clone()), ("bias".to_string(), b.clone())]);
            let ours = ConvTr::new(cin, cout, stride, VarBuilder::from_tensors(ts, DType::F32, &dev))?;
            let x = Tensor::randn(0f32, 1.0, (2, cin, 7), &dev)?;
            let got = ours.forward(&x)?;
            let want = naive_convtr(&x, &w, &b, stride, stride.div_ceil(2), stride % 2)?;
            assert_eq!(got.dims(), want.dims(), "stride {stride}");
            let diff = (got - want)?.abs()?.max_all()?.to_scalar::<f32>()?;
            assert!(diff < 1e-4, "stride {stride}: diff {diff}");
        }
        Ok(())
    }

    /// 1回にまとめた Snake が、演算を組み合わせた版と一致する（CUDA があればそちらでも）
    #[test]
    fn fused_snake_matches_ops() -> Result<()> {
        let mut devs = vec![Device::Cpu];
        if let Ok(d) = Device::new_cuda(0) {
            devs.push(d);
        }
        for dev in devs {
            let alpha = (Tensor::rand(0.05f32, 3.0, (1, 6, 1), &dev))?;
            let snake = Snake::new(6, VarBuilder::from_tensors(HashMap::from([("alpha".to_string(), alpha)]), DType::F32, &dev))?;
            let x = Tensor::randn(0f32, 2.0, (2, 6, 1000), &dev)?;
            let diff = (snake.forward(&x)? - snake.forward_ops(&x)?)?.abs()?.max_all()?.to_scalar::<f32>()?;
            assert!(diff < 1e-5, "{dev:?}: diff {diff}");
        }
        Ok(())
    }

    /// CUDA の f32 の経路（幅 2 の畳み込み＋並べ替え、バイアスと残差をまとめる）が、今までの経路と一致する。
    /// CUDA が無ければ何もしない。cuDNN は f32 の畳み込みを TF32 で計算しうるので、差は 1e-2 まで許す。
    #[test]
    fn cuda_paths_match() -> Result<()> {
        let Ok(dev) = Device::new_cuda(0) else { return Ok(()) };
        for stride in [2usize, 3, 8, 10, 12] {
            let (cin, cout) = (24, 16);
            let w = Tensor::randn(0f32, 0.1, (cin, cout, 2 * stride), &dev)?;
            let b = Tensor::randn(0f32, 0.1, cout, &dev)?;
            let ts = HashMap::from([("weight".to_string(), w), ("bias".to_string(), b)]);
            let tr = ConvTr::new(cin, cout, stride, VarBuilder::from_tensors(ts, DType::F32, &dev))?;
            let x = Tensor::randn(0f32, 1.0, (2, cin, 37), &dev)?;
            let got = tr.forward_poly(&x)?;
            let want = Tensor::cat(&[tr.forward_one(&x.narrow(0, 0, 1)?)?, tr.forward_one(&x.narrow(0, 1, 1)?)?], 0)?;
            assert_eq!(got.dims(), want.dims(), "stride {stride}");
            let diff = (got - want)?.abs()?.max_all()?.to_scalar::<f32>()?;
            assert!(diff < 1e-2, "convtr stride {stride}: diff {diff}");
        }
        let c = 20;
        let w = Tensor::randn(0f32, 0.2, (c, c, 1), &dev)?;
        let b = Tensor::randn(0f32, 0.2, c, &dev)?;
        let ts = HashMap::from([("weight".to_string(), w), ("bias".to_string(), b)]);
        let pw = Pointwise::new(c, c, VarBuilder::from_tensors(ts, DType::F32, &dev))?;
        let x = Tensor::randn(0f32, 1.0, (2, c, 300), &dev)?;
        let r = Tensor::randn(0f32, 1.0, (2, c, 300), &dev)?;
        let diff = (pw.forward_residual(&x, &r)? - (pw.forward(&x)? + &r)?)?.abs()?.max_all()?.to_scalar::<f32>()?;
        assert!(diff < 1e-5, "bias-residual: diff {diff}");
        Ok(())
    }
}
