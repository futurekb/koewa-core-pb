//! 発話の長さ（潜在のフレーム数）の予測。
//! 元: koewa-suite/irodori_tts/model.py の DurationPredictor（architecture = token_sum_adarn_zero_no_aux）と DurationSwiGLUBlock。
//! トークンごとにフレーム数を予測して足し合わせる。話者ベクトル（speaker_state の先頭）で各ブロックを AdaRN-Zero で変調する。
//! この構成では aux_features（build_duration_features）は形を確かめるだけで使われないので、持たない。

use super::model::{RmsNorm, SwiGlu};
use anyhow::{Result, bail};
use candle_core::{D, DType, Tensor};
use candle_nn::{Linear, Module, VarBuilder, linear};

/// 対応している構成（config_json の duration_architecture）
pub const SUPPORTED_ARCHITECTURE: &str = "token_sum_adarn_zero_no_aux";

/// x + tanh(gate) * SwiGLU(RMSNorm(x) * (1 + scale) + shift)。shift/scale/gate は話者ベクトルから作る。
struct DurationBlock {
    norm: RmsNorm,
    mlp: SwiGlu,
    modulation: Linear,
}

impl DurationBlock {
    fn new(dim: usize, cond_dim: usize, eps: f64, vb: VarBuilder) -> Result<Self> {
        Ok(Self {
            norm: RmsNorm::new(&[dim], eps, vb.pp("norm"))?,
            mlp: SwiGlu::new(dim, dim, vb.pp("mlp"))?,
            modulation: linear(cond_dim, dim * 3, vb.pp("modulation"))?,
        })
    }

    /// x: (B, S, H)、cond: (B, Ds)
    fn forward(&self, x: &Tensor, cond: &Tensor) -> Result<Tensor> {
        let h = self.norm.forward(x)?;
        let m = self.modulation.forward(&candle_nn::ops::silu(cond)?)?.unsqueeze(1)?;
        let c = m.chunk(3, D::Minus1)?;
        let (shift, scale, gate) = (&c[0], &c[1], &c[2]);
        let h = h.broadcast_mul(&(scale + 1.0)?)?.broadcast_add(shift)?;
        Ok((x + gate.tanh()?.broadcast_mul(&self.mlp.forward(&h)?)?)?)
    }
}

pub struct DurationPredictor {
    token_input_proj: Linear,
    blocks: Vec<DurationBlock>,
    token_out_norm: RmsNorm,
    token_out_proj: Linear,
    /// 話者が無いときの話者ベクトル (Ds)
    null_speaker: Tensor,
}

impl DurationPredictor {
    /// vb: checkpoint の `duration_predictor`
    pub fn new(text_dim: usize, speaker_dim: usize, hidden: usize, layers: usize, eps: f64, vb: VarBuilder) -> Result<Self> {
        let blocks = (0..layers)
            .map(|i| DurationBlock::new(hidden, speaker_dim, eps, vb.pp(format!("token_blocks.{i}"))))
            .collect::<Result<_>>()?;
        Ok(Self {
            token_input_proj: linear(text_dim, hidden, vb.pp("token_input_proj"))?,
            blocks,
            token_out_norm: RmsNorm::new(&[hidden], eps, vb.pp("token_out_norm"))?,
            token_out_proj: linear(hidden, 1, vb.pp("token_out_proj"))?,
            null_speaker: vb.get(speaker_dim, "null_speaker")?,
        })
    }

    /// log(1 + 予測フレーム数の合計)。text_state: (B, S, Dt)、text_mask: (B, S) の u8、
    /// speaker_state: (B, N, Ds)（先頭のトークンを話者ベクトルに使う）か、話者なしなら None。戻り値は (B,) の f32。
    ///
    /// 元の `_safe_attention_mask`（全部 0 の行を救う）は、先頭に必ず BOS がある合成の入力では何もしないので省いた。
    pub fn predict_log_frames(&self, text_state: &Tensor, text_mask: &Tensor, speaker_state: Option<&Tensor>) -> Result<Tensor> {
        let (b, _, _) = text_state.dims3()?;
        let dt = text_state.dtype();
        let speaker_vec = match speaker_state {
            Some(s) => {
                if s.dim(0)? != b {
                    bail!("duration: speaker_state のバッチ {} は text_state の {b} と違う", s.dim(0)?);
                }
                s.narrow(1, 0, 1)?.squeeze(1)?.to_dtype(dt)?
            }
            None => self.null_speaker.to_dtype(dt)?.unsqueeze(0)?.repeat((b, 1))?,
        };
        let mut h = self.token_input_proj.forward(text_state)?;
        for blk in &self.blocks {
            h = blk.forward(&h, &speaker_vec)?;
        }
        let logits = self.token_out_proj.forward(&self.token_out_norm.forward(&h)?)?.squeeze(D::Minus1)?;
        let frames = softplus(&logits.to_dtype(DType::F32)?)?;
        let total = (frames * text_mask.to_dtype(DType::F32)?)?.sum(1)?;
        // log1p(max(total, 0))
        Ok((total.relu()? + 1.0)?.log()?)
    }
}

/// softplus(x) = log(1 + exp(x)) を、大きな x でもあふれない形 max(x, 0) + log(1 + exp(-|x|)) で計算する
fn softplus(x: &Tensor) -> Result<Tensor> {
    Ok((x.relu()? + ((x.abs()?.neg()?.exp()? + 1.0)?.log()?))?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::Device;

    #[test]
    fn softplus_matches_definition() -> Result<()> {
        let xs = [-30.0f32, -2.0, 0.0, 1.5, 40.0];
        let got = softplus(&Tensor::new(&xs, &Device::Cpu)?)?.to_vec1::<f32>()?;
        for (x, g) in xs.iter().zip(got) {
            let want = if *x > 20.0 { *x } else { (1.0 + x.exp()).ln() };
            assert!((g - want).abs() < 1e-5, "softplus({x}) = {g}, want {want}");
        }
        Ok(())
    }
}
