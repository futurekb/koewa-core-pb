//! RF の Euler サンプラー（CFG は independent モード）。
//! 元: koewa-suite/irodori_tts/rf.py の sample_euler_rf_cfg。
//! koewa-suite で使っている経路だけを持つ（joint / alternating・WaveEx・caption・speaker contrast は無い）。

use anyhow::{Result, bail};
use candle_core::{DType, Tensor};

use super::model::{EncodedConditions, RfDit};

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum TSchedule {
    Linear,
    /// F5-TTS の Sway Sampling。負の係数でノイズ側（序盤）を細かく刻む。
    Sway(f64),
}

#[derive(Debug, Clone)]
pub struct SamplerConfig {
    pub num_steps: usize,
    pub schedule: TSchedule,
    pub cfg_scale_text: f64,
    pub cfg_scale_speaker: f64,
    /// t がこの範囲にあるステップだけ CFG を掛ける。
    pub cfg_min_t: f64,
    pub cfg_max_t: f64,
    pub truncation_factor: Option<f64>,
    /// Temporal score rescaling（k, sigma）。
    pub rescale: Option<(f64, f64)>,
}

impl Default for SamplerConfig {
    /// koewa-suite の既定（tts_config.py / voice_engine.py）と同じ値。
    fn default() -> Self {
        Self {
            num_steps: 8,
            schedule: TSchedule::Sway(-1.0),
            cfg_scale_text: 4.0,
            cfg_scale_speaker: 4.0,
            cfg_min_t: 0.5,
            cfg_max_t: 1.0,
            truncation_factor: None,
            rescale: None,
        }
    }
}

/// t の列（num_steps+1 個、厳密に減少）。
pub fn t_schedule(num_steps: usize, schedule: TSchedule) -> Result<Vec<f64>> {
    // PyTorch 版は float32 の linspace で作るので、同じ丸めにそろえる。
    let init_scale = 0.999f32;
    let ts: Vec<f64> = (0..=num_steps)
        .map(|i| {
            let mut u = if num_steps == 0 { 0.0 } else { i as f32 / num_steps as f32 };
            if let TSchedule::Sway(c) = schedule {
                let c = c as f32;
                u = (u + c * ((0.5 * std::f32::consts::PI * u).cos() + u - 1.0)).clamp(0.0, 1.0);
            }
            ((1.0 - u) * init_scale) as f64
        })
        .collect();
    if ts.windows(2).any(|w| w[0] <= w[1]) {
        bail!("t のスケジュールが減少になっていない（num_steps か sway 係数を見直す）");
    }
    Ok(ts)
}

fn temporal_score_rescale(v: &Tensor, x_t: &Tensor, t: f64, k: f64, sigma: f64) -> Result<Tensor> {
    if t >= 1.0 {
        return Ok(v.clone());
    }
    let omt = 1.0 - t;
    let snr = omt * omt / (t * t);
    let s2 = sigma * sigma;
    let ratio = (snr * s2 + 1.0) / (snr * s2 / k + 1.0);
    Ok((((v * omt)? + x_t)? * ratio - x_t)?.affine(1.0 / omt, 0.0)?)
}

/// x_init: 初期ノイズ (B, S, patched_latent_dim)。呼び出し側で作る（シードの扱いを分けるため）。
/// 計算はモデルの精度で行う（t の丸めも含めて rf.py と同じ）。戻り値は f32。
pub fn sample_euler_rf_cfg(
    model: &RfDit,
    cond: &EncodedConditions,
    x_init: &Tensor,
    cfg: &SamplerConfig,
) -> Result<Tensor> {
    // PyTorch 版と同じく、ノイズもモデルの精度で持つ（bf16 なら bf16 で積分する）
    let dt = model.dtype;
    let dev = x_init.device();
    let b = x_init.dim(0)?;
    let x_init = x_init.to_dtype(dt)?;
    let mut x = match cfg.truncation_factor {
        Some(f) => (&x_init * f)?,
        None => x_init,
    };
    let ts = t_schedule(cfg.num_steps, cfg.schedule)?;

    // CFG の各枝: [cond, text なし, 話者なし] をバッチ方向に並べて1回で流す。
    let mut scales = Vec::new();
    let mut texts = vec![cond.text_state.clone()];
    let mut tmasks = vec![cond.text_mask.clone()];
    let mut spks = vec![cond.speaker_state.clone()];
    let mut smasks = vec![cond.speaker_mask.clone()];
    if cfg.cfg_scale_text > 0.0 {
        scales.push(cfg.cfg_scale_text);
        texts.push(cond.text_state.zeros_like()?);
        tmasks.push(cond.text_mask.zeros_like()?);
        spks.push(cond.speaker_state.clone());
        smasks.push(cond.speaker_mask.clone());
    }
    if cfg.cfg_scale_speaker > 0.0 {
        scales.push(cfg.cfg_scale_speaker);
        texts.push(cond.text_state.clone());
        tmasks.push(cond.text_mask.clone());
        spks.push(cond.speaker_state.zeros_like()?);
        smasks.push(cond.speaker_mask.zeros_like()?);
    }
    let mult = 1 + scales.len();
    let cfg_cond = EncodedConditions {
        text_state: Tensor::cat(&texts, 0)?,
        text_mask: Tensor::cat(&tmasks, 0)?,
        speaker_state: Tensor::cat(&spks, 0)?,
        speaker_mask: Tensor::cat(&smasks, 0)?,
    };
    let kv_cond = model.build_context_kv(cond)?;
    let kv_cfg = if mult > 1 { Some(model.build_context_kv(&cfg_cond)?) } else { None };

    for i in 0..cfg.num_steps {
        let (t, t_next) = (ts[i], ts[i + 1]);
        let use_cfg = mult > 1 && cfg.cfg_min_t <= t && t <= cfg.cfg_max_t;
        let mut v = if use_cfg {
            let xs = Tensor::cat(&vec![&x; mult], 0)?;
            let tt = Tensor::full(t as f32, (b * mult,), dev)?.to_dtype(dt)?;
            let out = model.forward(&xs, &tt, &cfg_cond, kv_cfg.as_deref().unwrap(), None, None)?;
            let chunks = out.chunk(mult, 0)?;
            let mut v = chunks[0].clone();
            for (s, c) in scales.iter().zip(&chunks[1..]) {
                v = (v + ((&chunks[0] - c)? * *s)?)?;
            }
            v
        } else {
            let tt = Tensor::full(t as f32, (b,), dev)?.to_dtype(dt)?;
            model.forward(&x, &tt, cond, &kv_cond, None, None)?
        };
        if let Some((k, sigma)) = cfg.rescale {
            v = temporal_score_rescale(&v, &x, t, k, sigma)?;
        }
        // PyTorch は float32 同士で引くので、刻み幅も f32 で丸める
        let dt_step = (t_next as f32 - t as f32) as f64;
        x = (x + (v * dt_step)?)?;
    }
    Ok(x.to_dtype(DType::F32)?)
}

/// 初期ノイズ（標準正規分布）。シードが同じなら同じ列になる。
/// PyTorch とは乱数列が違うので、同じシードでも koewa-suite と同じ音にはならない。
/// candle の CPU は set_seed できないので、自前の乱数（SplitMix64 + Box-Muller）で作る。
pub fn initial_noise(b: usize, s: usize, d: usize, seed: u64, dev: &candle_core::Device) -> Result<Tensor> {
    let n = b * s * d;
    let mut state = seed;
    let mut next = || {
        state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        ((z >> 11) as f64 + 0.5) / (1u64 << 53) as f64 // (0, 1)
    };
    let mut v = Vec::with_capacity(n + 1);
    while v.len() < n {
        let (u1, u2) = (next(), next());
        let r = (-2.0 * u1.ln()).sqrt();
        let a = 2.0 * std::f64::consts::PI * u2;
        v.push((r * a.cos()) as f32);
        v.push((r * a.sin()) as f32);
    }
    v.truncate(n);
    Ok(Tensor::from_vec(v, (b, s, d), dev)?.to_dtype(DType::F32)?)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sway_schedule_matches_pytorch() {
        // PyTorch 版（rf.py, num_steps=8, sway_coeff=-1）の値
        let want = [0.999, 0.9798046, 0.9229556, 0.8306381, 0.7063997, 0.5550146, 0.3823007, 0.1948952, 0.0];
        let got = t_schedule(8, TSchedule::Sway(-1.0)).unwrap();
        for (g, w) in got.iter().zip(want) {
            assert!((g - w).abs() < 1e-6, "{g} != {w}");
        }
    }

    #[test]
    fn initial_noise_is_seeded_standard_normal() {
        let dev = candle_core::Device::Cpu;
        let a = initial_noise(1, 100, 32, 7, &dev).unwrap();
        let b = initial_noise(1, 100, 32, 7, &dev).unwrap();
        assert_eq!(a.to_vec3::<f32>().unwrap(), b.to_vec3::<f32>().unwrap());
        let mean = a.mean_all().unwrap().to_scalar::<f32>().unwrap();
        let var = a.sqr().unwrap().mean_all().unwrap().to_scalar::<f32>().unwrap();
        assert!(mean.abs() < 0.05 && (var - 1.0).abs() < 0.1, "mean={mean} var={var}");
    }

    #[test]
    fn linear_schedule_is_decreasing() {
        let t = t_schedule(40, TSchedule::Linear).unwrap();
        assert_eq!(t.len(), 41);
        assert!((t[0] - 0.999).abs() < 1e-6 && t[40].abs() < 1e-9);
    }
}
