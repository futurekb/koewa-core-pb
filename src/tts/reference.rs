//! 参照音声の前処理（koewa-suite の irodori_tts/codec.py の encode_waveform と同じ順）:
//! 長さを切り詰める → 48kHz へ（torchaudio の既定の sinc 補間）→ 音量を -16 LUFS に（audiotools の ITU-R BS.1770）
//! → 振幅が 1 を超えないように。
//!
//! librosa や rubato ではなく torchaudio の式を移しているのは、潜在を PyTorch 版と一致させるため。

use anyhow::{Result, ensure};
use std::f64::consts::PI;

/// 参照に使う長さの上限（秒。koewa-suite の既定）
pub const MAX_REF_SECONDS: f64 = 30.0;
/// そろえる音量（LUFS）
const TARGET_LUFS: f64 = -16.0;
/// 測れる音量の下限（audiotools の MIN_LOUDNESS）
const MIN_LUFS: f64 = -70.0;
/// ゲートのかたまりの長さ（秒）と、ずらす幅（かたまりに対する割合）
const BLOCK_SEC: f64 = 0.4;
const BLOCK_STEP: f64 = 0.25;
/// 音量を測るのに要る長さ（秒。短ければ 0 で埋めて測る）
const MIN_MEASURE_SEC: f64 = 0.5;
/// sinc 補間の零交差の数と、切り捨てる帯域（torchaudio の既定）
const LOWPASS_WIDTH: f64 = 6.0;
const ROLLOFF: f64 = 0.99;
/// 受け付けるサンプルレートの範囲と、約分した比の上限（半端なレートは係数の表が数 GB になる）
const RATE_RANGE: std::ops::RangeInclusive<u32> = 8_000..=192_000;
const MAX_RATIO_TERM: usize = 1_000;

fn gcd(a: usize, b: usize) -> usize {
    if b == 0 { a } else { gcd(b, a % b) }
}

/// torchaudio.functional.resample（sinc_interp_hann）と同じ変換
pub fn resample_sinc(samples: &[f32], from: u32, to: u32) -> Vec<f32> {
    if from == to || samples.is_empty() {
        return samples.to_vec();
    }
    let g = gcd(from as usize, to as usize);
    let (orig, new) = (from as usize / g, to as usize / g);
    let base = orig.min(new) as f64 * ROLLOFF;
    let width = (LOWPASS_WIDTH * orig as f64 / base).ceil() as usize;
    // 出力の位相ごとの係数（長さ 2*width + orig）
    let kernels: Vec<Vec<f32>> = (0..new)
        .map(|phase| {
            (0..2 * width + orig)
                .map(|i| {
                    let idx = (i as f64 - width as f64) / orig as f64;
                    let t = ((-(phase as f64) / new as f64 + idx) * base).clamp(-LOWPASS_WIDTH, LOWPASS_WIDTH);
                    let window = (t * PI / LOWPASS_WIDTH / 2.0).cos().powi(2);
                    let t = t * PI;
                    let sinc = if t == 0.0 { 1.0 } else { t.sin() / t };
                    (sinc * window * (base / orig as f64)) as f32
                })
                .collect()
        })
        .collect();
    let target = (new * samples.len()).div_ceil(orig);
    let at = |i: isize| if i < 0 { 0.0 } else { samples.get(i as usize).copied().unwrap_or(0.0) };
    (0..target)
        .map(|j| {
            let (frame, phase) = (j / new, j % new);
            let start = (frame * orig) as isize - width as isize;
            kernels[phase].iter().enumerate().map(|(k, w)| w * at(start + k as isize)).sum()
        })
        .collect()
}

/// 2 次の IIR フィルタ（係数は a0 で割る前）
fn biquad(x: &[f64], b: [f64; 3], a: [f64; 3]) -> Vec<f64> {
    let (mut x1, mut x2, mut y1, mut y2) = (0.0, 0.0, 0.0, 0.0);
    x.iter()
        .map(|&x0| {
            let y0 = (b[0] * x0 + b[1] * x1 + b[2] * x2 - a[1] * y1 - a[2] * y2) / a[0];
            (x2, x1, y2, y1) = (x1, x0, y1, y0);
            y0
        })
        .collect()
}

/// K 特性の重み付け（pyloudnorm の high shelf 4 dB・1500 Hz と high pass 38 Hz）
fn k_weighting(x: &[f64], rate: f64) -> Vec<f64> {
    let shelf = {
        let a_gain = 10f64.powf(4.0 / 40.0);
        let w0 = 2.0 * PI * 1500.0 / rate;
        let alpha = w0.sin() / (2.0 * std::f64::consts::FRAC_1_SQRT_2);
        let (c, s) = (w0.cos(), 2.0 * a_gain.sqrt() * alpha);
        let b = [
            a_gain * ((a_gain + 1.0) + (a_gain - 1.0) * c + s),
            -2.0 * a_gain * ((a_gain - 1.0) + (a_gain + 1.0) * c),
            a_gain * ((a_gain + 1.0) + (a_gain - 1.0) * c - s),
        ];
        let a = [(a_gain + 1.0) - (a_gain - 1.0) * c + s, 2.0 * ((a_gain - 1.0) - (a_gain + 1.0) * c), (a_gain + 1.0) - (a_gain - 1.0) * c - s];
        biquad(x, b, a)
    };
    let w0 = 2.0 * PI * 38.0 / rate;
    let alpha = w0.sin() / (2.0 * 0.5);
    let c = w0.cos();
    biquad(&shelf, [(1.0 + c) / 2.0, -(1.0 + c), (1.0 + c) / 2.0], [1.0 + alpha, -2.0 * c, 1.0 - alpha])
}

/// モノラルの音量（LUFS）
pub fn loudness(samples: &[f32], rate: u32) -> f64 {
    let rate_f = rate as f64;
    let mut x: Vec<f64> = samples.iter().map(|&v| v as f64).collect();
    let min_len = (MIN_MEASURE_SEC * rate_f) as usize;
    if x.len() < min_len {
        x.resize(min_len, 0.0);
    }
    let y = k_weighting(&x, rate_f);
    let block = (BLOCK_SEC * rate_f) as usize;
    let step = (BLOCK_SEC * rate_f * BLOCK_STEP) as usize;
    // julius の unfold と同じく、末尾は 0 で埋めて全部のサンプルを覆う
    let frames = (y.len().max(block) - block).div_ceil(step) + 1;
    let z: Vec<f64> = (0..frames)
        .map(|i| y.iter().skip(i * step).take(block).map(|v| v * v).sum::<f64>() / (BLOCK_SEC * rate_f))
        .collect();
    let lufs = |z: f64| -0.691 + 10.0 * z.log10();
    let mean = |keep: &dyn Fn(f64) -> bool| {
        let kept: Vec<f64> = z.iter().copied().filter(|&v| keep(lufs(v))).collect();
        if kept.is_empty() { 0.0 } else { kept.iter().sum::<f64>() / kept.len() as f64 }
    };
    let relative = lufs(mean(&|l| l > MIN_LUFS)) - 10.0;
    lufs(mean(&|l| l > MIN_LUFS && l > relative)).max(MIN_LUFS)
}

/// 音量を TARGET_LUFS にそろえ、振幅が 1 を超えたら下げる
pub fn normalize(samples: &mut [f32], rate: u32) {
    let gain = ((TARGET_LUFS - loudness(samples, rate)) * std::f64::consts::LN_10 / 20.0).exp() as f32;
    samples.iter_mut().for_each(|v| *v *= gain);
    let peak = samples.iter().fold(0f32, |m, v| m.max(v.abs()));
    if peak > 1.0 {
        samples.iter_mut().for_each(|v| *v /= peak);
    }
}

/// 参照音声（モノラル）を、エンコーダに渡す形にする。扱えないレートと無音はエラー
pub fn prepare(samples: &[f32], rate: u32, target_rate: u32) -> Result<Vec<f32>> {
    ensure!(RATE_RANGE.contains(&rate), "参照音声のサンプルレート {rate} Hz は扱えない");
    let g = gcd(rate as usize, target_rate as usize);
    ensure!((rate as usize / g).max(target_rate as usize / g) <= MAX_RATIO_TERM, "参照音声のサンプルレート {rate} Hz は扱えない（44100・48000 などに変える）");
    let max = ((MAX_REF_SECONDS * rate as f64) as usize).max(1);
    let mut out = resample_sinc(&samples[..samples.len().min(max)], rate, target_rate);
    // 無音をそのまま音量そろえすると約 500 倍の雑音が声になる
    ensure!(loudness(&out, target_rate) > MIN_LUFS, "参照音声が無音（録音できているか確かめる）");
    normalize(&mut out, target_rate);
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sine(freq: f64, rate: u32, sec: f64, amp: f64) -> Vec<f32> {
        (0..(rate as f64 * sec) as usize).map(|i| (amp * (2.0 * PI * freq * i as f64 / rate as f64).sin()) as f32).collect()
    }

    #[test]
    fn resample_keeps_a_tone() {
        let out = resample_sinc(&sine(440.0, 24_000, 0.5, 0.5), 24_000, 48_000);
        assert_eq!(out.len(), 24_000);
        let want = sine(440.0, 48_000, 0.5, 0.5);
        let worst = out.iter().zip(&want).skip(100).take(23_800).fold(0f32, |m, (a, b)| m.max((a - b).abs()));
        assert!(worst < 0.01, "worst {worst}");
    }

    #[test]
    fn loudness_of_a_full_scale_tone() {
        // BS.1770: 0 dBFS の 997 Hz の正弦波（モノラル）は -3.01 LKFS
        let l = loudness(&sine(997.0, 48_000, 2.0, 1.0), 48_000);
        assert!((l + 3.01).abs() < 0.05, "{l}");
    }

    #[test]
    fn prepare_rejects_odd_rates_and_silence() {
        let tone = sine(440.0, 48_000, 1.0, 0.1);
        assert!(prepare(&tone, 48_000, 48_000).is_ok());
        assert!(prepare(&tone, 0, 48_000).is_err() && prepare(&tone, 44_101, 48_000).is_err());
        assert!(prepare(&vec![0.0; 48_000], 48_000, 48_000).is_err());
    }

    #[test]
    fn normalize_reaches_the_target_without_clipping() {
        let mut x = sine(997.0, 48_000, 2.0, 0.01);
        normalize(&mut x, 48_000);
        assert!((loudness(&x, 48_000) - TARGET_LUFS).abs() < 0.05);
        assert!(x.iter().all(|v| v.abs() <= 1.0));
    }
}
