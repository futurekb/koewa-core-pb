//! Whisper に渡す対数メルスペクトログラム（faster-whisper の FeatureExtractor と同じ計算）。
//! - 波形の後ろに 1 ホップ（160 サンプル）の無音を足し、両端を折り返して埋めてから、400 点の Hann 窓・160 ずつの STFT をとる。
//! - パワーにメルのフィルタ（Slaney 型・面積で正規化）を掛け、log10 → 最大値の 8 下で切る → (x + 4) / 4。
//! - 最後のフレームは使わない（torch.stft の慣習）。
//!
//! 1 回にモデルへ渡すのは 3000 フレーム（30 秒）。足りない分は 0 で埋める（faster-whisper の pad_or_trim と同じで、無音の値ではない）。

use anyhow::{Result, bail};
use realfft::{RealFftPlanner, RealToComplex};
use std::sync::Arc;

pub const SAMPLE_RATE: u32 = 16_000;
pub const N_FFT: usize = 400;
pub const HOP: usize = 160;
/// 1 回にモデルへ渡すフレーム数（30 秒）
pub const N_FRAMES: usize = 3000;
/// 周波数の点の数（N_FFT / 2 + 1）
const N_FREQS: usize = N_FFT / 2 + 1;
/// faster-whisper が波形の後ろに足す無音（FeatureExtractor.__call__ の padding）
const TAIL_PAD: usize = HOP;
/// log10 の前の下限
const POWER_FLOOR: f32 = 1e-10;
/// 最大値からこれだけ下で切る（log10 の単位）
const DYNAMIC_RANGE: f32 = 8.0;

/// 計算した対数メル。data は (n_mels, frames) の行優先
#[derive(Debug, Clone)]
pub struct LogMel {
    pub n_mels: usize,
    pub frames: usize,
    pub data: Vec<f32>,
}

impl LogMel {
    /// 中身として扱うフレーム数（faster-whisper の content_frames。最後の 1 フレームは数えない）
    pub fn content_frames(&self) -> usize {
        self.frames.saturating_sub(1)
    }

    /// seek から len フレームを取り出し、N_FRAMES まで 0 で埋めた (n_mels, N_FRAMES)
    pub fn window(&self, seek: usize, len: usize) -> Vec<f32> {
        let len = len.min(N_FRAMES).min(self.frames.saturating_sub(seek));
        let mut out = vec![0f32; self.n_mels * N_FRAMES];
        for m in 0..self.n_mels {
            let src = &self.data[m * self.frames + seek..m * self.frames + seek + len];
            out[m * N_FRAMES..m * N_FRAMES + len].copy_from_slice(src);
        }
        out
    }
}

pub struct MelExtractor {
    n_mels: usize,
    /// (n_mels, N_FREQS) の行優先
    filters: Vec<f32>,
    /// フィルタごとの 0 でない範囲（掛け算を減らす）
    ranges: Vec<(usize, usize)>,
    window: Vec<f32>,
    fft: Arc<dyn RealToComplex<f32>>,
}

impl MelExtractor {
    pub fn new(n_mels: usize) -> Self {
        let filters = mel_filters(SAMPLE_RATE as f64, N_FFT, n_mels);
        let ranges = (0..n_mels)
            .map(|m| {
                let row = &filters[m * N_FREQS..(m + 1) * N_FREQS];
                let lo = row.iter().position(|&w| w != 0.0).unwrap_or(0);
                let hi = row.iter().rposition(|&w| w != 0.0).map_or(0, |i| i + 1);
                (lo, hi.max(lo))
            })
            .collect();
        // 周期的な Hann 窓（np.hanning(N_FFT + 1)[:-1]）
        let window =
            (0..N_FFT).map(|i| (0.5 - 0.5 * (2.0 * std::f64::consts::PI * i as f64 / N_FFT as f64).cos()) as f32).collect();
        let fft = RealFftPlanner::<f32>::new().plan_fft_forward(N_FFT);
        Self { n_mels, filters, ranges, window, fft }
    }

    pub fn n_mels(&self) -> usize {
        self.n_mels
    }

    pub fn filters(&self) -> &[f32] {
        &self.filters
    }

    /// samples（16 kHz・モノラル）の対数メル。フレーム数は (len + 160) / 160
    pub fn compute(&self, samples: &[f32]) -> Result<LogMel> {
        let mut x = Vec::with_capacity(samples.len() + TAIL_PAD + N_FFT);
        x.extend_from_slice(samples);
        x.resize(samples.len() + TAIL_PAD, 0.0);
        let half = N_FFT / 2;
        if x.len() <= half {
            bail!("音声が短すぎる（{} サンプル。{} より多く要る）", samples.len(), half - TAIL_PAD);
        }
        // 両端を折り返して埋める（np.pad の reflect: 端の値は繰り返さない）
        let mut padded = Vec::with_capacity(x.len() + N_FFT);
        padded.extend((1..=half).rev().map(|i| x[i]));
        padded.extend_from_slice(&x);
        let n = x.len();
        padded.extend((0..half).map(|i| x[n - 2 - i]));
        // torch.stft の最後のフレームを除いた数
        let frames = (padded.len() - N_FFT) / HOP;

        let mut data = vec![0f32; self.n_mels * frames];
        let mut input = self.fft.make_input_vec();
        let mut spec = self.fft.make_output_vec();
        let mut power = vec![0f32; N_FREQS];
        for f in 0..frames {
            let frame = &padded[f * HOP..f * HOP + N_FFT];
            for ((d, &s), &w) in input.iter_mut().zip(frame).zip(&self.window) {
                *d = s * w;
            }
            self.fft.process(&mut input, &mut spec).map_err(|e| anyhow::anyhow!("FFT: {e}"))?;
            for (p, c) in power.iter_mut().zip(&spec) {
                *p = c.re * c.re + c.im * c.im;
            }
            for (m, &(lo, hi)) in self.ranges.iter().enumerate() {
                let w = &self.filters[m * N_FREQS + lo..m * N_FREQS + hi];
                let s: f32 = w.iter().zip(&power[lo..hi]).map(|(a, b)| a * b).sum();
                data[m * frames + f] = s.max(POWER_FLOOR).log10();
            }
        }
        let max = data.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let floor = max - DYNAMIC_RANGE;
        data.iter_mut().for_each(|v| *v = (v.max(floor) + 4.0) / 4.0);
        Ok(LogMel { n_mels: self.n_mels, frames, data })
    }
}

/// メルのフィルタ (n_mels, n_fft/2+1)。faster-whisper の FeatureExtractor.get_mel_filters と同じ
/// （librosa の Slaney 型: 1 kHz までは線形、そこから対数。三角形の面積で正規化）。
fn mel_filters(sr: f64, n_fft: usize, n_mels: usize) -> Vec<f32> {
    const MAX_MEL: f64 = 45.245640471924965; // 8000 Hz
    const F_SP: f64 = 200.0 / 3.0;
    const MIN_LOG_HZ: f64 = 1000.0;
    let min_log_mel = MIN_LOG_HZ / F_SP;
    let logstep = 6.4f64.ln() / 27.0;
    let n_freqs = n_fft / 2 + 1;
    let fftfreqs: Vec<f64> = (0..n_freqs).map(|i| i as f64 * sr / n_fft as f64).collect();
    let freqs: Vec<f64> = (0..n_mels + 2)
        .map(|i| {
            let mel = MAX_MEL * i as f64 / (n_mels + 1) as f64;
            if mel >= min_log_mel { MIN_LOG_HZ * (logstep * (mel - min_log_mel)).exp() } else { F_SP * mel }
        })
        .collect();
    let mut out = vec![0f32; n_mels * n_freqs];
    for m in 0..n_mels {
        let (f0, f1, f2) = (freqs[m], freqs[m + 1], freqs[m + 2]);
        let enorm = 2.0 / (f2 - f0);
        for (k, &f) in fftfreqs.iter().enumerate() {
            let lower = (f - f0) / (f1 - f0);
            let upper = (f2 - f) / (f2 - f1);
            out[m * n_freqs + k] = (lower.min(upper).max(0.0) * enorm) as f32;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frame_count_matches_faster_whisper() -> Result<()> {
        let ex = MelExtractor::new(128);
        // faster-whisper: 94720 サンプル → 593 フレーム
        for (n, want) in [(94_720usize, 593usize), (16_000, 101), (16_159, 101), (16_160, 102)] {
            let mel = ex.compute(&vec![0.01; n])?;
            assert_eq!(mel.frames, want, "{n}");
            assert_eq!(mel.data.len(), 128 * want);
        }
        Ok(())
    }

    #[test]
    fn filters_have_unit_area_shape() {
        let f = mel_filters(16_000.0, N_FFT, 128);
        // どのフィルタにも 0 でない係数がある（低い方は 1 点だけのこともある）
        for m in 0..128 {
            assert!(f[m * N_FREQS..(m + 1) * N_FREQS].iter().any(|&w| w > 0.0), "filter {m}");
        }
        // faster-whisper の filters[0][1]（Python で計算した値）
        assert!((f[1] - 0.012_373_987).abs() < 1e-8, "{}", f[1]);
    }

    #[test]
    fn window_pads_with_zero() -> Result<()> {
        let mel = MelExtractor::new(128).compute(&vec![0.1; 16_000])?;
        let w = mel.window(0, mel.content_frames());
        assert_eq!(w.len(), 128 * N_FRAMES);
        assert_eq!(w[mel.content_frames()], 0.0);
        assert_eq!(w[0], mel.data[0]);
        Ok(())
    }
}
