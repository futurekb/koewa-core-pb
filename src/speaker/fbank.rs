//! Kaldi 互換の対数メルフィルタバンク（WeSpeaker の入力。kaldi-native-fbank の既定と同じ）。
//! 16 kHz・25 ms 窓・10 ms ずらし・povey 窓・プリエンファシス 0.97・直流除去・512 点 FFT・80 本・20 Hz〜ナイキスト。
//! 端は切り捨てる（snip_edges）。ディザは無し。WeSpeaker に合わせて、標本は 16 bit の大きさ（×32768）で受け取る。

use std::sync::Arc;

use realfft::{RealFftPlanner, RealToComplex};

pub const SAMPLE_RATE: usize = 16_000;
pub const NUM_BINS: usize = 80;
const FRAME_LEN: usize = 400; // 25 ms
const FRAME_SHIFT: usize = 160; // 10 ms
const FFT_LEN: usize = 512;
const PREEMPH: f32 = 0.97;
const POVEY_POW: f64 = 0.85;
const LOW_HZ: f64 = 20.0;
/// 16 bit の大きさに戻す（WeSpeaker は kaldi に 16 bit の値を渡す）
pub const PCM_SCALE: f32 = 32768.0;

pub struct Fbank {
    window: Vec<f32>,
    /// ビンごとの (最初の FFT ビン, 重み)
    banks: Vec<(usize, Vec<f32>)>,
    fft: Arc<dyn RealToComplex<f32>>,
}

impl Default for Fbank {
    fn default() -> Self {
        Self::new()
    }
}

impl Fbank {
    pub fn new() -> Self {
        let window = (0..FRAME_LEN)
            .map(|i| {
                let a = 2.0 * std::f64::consts::PI * i as f64 / (FRAME_LEN - 1) as f64;
                (0.5 - 0.5 * a.cos()).powf(POVEY_POW) as f32
            })
            .collect();
        let fft = RealFftPlanner::<f32>::new().plan_fft_forward(FFT_LEN);
        Self { window, banks: mel_banks(), fft }
    }

    /// 16 kHz・-1〜1 の音から、(フレーム数, 80) を行ごとに並べて返す（平均は引かない）
    pub fn compute(&self, x: &[f32]) -> Vec<[f32; NUM_BINS]> {
        if x.len() < FRAME_LEN {
            return Vec::new();
        }
        let frames = 1 + (x.len() - FRAME_LEN) / FRAME_SHIFT;
        let mut buf = self.fft.make_input_vec();
        let mut spec = self.fft.make_output_vec();
        let mut power = vec![0f32; FFT_LEN / 2 + 1];
        let mut out = Vec::with_capacity(frames);
        for f in 0..frames {
            let frame = &x[f * FRAME_SHIFT..f * FRAME_SHIFT + FRAME_LEN];
            let mut w: Vec<f32> = frame.iter().map(|v| v * PCM_SCALE).collect();
            let mean = w.iter().sum::<f32>() / FRAME_LEN as f32;
            w.iter_mut().for_each(|v| *v -= mean);
            for i in (1..FRAME_LEN).rev() {
                w[i] -= PREEMPH * w[i - 1];
            }
            w[0] -= PREEMPH * w[0];
            buf.fill(0.0);
            for (i, (v, k)) in w.iter().zip(&self.window).enumerate() {
                buf[i] = v * k;
            }
            // 長さは planner が決めたものなので失敗しない
            self.fft.process(&mut buf, &mut spec).expect("fft length");
            for (p, c) in power.iter_mut().zip(&spec) {
                *p = c.re * c.re + c.im * c.im;
            }
            let mut row = [0f32; NUM_BINS];
            for (r, (start, weights)) in row.iter_mut().zip(&self.banks) {
                let e: f32 = weights.iter().zip(&power[*start..]).map(|(w, p)| w * p).sum();
                *r = e.max(f32::EPSILON).ln();
            }
            out.push(row);
        }
        out
    }
}

fn mel(hz: f64) -> f64 {
    1127.0 * (1.0 + hz / 700.0).ln()
}

/// kaldi の MelBanks と同じ三角フィルタ（FFT ビンはナイキストを除く 256 本）
fn mel_banks() -> Vec<(usize, Vec<f32>)> {
    let num_fft_bins = FFT_LEN / 2;
    let bin_hz = SAMPLE_RATE as f64 / FFT_LEN as f64;
    let (lo, hi) = (mel(LOW_HZ), mel(SAMPLE_RATE as f64 / 2.0));
    let delta = (hi - lo) / (NUM_BINS + 1) as f64;
    (0..NUM_BINS)
        .map(|b| {
            let left = lo + b as f64 * delta;
            let center = left + delta;
            let right = center + delta;
            let w: Vec<(usize, f32)> = (0..num_fft_bins)
                .filter_map(|i| {
                    let m = mel(bin_hz * i as f64);
                    if m <= left || m >= right {
                        return None;
                    }
                    let v = if m <= center { (m - left) / (center - left) } else { (right - m) / (right - center) };
                    Some((i, v as f32))
                })
                .collect();
            let start = w.first().map_or(0, |(i, _)| *i);
            (start, w.into_iter().map(|(_, v)| v).collect())
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frame_count_snips_edges() {
        let f = Fbank::new();
        assert!(f.compute(&[0.0; 399]).is_empty());
        assert_eq!(f.compute(&[0.0; 400]).len(), 1);
        assert_eq!(f.compute(&vec![0.0; 16_000]).len(), 98);
    }

    #[test]
    fn tone_lands_in_its_band() {
        let x: Vec<f32> = (0..16_000).map(|i| 0.1 * (2.0 * std::f32::consts::PI * 1000.0 * i as f32 / 16_000.0).sin()).collect();
        let rows = Fbank::new().compute(&x);
        let row = rows[10];
        let peak = row.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0;
        // 1 kHz は mel で約 1000。20 Hz〜8 kHz（mel 32〜2840）を 81 等分した幅 34.7 なので、中心が 1000 に近いのは 27 本目（0 始まり）
        assert!((26..=28).contains(&peak), "peak bin {peak}");
        // 無音は床の値（ln(f32::EPSILON)）
        assert_eq!(Fbank::new().compute(&[0.0; 400])[0][0], f32::EPSILON.ln());
    }
}
