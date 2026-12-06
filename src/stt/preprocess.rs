//! 文字起こしの前に音声を整える（koewa-suite の stt.prepare_audio と同じ手順）。
//! 直流を除く → 80 Hz の高域通過（2 次の Butterworth）→ 音量を -20 dBFS にそろえる → 振り切れを抑える → 1 秒に満たなければ無音で埋める。
//! マイクの音量がまちまちでも、モデルには同じくらいの大きさで渡すため。

/// 前処理の設定（既定値は koewa-suite の TranscribeConfig と同じ）
#[derive(Debug, Clone, PartialEq)]
pub struct PrepareOptions {
    /// 高域通過の周波数（Hz）。0 なら通さない
    pub highpass_hz: f64,
    /// そろえる音量（RMS、dBFS）
    pub target_dbfs: f64,
    /// 上げる量の上限（dB）。ほとんど無音の区間で雑音を持ち上げすぎないため
    pub max_gain_db: f64,
    /// 振幅の上限
    pub peak_ceiling: f32,
    /// これより短い音声は後ろを無音で埋める（秒）。Whisper は 1 秒未満だと幻覚が増える
    pub min_audio_sec: f64,
}

impl Default for PrepareOptions {
    fn default() -> Self {
        Self { highpass_hz: 80.0, target_dbfs: -20.0, max_gain_db: 30.0, peak_ceiling: 0.97, min_audio_sec: 1.0 }
    }
}

/// 2 次の IIR（biquad）の係数。scipy の sos の 1 行（b0 b1 b2 1 a1 a2）と同じ並び
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Biquad {
    pub b: [f64; 3],
    pub a: [f64; 2],
}

impl Biquad {
    /// 2 次の Butterworth の高域通過。scipy.signal.butter(2, cutoff, "high", fs=rate) と同じ
    /// （双一次変換で、カットオフ周波数を前もってゆがめておく）。
    pub fn butterworth_highpass(cutoff_hz: f64, rate: f64) -> Self {
        let k = (std::f64::consts::PI * cutoff_hz / rate).tan();
        let k2 = k * k;
        let s2 = std::f64::consts::SQRT_2;
        let norm = 1.0 / (1.0 + s2 * k + k2);
        Self { b: [norm, -2.0 * norm, norm], a: [2.0 * (k2 - 1.0) * norm, (1.0 - s2 * k + k2) * norm] }
    }

    /// 初期状態 0 で通す（scipy の sosfilt と同じ、転置直接 II 形）
    pub fn filter(&self, x: &mut [f64]) {
        let (mut z1, mut z2) = (0.0, 0.0);
        for v in x.iter_mut() {
            let y = self.b[0] * *v + z1;
            z1 = self.b[1] * *v - self.a[0] * y + z2;
            z2 = self.b[2] * *v - self.a[1] * y;
            *v = y;
        }
    }
}

/// audio（rate の モノラル）を整える
pub fn prepare(audio: &[f32], rate: u32, opt: &PrepareOptions) -> Vec<f32> {
    if audio.is_empty() {
        return Vec::new();
    }
    let mean = audio.iter().map(|&v| v as f64).sum::<f64>() / audio.len() as f64;
    let mut x: Vec<f64> = audio.iter().map(|&v| v as f64 - mean).collect();
    if opt.highpass_hz > 0.0 && rate as f64 > 2.0 * opt.highpass_hz {
        Biquad::butterworth_highpass(opt.highpass_hz, rate as f64).filter(&mut x);
    }
    // koewa-suite はフィルタのあと f32 に戻してから音量を測る
    let mut y: Vec<f32> = x.iter().map(|&v| v as f32).collect();
    let rms = (y.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>() / y.len() as f64).sqrt();
    if rms > 0.0 {
        let gain_db = (opt.target_dbfs - 20.0 * rms.log10()).min(opt.max_gain_db);
        let g = 10f64.powf(gain_db / 20.0) as f32;
        y.iter_mut().for_each(|v| *v *= g);
    }
    let peak = y.iter().fold(0f32, |m, v| m.max(v.abs()));
    if peak > opt.peak_ceiling {
        let g = opt.peak_ceiling / peak;
        y.iter_mut().for_each(|v| *v *= g);
    }
    let min_len = (opt.min_audio_sec * rate as f64) as usize;
    if y.len() < min_len {
        y.resize(min_len, 0.0);
    }
    y
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn butterworth_matches_scipy() {
        // scipy.signal.butter(2, 80, btype="high", fs=16000, output="sos")
        let want_b = [0.9780304792065597, -1.9560609584131194, 0.9780304792065597];
        let want_a = [-1.9555782403150352, 0.9565436765112031];
        let f = Biquad::butterworth_highpass(80.0, 16_000.0);
        for (g, w) in f.b.iter().chain(&f.a).zip(want_b.iter().chain(&want_a)) {
            assert!((g - w).abs() < 1e-12, "{g} != {w}");
        }
    }

    #[test]
    fn highpass_removes_rumble_and_keeps_voice_band() {
        let rate = 16_000.0;
        let f = Biquad::butterworth_highpass(80.0, rate);
        let gain = |freq: f64| {
            let mut x: Vec<f64> = (0..16_000).map(|i| (2.0 * std::f64::consts::PI * freq * i as f64 / rate).sin()).collect();
            f.filter(&mut x);
            // 立ち上がりを除いた振幅
            x[8_000..].iter().fold(0f64, |m, v| m.max(v.abs()))
        };
        assert!(gain(20.0) < 0.07, "20 Hz: {}", gain(20.0));
        assert!((gain(80.0) - std::f64::consts::FRAC_1_SQRT_2).abs() < 0.01, "80 Hz は -3 dB");
        assert!(gain(1000.0) > 0.99);
    }

    #[test]
    fn prepare_sets_level_and_pads() {
        let rate = 16_000;
        let quiet: Vec<f32> = (0..8_000).map(|i| (i as f32 * 0.2).sin() * 0.01).collect();
        let y = prepare(&quiet, rate, &PrepareOptions::default());
        assert_eq!(y.len(), 16_000, "1 秒まで埋める");
        let rms = (y[..8_000].iter().map(|v| v * v).sum::<f32>() / 8_000.0).sqrt();
        assert!((20.0 * rms.log10() + 20.0).abs() < 0.1, "-20 dBFS: {}", 20.0 * rms.log10());
        assert!(y[8_000..].iter().all(|&v| v == 0.0));
        assert!(prepare(&[], rate, &PrepareOptions::default()).is_empty());
        assert_eq!(prepare(&[0.0; 100], rate, &PrepareOptions::default()), vec![0.0; 16_000]);
    }
}
