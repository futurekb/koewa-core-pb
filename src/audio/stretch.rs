//! 短いクリップの形を整える（koewa-suite の voice_suite/audio/time_stretch.py と、voice_engine.py の trim_edge_silence・_build_clips）。
//! - time_stretch: 音程を変えずに速さだけを変える（WSOLA）。入力から rate 倍の間隔で枠を取り出し、窓を掛けて半分ずつ重ねて並べる。
//!   各枠は、前の枠の自然な続きと最もよく重なる位置を ±10 ms の範囲で探して選ぶので、継ぎ目がプツプツしにくい。
//! - trim_edge_silence: 前後の無音を削る（短い余白は残す）。
//! - fit_clip: 上限より少し長いクリップを、その倍率までなら縮めて収める（それより長ければ使わない）。
//! - split_speech_rate: 話速を、TTS の長さの予測に任せる分と、合成後に縮める分に分ける（縮めすぎるとモデルが音を落とすため）。

/// 1 枠の長さ（音声の基本周期を数個含む程度）
const FRAME_MS: f64 = 25.0;
/// つなぎ目を探す幅
const TOLERANCE_MS: f64 = 10.0;
/// 無音を測る枠の長さ
const SILENCE_FRAME_S: f64 = 0.010;
/// これより静かな枠は無音
const SILENCE_DBFS: f32 = -45.0;
/// 削ったあとに残す、頭と終わりの余白
const KEEP_LEAD_S: f64 = 0.02;
const KEEP_TRAIL_S: f64 = 0.06;
/// 縮めた結果がちょうど上限に張り付かないための余裕
const FIT_HEADROOM: f64 = 1.02;
/// 速さを変えないとみなす差
const RATE_EPS: f64 = 1e-3;
/// TTS の長さの予測に任せる話速の上限（koewa-suite の MODEL_RATE_MAX。1.5 倍・2.0 倍で「へぇ〜」などが消えた）
pub const MODEL_RATE_MAX: f64 = 1.3;

/// 話速を（長さの予測に任せる倍率, 合成後に縮める倍率）に分ける。遅くする側は予測に任せる
pub fn split_speech_rate(rate: f64) -> (f64, f64) {
    if rate <= MODEL_RATE_MAX { (rate, 1.0) } else { (MODEL_RATE_MAX, rate / MODEL_RATE_MAX) }
}

/// numpy の np.hanning(n)
fn hanning(n: usize) -> Vec<f32> {
    if n == 1 {
        return vec![1.0];
    }
    (0..n).map(|k| (0.5 - 0.5 * (2.0 * std::f64::consts::PI * k as f64 / (n - 1) as f64).cos()) as f32).collect()
}

/// a の中で v と最もよく重なる位置（np.argmax(np.correlate(a, v, 'valid'))。同じ値なら前の方）
fn best_offset(a: &[f32], v: &[f32]) -> usize {
    let mut best = (0, f32::NEG_INFINITY);
    for k in 0..=(a.len() - v.len()) {
        let s: f32 = a[k..k + v.len()].iter().zip(v).map(|(x, y)| x * y).sum();
        if s > best.1 {
            best = (k, s);
        }
    }
    best.0
}

/// モノラルの波形を rate 倍速にする（rate > 1 で短くなる）。音程は変わらない
pub fn time_stretch(x: &[f32], rate: f64, sr: u32) -> Vec<f32> {
    if (rate - 1.0).abs() < RATE_EPS || x.is_empty() {
        return x.to_vec();
    }
    let n = ((sr as f64 * FRAME_MS / 1000.0) as usize / 2 * 2).max(2);
    let hop_out = n / 2;
    let hop_in = hop_out as f64 * rate;
    let tol = (sr as f64 * TOLERANCE_MS / 1000.0) as usize;
    let win = hanning(n);
    let mut padded = vec![0.0f32; tol];
    padded.extend_from_slice(x);
    padded.resize(padded.len() + n + tol, 0.0);
    let out_len = (x.len() as f64 / rate) as usize;
    let mut y = vec![0.0f32; out_len + 2 * n];
    let mut weight = vec![0.0f32; y.len()];
    let mut prev: Option<usize> = None;
    for k in 0.. {
        let nominal = (k as f64 * hop_in) as usize + tol;
        let at = k * hop_out;
        if nominal + n + tol > padded.len() || at + n > y.len() {
            break;
        }
        let pos = match prev {
            None => nominal,
            Some(p) => {
                // 前の枠の続き（端では短くなる。numpy の切り出しと同じ）
                let start = (p + hop_out).min(padded.len());
                let natural = &padded[start..(start + n).min(padded.len())];
                nominal - tol + best_offset(&padded[nominal - tol..nominal + tol + n], natural)
            }
        };
        for i in 0..n {
            y[at + i] += padded[pos + i] * win[i];
            weight[at + i] += win[i];
        }
        prev = Some(pos);
    }
    y.iter().zip(&weight).take(out_len).map(|(v, w)| v / w.max(1e-3)).collect()
}

/// 前後の無音を削る。全部が無音なら空
pub fn trim_edge_silence(data: &[f32], sr: u32) -> Vec<f32> {
    let frame = ((sr as f64 * SILENCE_FRAME_S) as usize).max(1);
    let n = data.len() / frame;
    if n == 0 {
        return data.to_vec();
    }
    let loud: Vec<usize> = (0..n)
        .filter(|&i| {
            let f = &data[i * frame..(i + 1) * frame];
            let mean = f.iter().map(|v| v * v).sum::<f32>() / frame as f32;
            20.0 * (mean + 1e-12).sqrt().log10() > SILENCE_DBFS
        })
        .collect();
    let (Some(&first), Some(&last)) = (loud.first(), loud.last()) else { return Vec::new() };
    let start = (first * frame).saturating_sub((sr as f64 * KEEP_LEAD_S) as usize);
    let end = ((last + 1) * frame + (sr as f64 * KEEP_TRAIL_S) as usize).min(data.len());
    data[start..end].to_vec()
}

/// 前後の無音を削り、max_sec より長ければ max_fit 倍までなら縮める。それでも収まらなければ None（使わない）
pub fn fit_clip(samples: &[f32], sr: u32, max_sec: f64, max_fit: f64) -> Option<Vec<f32>> {
    let clip = trim_edge_silence(samples, sr);
    if clip.is_empty() {
        return None;
    }
    let length = clip.len() as f64 / sr as f64;
    if length <= max_sec {
        return Some(clip);
    }
    let need = length / max_sec * FIT_HEADROOM;
    (need <= max_fit).then(|| time_stretch(&clip, need, sr))
}

#[cfg(test)]
mod tests {
    use super::*;

    const SR: u32 = 48_000;

    fn tone(sec: f64, hz: f64) -> Vec<f32> {
        (0..(sec * SR as f64) as usize).map(|i| (0.5 * (2.0 * std::f64::consts::PI * hz * i as f64 / SR as f64).sin()) as f32).collect()
    }

    #[test]
    fn stretch_changes_length_not_pitch() {
        let x = tone(1.0, 220.0);
        let y = time_stretch(&x, 1.25, SR);
        assert_eq!(y.len(), (x.len() as f64 / 1.25) as usize);
        // 音程: ゼロ交差の数は長さに比例して減る（周波数は同じ）
        let crossings = |s: &[f32]| s.windows(2).filter(|w| (w[0] < 0.0) != (w[1] < 0.0)).count() as f64 / s.len() as f64;
        assert!((crossings(&y) / crossings(&x) - 1.0).abs() < 0.03, "{} vs {}", crossings(&y), crossings(&x));
        assert_eq!(time_stretch(&x, 1.0, SR), x);
    }

    #[test]
    fn trims_silence_but_keeps_a_margin() {
        let mut x = vec![0.0f32; SR as usize / 2];
        x.extend(tone(0.3, 300.0));
        x.extend(vec![0.0f32; SR as usize / 2]);
        let y = trim_edge_silence(&x, SR);
        let sec = y.len() as f64 / SR as f64;
        assert!((sec - (0.3 + KEEP_LEAD_S + KEEP_TRAIL_S)).abs() < 0.011, "{sec}");
        assert!(trim_edge_silence(&[0.0; 4800], SR).is_empty());
    }

    #[test]
    fn fit_shrinks_a_little_long_clip_and_drops_a_long_one() {
        let short = fit_clip(&tone(0.5, 300.0), SR, 0.7, 1.3).unwrap();
        assert_eq!(short.len(), SR as usize / 2);
        let longish = fit_clip(&tone(0.8, 300.0), SR, 0.7, 1.3).unwrap();
        assert!((longish.len() as f64 / SR as f64) < 0.7);
        assert!(fit_clip(&tone(1.0, 300.0), SR, 0.7, 1.3).is_none());
    }
}
