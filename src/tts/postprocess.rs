//! 合成した音声の前後の切り落とし。
//! 元: koewa-suite/irodori_tts/inference_runtime.py の find_flattening_point・find_leading_onset・limit_leading_cut・_trim_audio_ends。
//! - 末尾: 潜在がほぼ 0 で平らになったところから後ろを切る。
//! - 先頭: 話者の埋め込みに残っている前の発話の名残（短い音 → 無音 → 本当の発話）を切る。

/// 末尾の判定の設定（SamplingRequest の tail_* の既定値）
#[derive(Debug, Clone, Copy)]
pub struct TailTrim {
    pub window: usize,
    pub std_threshold: f32,
    pub mean_threshold: f32,
}
impl Default for TailTrim {
    fn default() -> Self {
        Self { window: 20, std_threshold: 0.05, mean_threshold: 0.1 }
    }
}

/// 先頭の判定の設定（find_leading_onset の既定値）
#[derive(Debug, Clone, Copy)]
pub struct LeadingTrim {
    pub max_burst_s: f64,
    pub min_gap_s: f64,
    pub rel_db: f32,
    pub floor_db: f32,
    pub keep_margin_s: f64,
    /// 切る量がこの割合を超えたら切らない（koewa-suite の LEADING_TRIM_MAX_RATIO の既定 0.5）
    pub max_ratio: f64,
}
impl Default for LeadingTrim {
    fn default() -> Self {
        Self { max_burst_s: 0.30, min_gap_s: 0.20, rel_db: -35.0, floor_db: -55.0, keep_margin_s: 0.03, max_ratio: 0.5 }
    }
}

/// 先頭の判定を重ねる上限（埋め込みによっては名残が2つ続く。本当の発話を食わないよう回数を抑える）
const LEADING_TRIM_PASSES: usize = 3;
/// 先頭の判定の窓（秒）。半分ずつずらす
const ONSET_WINDOW_S: f64 = 0.02;
/// dB にするときの下限（log の 0 を避ける）
const POWER_FLOOR: f32 = 1e-12;

/// latent: (T, D) を行ごとに並べたもの。後ろに 0 を window 行足し、
/// 窓（window 行 × D）の標準偏差と平均がともに小さい最初の位置を返す。無ければ T。
pub fn find_flattening_point(latent: &[f32], dim: usize, cfg: &TailTrim) -> usize {
    let total = latent.len().checked_div(dim).unwrap_or(0);
    if total == 0 || cfg.window == 0 {
        return total;
    }
    let value = |row: usize, col: usize| if row < total { latent[row * dim + col] } else { 0.0 };
    let n = (cfg.window * dim) as f64;
    for start in 0..total {
        let (mut sum, mut sq) = (0f64, 0f64);
        for row in start..start + cfg.window {
            for col in 0..dim {
                let v = value(row, col) as f64;
                sum += v;
                sq += v * v;
            }
        }
        let mean = sum / n;
        let std = (sq / n - mean * mean).max(0.0).sqrt();
        if std < cfg.std_threshold as f64 && mean.abs() < cfg.mean_threshold as f64 {
            return start;
        }
    }
    total
}

/// 先頭の「短い音（≤ max_burst_s）→ 無音（≥ min_gap_s）→ 発話」を見つけ、発話の少し前の位置を返す。無ければ 0。
pub fn find_leading_onset(audio: &[f32], sample_rate: u32, cfg: &LeadingTrim) -> usize {
    // サンプル数への換算は Python（float は f64）と同じ精度で
    let sr = sample_rate as f64;
    let win = ((ONSET_WINDOW_S * sample_rate as f64) as usize).max(1);
    let hop = (win / 2).max(1);
    if audio.len() < win {
        return 0;
    }
    let frames = (audio.len() - win) / hop + 1;
    let db: Vec<f32> = (0..frames)
        .map(|i| {
            let w = &audio[i * hop..i * hop + win];
            let ms = w.iter().map(|x| x * x).sum::<f32>() / win as f32;
            20.0 * ms.max(POWER_FLOOR).sqrt().log10()
        })
        .collect();
    let max_db = db.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let threshold = (max_db + cfg.rel_db).max(cfg.floor_db);
    let voiced: Vec<bool> = db.iter().map(|&d| d > threshold).collect();
    let Some(first) = voiced.iter().position(|&v| v) else { return 0 };
    let mut end = first;
    while end + 1 < voiced.len() && voiced[end + 1] {
        end += 1;
    }
    let burst_s = (end - first + 1) as f64 * hop as f64 / sr;
    let mut next = end + 1;
    while next < voiced.len() && !voiced[next] {
        next += 1;
    }
    if next >= voiced.len() {
        return 0;
    }
    let gap_s = (next - end - 1) as f64 * hop as f64 / sr;
    if burst_s <= cfg.max_burst_s && gap_s >= cfg.min_gap_s {
        let margin = (cfg.keep_margin_s * sample_rate as f64) as usize;
        return (next * hop).saturating_sub(margin);
    }
    0
}

/// 切る量が長さの max_ratio を超えたら、短い間投詞＋間（「おい、ハゲ」）を名残と見誤ったとみなして切らない
pub fn limit_leading_cut(start: usize, length: usize, max_ratio: f64) -> usize {
    if start == 0 || length == 0 || max_ratio >= 1.0 {
        return start;
    }
    if start as f64 > length as f64 * max_ratio { 0 } else { start }
}

/// 前後を切った範囲 [start, end)。audio は合成した波形、latent はその潜在 (T, D)、hop は潜在 1 フレームのサンプル数。
pub fn trim_range(
    audio: &[f32],
    latent: &[f32],
    dim: usize,
    hop: usize,
    sample_rate: u32,
    tail: Option<&TailTrim>,
    leading: Option<&LeadingTrim>,
) -> (usize, usize) {
    let mut end = audio.len();
    if let Some(t) = tail {
        let flat = find_flattening_point(latent, dim, t) * hop;
        if flat > 0 {
            end = end.min(flat);
        }
    }
    let mut start = 0;
    if let Some(l) = leading {
        for _ in 0..LEADING_TRIM_PASSES {
            let rel = find_leading_onset(&audio[start..end], sample_rate, l);
            // 末尾の切り落としを越えては切らない
            if rel == 0 || start + rel >= end {
                break;
            }
            start += rel;
        }
        start = limit_leading_cut(start, end, l.max_ratio);
    }
    (start, end)
}

#[cfg(test)]
mod tests {
    use super::*;

    const SR: u32 = 48_000;

    fn tone(seconds: f32, amp: f32) -> Vec<f32> {
        (0..(seconds * SR as f32) as usize).map(|i| amp * (i as f32 * 0.05).sin()).collect()
    }

    #[test]
    fn flattening_point_finds_flat_zero_tail() {
        let dim = 4;
        let mut lat: Vec<f32> = (0..30 * dim).map(|i| ((i * 7) % 5) as f32 - 2.0).collect();
        lat.extend(std::iter::repeat_n(0.0, 25 * dim));
        assert_eq!(find_flattening_point(&lat, dim, &TailTrim::default()), 30);
        // ずっと動いていれば最後まで
        let busy: Vec<f32> = (0..40 * dim).map(|i| ((i * 7) % 5) as f32 - 2.0).collect();
        assert_eq!(find_flattening_point(&busy, dim, &TailTrim::default()), 40);
    }

    #[test]
    fn leading_onset_cuts_burst_then_gap() {
        // 0.1 秒の音 → 0.3 秒の無音 → 1 秒の発話
        let mut a = tone(0.1, 0.5);
        a.extend(vec![0.0; (0.3 * SR as f32) as usize]);
        let speech_at = a.len();
        a.extend(tone(1.0, 0.5));
        let cut = find_leading_onset(&a, SR, &LeadingTrim::default());
        let err = cut.abs_diff(speech_at) as f32 / SR as f32;
        assert!(cut > 0 && err < 0.05, "cut {cut} speech_at {speech_at}");
        // いきなり発話が始まるなら切らない
        assert_eq!(find_leading_onset(&tone(1.0, 0.5), SR, &LeadingTrim::default()), 0);
    }

    #[test]
    fn oversized_leading_cut_is_undone() {
        assert_eq!(limit_leading_cut(600, 1000, 0.5), 0);
        assert_eq!(limit_leading_cut(400, 1000, 0.5), 400);
        assert_eq!(limit_leading_cut(600, 1000, 1.0), 600);
    }
}
