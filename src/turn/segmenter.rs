//! マイクの音を発話の区間に切る（koewa-suite の irodori_tts/speech_segmenter.py と同じ手順）。
//! - 32 ms ごとに、話し声の帯域（200〜3800 Hz、4 次の Butterworth の帯域通過）の音量を測る。
//! - 雑音の基準は、直近 3 秒の音量の 20 パーセンタイルを、下がるときは速く・上がるときはゆっくり追う。
//! - 基準 + 9 dB を 2 ブロック続けて超えたら区間を開く（0.4 秒前から録音を残す）。基準 + 4 dB を 0.6 秒下回ったら閉じる。
//! - 声のあった長さが 0.18 秒未満の区間は捨てる。30 秒で打ち切る。
//!
//! 音声のデバイスは持たない（ブロックを押し込むだけ）。

use anyhow::{Result, bail};
use std::collections::VecDeque;

/// 全部 0 のブロックの音量
const DIGITAL_SILENCE_DB: f64 = -120.0;
/// 帯域通過の次数（koewa-suite と同じ 4）
const BAND_ORDER: usize = 4;
/// 帯域の上限は、ナイキスト周波数のこの割合まで（koewa-suite と同じ）
const MAX_BAND_OF_NYQUIST: f64 = 0.99;

#[derive(Debug, Clone, PartialEq)]
pub struct SegmenterConfig {
    pub sample_rate: u32,
    pub block_sec: f64,
    pub band_low_hz: f64,
    pub band_high_hz: f64,
    /// 区間の頭の前に残す長さ
    pub preroll_sec: f64,
    /// これだけ終了のしきい値を下回ったら閉じる
    pub hangover_sec: f64,
    /// 基準からこれだけ上で開く
    pub start_margin_db: f64,
    /// 基準からこれだけ上を下回ったら「声が無い」
    pub end_margin_db: f64,
    /// 開くのに要る、開始のしきい値を超えたブロックの連続数（クリックや物音を除く）
    pub onset_blocks: usize,
    /// 開始のしきい値の下限（静かな部屋で自分の雑音で開かないように）
    pub min_start_db: f64,
    pub min_speech_sec: f64,
    pub max_speech_sec: f64,
    /// 最初にこれだけ測ってから検出を始める
    pub calib_sec: f64,
    /// 雑音の基準を取る窓
    pub ambient_window_sec: f64,
    /// 窓の中のこのパーセンタイルを雑音とみなす
    pub calib_percentile: f64,
    /// 基準を追う速さ（1 ブロックあたり）。下がるとき・上がるとき
    pub floor_down_alpha: f64,
    pub floor_up_alpha: f64,
    pub floor_min_db: f64,
    pub floor_max_db: f64,
}

impl Default for SegmenterConfig {
    fn default() -> Self {
        Self {
            sample_rate: 16_000,
            block_sec: 0.032,
            band_low_hz: 200.0,
            band_high_hz: 3800.0,
            preroll_sec: 0.40,
            hangover_sec: 0.60,
            start_margin_db: 9.0,
            end_margin_db: 4.0,
            onset_blocks: 2,
            min_start_db: -55.0,
            min_speech_sec: 0.18,
            max_speech_sec: 30.0,
            calib_sec: 0.3,
            ambient_window_sec: 3.0,
            calib_percentile: 20.0,
            floor_down_alpha: 0.30,
            floor_up_alpha: 0.05,
            floor_min_db: -75.0,
            floor_max_db: -25.0,
        }
    }
}

impl SegmenterConfig {
    pub fn block_samples(&self) -> usize {
        ((self.sample_rate as f64 * self.block_sec).round_ties_even() as usize).max(1)
    }
    /// 秒をブロックの数に（Python の round と同じく、ちょうど半分は偶数へ。0.4 秒は 12.5 → 12）
    fn blocks(&self, sec: f64) -> usize {
        ((sec / self.block_sec).round_ties_even() as usize).max(1)
    }
}

/// 閉じた区間（発話 1 つ）
#[derive(Debug, Clone, PartialEq)]
pub struct Segment {
    pub audio: Vec<f32>,
    /// 声のあった（終了のしきい値を超えた）ブロックの長さ。頭の前の録音と終わりの無音は含まない
    pub speech_sec: f64,
    pub total_sec: f64,
    pub peak_db: f64,
    /// 開いたときの雑音の基準
    pub noise_floor_db: f64,
    pub reason: CloseReason,
}

impl Segment {
    pub fn snr_db(&self) -> f64 {
        self.peak_db - self.noise_floor_db
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CloseReason {
    Silence,
    MaxLength,
    Flush,
}

/// 2 次の節の係数（b0 b1 b2 / a1 a2）
#[derive(Debug, Clone, Copy)]
struct Sos {
    b: [f64; 3],
    a: [f64; 2],
}

#[derive(Debug, Clone, Copy, Default)]
struct C(f64, f64);
impl C {
    fn add(self, o: C) -> C {
        C(self.0 + o.0, self.1 + o.1)
    }
    fn sub(self, o: C) -> C {
        C(self.0 - o.0, self.1 - o.1)
    }
    fn mul(self, o: C) -> C {
        C(self.0 * o.0 - self.1 * o.1, self.0 * o.1 + self.1 * o.0)
    }
    fn div(self, o: C) -> C {
        let d = o.0 * o.0 + o.1 * o.1;
        C((self.0 * o.0 + self.1 * o.1) / d, (self.1 * o.0 - self.0 * o.1) / d)
    }
    fn scale(self, s: f64) -> C {
        C(self.0 * s, self.1 * s)
    }
    fn sqrt(self) -> C {
        let r = (self.0 * self.0 + self.1 * self.1).sqrt();
        let re = ((r + self.0) / 2.0).max(0.0).sqrt();
        let im = ((r - self.0) / 2.0).max(0.0).sqrt();
        C(re, if self.1 < 0.0 { -im } else { im })
    }
}

/// scipy.signal.butter(order, [low, high], "band", fs=fs, output="sos") と同じ周波数特性の 2 次の節
/// （アナログの原型 → 帯域通過への変換 → 双一次変換。極は共役の組ごとに 1 節、零は各節に +1 と −1）
fn butter_bandpass(order: usize, low: f64, high: f64, fs: f64) -> Vec<Sos> {
    // scipy は fs を 2 に正規化してから前もってゆがめる: warped = 4·tan(π·Wn/2)、Wn = 2f/fs
    let warp = |f: f64| 4.0 * (std::f64::consts::PI * (2.0 * f / fs) / 2.0).tan();
    let (w1, w2) = (warp(low), warp(high));
    let (bw, wo) = (w2 - w1, (w1 * w2).sqrt());
    let mut poles = Vec::with_capacity(2 * order);
    for m in (0..order).map(|k| -(order as f64) + 1.0 + 2.0 * k as f64) {
        let a = std::f64::consts::PI * m / (2.0 * order as f64);
        let p = C(-a.cos(), -a.sin()); // −exp(iπm/2N)
        let half = p.scale(bw / 2.0);
        let d = half.mul(half).sub(C(wo * wo, 0.0)).sqrt();
        poles.push(half.add(d));
        poles.push(half.sub(d));
    }
    // 双一次変換（fs = 2）: z = (4 + s) / (4 − s)
    let four = C(4.0, 0.0);
    let zp: Vec<C> = poles.iter().map(|&p| four.add(p).div(four.sub(p))).collect();
    // 利得: k·bw^N · 4^N / Π(4 − p)（原型の零は無く、帯域通過で原点に N 個）
    let mut den = C(1.0, 0.0);
    for &p in &poles {
        den = den.mul(four.sub(p));
    }
    let gain = bw.powi(order as i32) * 4f64.powi(order as i32) / den.0;
    let mut out: Vec<Sos> = zp
        .iter()
        .filter(|p| p.1 > 0.0)
        .map(|p| Sos { b: [1.0, 0.0, -1.0], a: [-2.0 * p.0, p.0 * p.0 + p.1 * p.1] })
        .collect();
    if let Some(first) = out.first_mut() {
        first.b = first.b.map(|v| v * gain);
    }
    out
}

/// 2 次の節を順に通す（転置直接 II 形。状態はブロックをまたいで持つ）
struct SosFilter {
    sos: Vec<Sos>,
    z: Vec<[f64; 2]>,
}

impl SosFilter {
    fn new(sos: Vec<Sos>) -> Self {
        let z = vec![[0.0; 2]; sos.len()];
        Self { sos, z }
    }
    fn reset(&mut self) {
        self.z.iter_mut().for_each(|z| *z = [0.0; 2]);
    }
    fn process(&mut self, x: &[f32], out: &mut Vec<f64>) {
        out.clear();
        out.extend(x.iter().map(|&v| v as f64));
        for (s, z) in self.sos.iter().zip(self.z.iter_mut()) {
            for v in out.iter_mut() {
                let y = s.b[0] * *v + z[0];
                z[0] = s.b[1] * *v - s.a[0] * y + z[1];
                z[1] = s.b[2] * *v - s.a[1] * y;
                *v = y;
            }
        }
    }
}

fn rms_db(x: &[f64]) -> f64 {
    if x.is_empty() {
        return DIGITAL_SILENCE_DB;
    }
    let rms = (x.iter().map(|v| v * v).sum::<f64>() / x.len() as f64).sqrt();
    if rms <= 0.0 { DIGITAL_SILENCE_DB } else { (20.0 * rms.log10()).max(DIGITAL_SILENCE_DB) }
}

/// numpy.percentile（線形補間）
fn percentile(v: &VecDeque<f64>, p: f64) -> f64 {
    let mut s: Vec<f64> = v.iter().copied().collect();
    s.sort_by(f64::total_cmp);
    if s.is_empty() {
        return DIGITAL_SILENCE_DB;
    }
    let pos = p / 100.0 * (s.len() - 1) as f64;
    let (lo, hi) = (pos.floor() as usize, pos.ceil() as usize);
    s[lo] + (s[hi] - s[lo]) * (pos - lo as f64)
}

pub struct SpeechSegmenter {
    pub cfg: SegmenterConfig,
    filter: SosFilter,
    block: usize,
    /// 頭の前の録音（いつも回しておく）
    ring: VecDeque<Vec<f32>>,
    ring_max: usize,
    speech: Vec<Vec<f32>>,
    carry: Vec<f32>,
    levels: VecDeque<f64>,
    levels_max: usize,
    calib_blocks: usize,
    hangover_blocks: usize,
    max_blocks: usize,
    filtered: Vec<f64>,
    // 状態
    floor_db: f64,
    level_db: f64,
    in_speech: bool,
    above: usize,
    silence_blocks: usize,
    speech_blocks: usize,
    peak_db: f64,
    onset_floor_db: f64,
    calibrating: bool,
}

impl SpeechSegmenter {
    pub fn new(cfg: SegmenterConfig) -> Result<Self> {
        let nyquist = cfg.sample_rate as f64 / 2.0;
        let high = cfg.band_high_hz.min(nyquist * MAX_BAND_OF_NYQUIST);
        if !(cfg.band_low_hz > 0.0 && cfg.band_low_hz < high) || cfg.block_sec <= 0.0 {
            bail!(
                "区切り器の設定が使えない（帯域 {}〜{} Hz・レート {} Hz・ブロック {} 秒）",
                cfg.band_low_hz,
                cfg.band_high_hz,
                cfg.sample_rate,
                cfg.block_sec
            );
        }
        let filter = SosFilter::new(butter_bandpass(BAND_ORDER, cfg.band_low_hz, high, cfg.sample_rate as f64));
        let calib_blocks = cfg.blocks(cfg.calib_sec);
        let mut s = Self {
            block: cfg.block_samples(),
            ring_max: cfg.blocks(cfg.preroll_sec),
            levels_max: calib_blocks.max(cfg.blocks(cfg.ambient_window_sec)),
            calib_blocks,
            hangover_blocks: cfg.blocks(cfg.hangover_sec),
            max_blocks: cfg.blocks(cfg.max_speech_sec),
            filter,
            ring: VecDeque::new(),
            speech: Vec::new(),
            carry: Vec::new(),
            levels: VecDeque::new(),
            filtered: Vec::new(),
            floor_db: -60.0,
            level_db: DIGITAL_SILENCE_DB,
            in_speech: false,
            above: 0,
            silence_blocks: 0,
            speech_blocks: 0,
            peak_db: DIGITAL_SILENCE_DB,
            onset_floor_db: -60.0,
            calibrating: true,
            cfg,
        };
        s.reset();
        Ok(s)
    }

    /// 溜めた音を捨てて、測り直しから始める
    pub fn reset(&mut self) {
        self.ring.clear();
        self.speech.clear();
        self.carry.clear();
        self.levels.clear();
        self.filter.reset();
        self.floor_db = -60.0;
        self.level_db = DIGITAL_SILENCE_DB;
        self.in_speech = false;
        self.above = 0;
        self.silence_blocks = 0;
        self.speech_blocks = 0;
        self.peak_db = DIGITAL_SILENCE_DB;
        self.onset_floor_db = -60.0;
        self.calibrating = true;
    }

    pub fn level_db(&self) -> f64 {
        self.level_db
    }
    pub fn floor_db(&self) -> f64 {
        self.floor_db
    }
    pub fn start_threshold_db(&self) -> f64 {
        self.cfg.min_start_db.max(self.floor_db + self.cfg.start_margin_db)
    }
    pub fn end_threshold_db(&self) -> f64 {
        self.start_threshold_db() - (self.cfg.start_margin_db - self.cfg.end_margin_db)
    }
    pub fn is_speaking(&self) -> bool {
        self.in_speech
    }
    pub fn calibrating(&self) -> bool {
        self.calibrating
    }
    /// 最後のブロックが区間の中で、終了のしきい値を超えていた
    pub fn last_block_voiced(&self) -> bool {
        self.in_speech && self.silence_blocks == 0
    }
    /// 最後に押し込んだブロックの音
    pub fn last_block(&self) -> &[f32] {
        self.ring.back().map_or(&[], Vec::as_slice)
    }
    /// 開いている区間の音（頭の前の録音を含む）。閉じていれば空
    pub fn current_audio(&self) -> Vec<f32> {
        if self.in_speech { self.speech.concat() } else { Vec::new() }
    }

    /// 1 ブロックごとに f を呼びながら押し込む（長さは何でもよい。半端は次に持ち越す）。
    /// f は (このブロックで閉じた区間, 区切り器) を受け取る（ブロックごとの状態を見るため）
    pub fn push_each(&mut self, x: &[f32], mut f: impl FnMut(Option<Segment>, &SpeechSegmenter)) {
        self.carry.extend_from_slice(x);
        let n = self.block;
        let count = self.carry.len() / n;
        let all = std::mem::take(&mut self.carry);
        for i in 0..count {
            let seg = self.push_block(&all[i * n..(i + 1) * n]);
            f(seg, self);
        }
        self.carry = all[count * n..].to_vec();
    }

    /// 押し込んで、閉じた区間を返す
    pub fn push(&mut self, x: &[f32]) -> Vec<Segment> {
        let mut out = Vec::new();
        self.push_each(x, |s, _| out.extend(s));
        out
    }

    /// 開いている区間を閉じる（録音をやめるときなど）
    pub fn flush(&mut self) -> Option<Segment> {
        if self.in_speech { self.close(CloseReason::Flush) } else { None }
    }

    fn push_block(&mut self, block: &[f32]) -> Option<Segment> {
        let mut filtered = std::mem::take(&mut self.filtered);
        self.filter.process(block, &mut filtered);
        let db = rms_db(&filtered);
        self.filtered = filtered;
        self.level_db = db;
        push_bounded(&mut self.levels, db, self.levels_max);
        // いつも回しておく（閉じた直後に始まった発話にも頭の前の録音が付くように）
        push_bounded(&mut self.ring, block.to_vec(), self.ring_max);
        if self.calibrating {
            if self.levels.len() >= self.calib_blocks {
                self.floor_db = self.clamp_floor(percentile(&self.levels, self.cfg.calib_percentile));
                self.calibrating = false;
                tracing::debug!(
                    "区切り: 雑音の基準 {:.1} dB / 開始 {:.1} dB・終了 {:.1} dB",
                    self.floor_db,
                    self.start_threshold_db(),
                    self.end_threshold_db()
                );
                if self.floor_db >= self.cfg.floor_max_db {
                    tracing::warn!("区切り: 周りの雑音が大きすぎる（マイクの音量を下げる）");
                }
            }
            return None;
        }
        // 話している間も追う（止めると、部屋がうるさくなったとき区間から出られなくなる）
        let target = percentile(&self.levels, self.cfg.calib_percentile);
        let alpha = if target < self.floor_db { self.cfg.floor_down_alpha } else { self.cfg.floor_up_alpha };
        self.floor_db = self.clamp_floor(self.floor_db + (target - self.floor_db) * alpha);
        if self.in_speech {
            return self.advance(block, db);
        }
        if db >= self.start_threshold_db() {
            self.above += 1;
            if self.above >= self.cfg.onset_blocks {
                self.open();
            }
        } else {
            self.above = 0;
        }
        None
    }

    fn clamp_floor(&self, db: f64) -> f64 {
        db.clamp(self.cfg.floor_min_db, self.cfg.floor_max_db)
    }

    fn open(&mut self) {
        // ring にはこのブロックと、その前が入っている
        self.speech = self.ring.drain(..).collect();
        self.in_speech = true;
        self.silence_blocks = 0;
        self.speech_blocks = self.above;
        self.above = 0;
        self.peak_db = self.level_db;
        self.onset_floor_db = self.floor_db;
    }

    fn advance(&mut self, block: &[f32], db: f64) -> Option<Segment> {
        self.speech.push(block.to_vec());
        self.peak_db = self.peak_db.max(db);
        if db >= self.end_threshold_db() {
            self.speech_blocks += 1;
            self.silence_blocks = 0;
        } else {
            self.silence_blocks += 1;
            if self.silence_blocks >= self.hangover_blocks {
                return self.close(CloseReason::Silence);
            }
        }
        if self.speech.len() >= self.max_blocks {
            return self.close(CloseReason::MaxLength);
        }
        None
    }

    fn close(&mut self, reason: CloseReason) -> Option<Segment> {
        let blocks = std::mem::take(&mut self.speech);
        self.in_speech = false;
        self.above = 0;
        self.silence_blocks = 0;
        let speech_sec = self.speech_blocks as f64 * self.cfg.block_sec;
        self.speech_blocks = 0;
        if blocks.is_empty() || speech_sec < self.cfg.min_speech_sec {
            tracing::debug!("区切り: 短すぎるので捨てる（{speech_sec:.2} 秒）");
            return None;
        }
        let audio = blocks.concat();
        let total_sec = audio.len() as f64 / self.cfg.sample_rate as f64;
        Some(Segment { audio, speech_sec, total_sec, peak_db: self.peak_db, noise_floor_db: self.onset_floor_db, reason })
    }
}

fn push_bounded<T>(q: &mut VecDeque<T>, v: T, max: usize) {
    q.push_back(v);
    while q.len() > max {
        q.pop_front();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tone(freq: f64, amp: f64, sec: f64) -> Vec<f32> {
        (0..(sec * 16_000.0) as usize).map(|i| (amp * (2.0 * std::f64::consts::PI * freq * i as f64 / 16_000.0).sin()) as f32).collect()
    }

    #[test]
    fn bandpass_matches_scipy_response() {
        // scipy.signal.butter(4, [200, 3800], "band", fs=16000, output="sos") の周波数特性（|H| の dB）
        let sos = butter_bandpass(4, 200.0, 3800.0, 16_000.0);
        let gain_db = |f: f64| {
            let w = 2.0 * std::f64::consts::PI * f / 16_000.0;
            let z1 = C(w.cos(), -w.sin()); // z^-1
            let z2 = z1.mul(z1);
            let mut h = C(1.0, 0.0);
            for s in &sos {
                let num = C(s.b[0], 0.0).add(z1.scale(s.b[1])).add(z2.scale(s.b[2]));
                let den = C(1.0, 0.0).add(z1.scale(s.a[0])).add(z2.scale(s.a[1]));
                h = h.mul(num.div(den));
            }
            20.0 * (h.0 * h.0 + h.1 * h.1).sqrt().log10()
        };
        for (f, want) in [(100.0, -25.24696), (200.0, -3.0103), (1000.0, 0.0), (3800.0, -3.0103), (6000.0, -34.64696)] {
            assert!((gain_db(f) - want).abs() < 1e-3, "{f} Hz: {} dB（{want}）", gain_db(f));
        }
    }

    #[test]
    fn opens_with_preroll_and_closes_after_hangover() {
        let mut s = SpeechSegmenter::new(SegmenterConfig::default()).unwrap();
        let mut x = tone(1000.0, 0.0005, 1.0); // 静か（基準を決める）
        x.extend(tone(1000.0, 0.2, 1.0)); // 声
        x.extend(tone(1000.0, 0.0005, 1.0)); // 無音
        let segs = s.push(&x);
        assert_eq!(segs.len(), 1);
        let seg = &segs[0];
        assert_eq!(seg.reason, CloseReason::Silence);
        assert!((seg.speech_sec - 1.0).abs() < 0.1, "{}", seg.speech_sec);
        // 頭の前 0.4 秒＋声 1 秒＋終わりの 0.6 秒
        assert!((seg.total_sec - 2.0).abs() < 0.15, "{}", seg.total_sec);
        assert!(!s.is_speaking());
    }

    #[test]
    fn rejects_unusable_bands() {
        assert!(SpeechSegmenter::new(SegmenterConfig { band_low_hz: 9000.0, ..SegmenterConfig::default() }).is_err());
        assert!(SpeechSegmenter::new(SegmenterConfig { sample_rate: 300, ..SegmenterConfig::default() }).is_err());
    }

    #[test]
    fn short_clicks_and_rumble_do_not_open() {
        let mut s = SpeechSegmenter::new(SegmenterConfig::default()).unwrap();
        let mut x = tone(1000.0, 0.0005, 1.0);
        x.extend(tone(1000.0, 0.3, 0.1)); // 0.1 秒の音（短すぎる）
        x.extend(tone(1000.0, 0.0005, 1.0));
        x.extend(tone(40.0, 0.3, 1.0)); // 低い唸り（帯域の外）
        x.extend(tone(1000.0, 0.0005, 1.0));
        assert!(s.push(&x).is_empty());
    }
}
