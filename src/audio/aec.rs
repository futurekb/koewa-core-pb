//! 回り込みの除去（AEC）。鳴らした音（参照）を手がかりに、マイクに入った AI 自身の声を引く。koewa-suite には無い（koewa-core 独自）。
//! - 除去は speexdsp（vendor/speexdsp、BSD）のエコー除去（MDF）と、残った回り込みの抑制（preprocess）。
//!   preprocess のノイズの抑制は 0 dB にして雑音には手を付けない（区切り器の雑音の基準を変えないため）。
//!   preprocess は、ノイズの抑制を入れていないと回り込みの抑制も掛けないので、抑制を入れたうえで量を 0 にしている。
//! - Bluetooth のスピーカーは遅延が大きい（往復 359 ms を測った。デバイスの報告は 10 ms）。
//!   参照とマイクの波形の相関（GCC-PHAT、8 kHz に落として）で遅延を推定し、参照をそのぶん遅らせてから渡す。推定できるまでは何もしない。
//!   参照に音がある時間で 30 秒ごとに推定し直し、大きくずれたら合わせ直す。
//! - マイクとスピーカーは別のクロックで、少しずつずれる（合成の音で 50 ppm のとき、追わないと除去が 48 dB から 15 dB に落ちた）。
//!   学んだフィルタのピーク（直接届く音の位置）が動く速さから推定し、参照を小数の位置で読む（窓付き sinc の補間）速さで打ち消す。
//! - 16 kHz・10 ms のフレームで処理する。足す遅延は、フレームが溜まるまでの最大 10 ms と処理時間。
//!   参照が遅れて届くときは HOLD_SEC（100 ms）まで待ち、それでも来なければ・マイクか参照の音が欠けたら、推定し直すまで何もせず通す。
//!
//! 時刻は、マイクと参照それぞれの「数え始めてからのサンプル数」で揃える。両方を同じころに数え始める（Player::start_reference）。

use super::resample::StreamResampler;
use anyhow::{Result, bail};
use crossbeam_channel::Receiver;
use realfft::{ComplexToReal, RealFftPlanner, RealToComplex};
use std::collections::VecDeque;
use std::ffi::{c_int, c_void};
use std::ptr::NonNull;
use std::sync::Arc;
use std::time::{Duration, Instant};

/// 処理するレート（文字起こしと同じ）
pub const AEC_SAMPLE_RATE: u32 = 16_000;
/// 1 フレームのサンプル数（10 ms）
pub const FRAME: usize = 160;
/// エコー除去のフィルタの長さ（遅延を合わせたあとの、反響の尾の長さ）
const FILTER_SEC: f64 = 0.3;
/// 推定した遅延から、これだけ短く参照を遅らせる（推定の誤差とクロックのずれの余裕）
const DELAY_MARGIN_SEC: f64 = 0.05;
/// 遅延を合わせ直す、推定のずれ
const REALIGN_SEC: f64 = 0.04;
/// 参照が届くのをこれだけ待つ（超えたら、届いていない分を無音として処理する）
const HOLD_SEC: f64 = 0.1;
/// 参照を残しておく上限（マイクが読まれないときに溜まりすぎないように）
const MAX_REFERENCE_SEC: f64 = 10.0;
/// 参照を小数の位置で読むときの補間の片側のタップ数
const INTERP_HALF: usize = 8;

/// 参照に音があるかを見る区切り（10 ms）
const ENV_LEN: usize = 160;
/// 参照の区切りの RMS がこれ以上なら「音がある」（dBFS）
const ACTIVE_DB: f32 = -45.0;

// 遅延の推定（8 kHz に落として行う）
/// 推定のために落とす割合（16 kHz → 8 kHz）
const EST_DECIMATE: usize = 2;
/// 推定に使うマイクの長さ（8 kHz のサンプル数。1 秒）
const EST_WINDOW: usize = 8_000;
/// 探す遅延の上限（8 kHz のサンプル数。800 ms）
const MAX_LAG: usize = 6_400;
/// 参照がマイクより遅れて届いてよい長さ（8 kHz のサンプル数。100 ms）。
/// 参照は出力のコールバックごとにまとめて届くので、マイクの末尾まで揃うのを待つと推定できないことがある（Soundcore 3 で、いつも 10〜50 ms 遅れた）。
/// そのときは、両方が揃っているところまでで推定する
const MAX_REFERENCE_LAG: usize = 800;
/// 参照がマイクより先に届いてよい長さ（8 kHz のサンプル数。3 秒。参照はデバイスに渡した時点で届くので、鳴るまでのぶん先に来る）
const MAX_REFERENCE_LEAD: usize = 24_000;
/// 推定の FFT の長さ（EST_WINDOW + MAX_LAG 以上の 2 のべき）
const EST_FFT_LEN: usize = 16_384;
/// PHAT の重みの分母に足す量（スペクトルの平均の大きさに対する割合。音の無い帯域を持ち上げすぎないため）
const PHAT_EPS: f32 = 1e-3;
/// 鋭さを測るとき、ピークのまわりのこれだけ（8 kHz のサンプル数。2 ms）は除く
const PEAK_EXCLUDE: usize = 16;
/// 相関のピークの鋭さがこれより低ければ採らない（合成の音で、関係の無い話し声どうしは最大 6.1、回り込みに同じ大きさの話し声が重なっても最小 22.5）
const MIN_SHARPNESS: f32 = 10.0;
/// 推定に使う窓のうち、参照に音がある割合の下限（EST_ACTIVITY_BLOCK ごとに見る）
const MIN_ACTIVE_FRAC: f32 = 0.5;
/// 参照に音があるかを見る区切り（8 kHz のサンプル数。10 ms）
const EST_ACTIVITY_BLOCK: usize = 80;
/// 推定を試す間隔（マイクのサンプル数、16 kHz。100 ms）
const TRY_EVERY: u64 = 1_600;
/// 推定し直す間隔（参照に音がある 10 ms の区切りの数。30 秒）
const REESTIMATE_ACTIVE: u64 = 3000;
/// 処理時間を残す上限（フレームの数。約 11 分）
const MAX_TIMINGS: usize = 65_536;

/// i16 との変換
const I16_SCALE: f32 = 32_767.0;

// speexdsp の ctl の番号（include/speex/speex_echo.h・speex_preprocess.h）
const SPEEX_ECHO_SET_SAMPLING_RATE: c_int = 24;
const SPEEX_ECHO_GET_IMPULSE_RESPONSE_SIZE: c_int = 27;
const SPEEX_ECHO_GET_IMPULSE_RESPONSE: c_int = 29;
const SPEEX_PREPROCESS_SET_DENOISE: c_int = 0;
const SPEEX_PREPROCESS_SET_AGC: c_int = 2;
const SPEEX_PREPROCESS_SET_DEREVERB: c_int = 8;
const SPEEX_PREPROCESS_SET_NOISE_SUPPRESS: c_int = 18;
const SPEEX_PREPROCESS_SET_ECHO_STATE: c_int = 24;

#[repr(C)]
struct SpeexEchoState {
    _private: [u8; 0],
}

#[repr(C)]
struct SpeexPreprocessState {
    _private: [u8; 0],
}

// 宣言は vendor/speexdsp/include/speex の speex_echo.h・speex_preprocess.h と同じ（spx_int16_t = i16、spx_int32_t = i32）
unsafe extern "C" {
    fn speex_echo_state_init(frame_size: c_int, filter_length: c_int) -> *mut SpeexEchoState;
    fn speex_echo_state_destroy(st: *mut SpeexEchoState);
    fn speex_echo_cancellation(st: *mut SpeexEchoState, rec: *const i16, play: *const i16, out: *mut i16);
    fn speex_echo_state_reset(st: *mut SpeexEchoState);
    fn speex_echo_ctl(st: *mut SpeexEchoState, request: c_int, ptr: *mut c_void) -> c_int;
    fn speex_preprocess_state_init(frame_size: c_int, sampling_rate: c_int) -> *mut SpeexPreprocessState;
    fn speex_preprocess_state_destroy(st: *mut SpeexPreprocessState);
    fn speex_preprocess_run(st: *mut SpeexPreprocessState, x: *mut i16) -> c_int;
    fn speex_preprocess_ctl(st: *mut SpeexPreprocessState, request: c_int, ptr: *mut c_void) -> c_int;
}

/// speexdsp のエコー除去と、残った回り込みの抑制。1 回に FRAME サンプルずつ。
pub struct EchoCanceller {
    echo: NonNull<SpeexEchoState>,
    pre: NonNull<SpeexPreprocessState>,
    rec: [i16; FRAME],
    play: [i16; FRAME],
    out: [i16; FRAME],
    ir: Vec<i32>,
}

impl EchoCanceller {
    pub fn new() -> Result<Self> {
        let filter = (FILTER_SEC * AEC_SAMPLE_RATE as f64).round() as c_int;
        // SAFETY: 引数は正の整数。返った状態は Drop で一度だけ捨てる
        let echo = NonNull::new(unsafe { speex_echo_state_init(FRAME as c_int, filter) });
        let Some(echo) = echo else { bail!("speexdsp のエコー除去を作れない") };
        // 先に echo を持たせ、以降で失敗しても Drop で捨てる
        let pre = NonNull::new(unsafe { speex_preprocess_state_init(FRAME as c_int, AEC_SAMPLE_RATE as c_int) });
        let Some(pre) = pre else {
            // SAFETY: init が返した状態を一度だけ捨てる
            unsafe { speex_echo_state_destroy(echo.as_ptr()) };
            bail!("speexdsp の前処理を作れない");
        };
        let me = Self { echo, pre, rec: [0; FRAME], play: [0; FRAME], out: [0; FRAME], ir: Vec::new() };
        let mut rate = AEC_SAMPLE_RATE as i32;
        // SAFETY: ctl は i32 を読む（SET_* はポインタの先の値を読むだけ）。ECHO_STATE はポインタそのものを持つ（echo は pre より長く生きる: Drop で pre を先に捨てる）
        // ctl は失敗すると 0 以外を返す。me を作ってあるので、bail しても Drop で捨てる
        if unsafe { speex_echo_ctl(echo.as_ptr(), SPEEX_ECHO_SET_SAMPLING_RATE, (&raw mut rate).cast()) } != 0 {
            bail!("speexdsp のエコー除去にレートを設定できない");
        }
        for (req, v) in [
            (SPEEX_PREPROCESS_SET_DENOISE, 1),
            (SPEEX_PREPROCESS_SET_NOISE_SUPPRESS, 0),
            (SPEEX_PREPROCESS_SET_AGC, 0),
            (SPEEX_PREPROCESS_SET_DEREVERB, 0),
        ] {
            let mut v: i32 = v;
            if unsafe { speex_preprocess_ctl(pre.as_ptr(), req, (&raw mut v).cast()) } != 0 {
                bail!("speexdsp の前処理を設定できない（{req}）");
            }
        }
        if unsafe { speex_preprocess_ctl(pre.as_ptr(), SPEEX_PREPROCESS_SET_ECHO_STATE, echo.as_ptr().cast()) } != 0 {
            bail!("speexdsp の前処理にエコー除去をつなげない");
        }
        Ok(me)
    }

    /// rec（マイク）から play（同じ時刻に合わせた参照）の回り込みを引いて out に書く。どれも FRAME サンプル。
    pub fn process(&mut self, rec: &[f32], play: &[f32], out: &mut [f32]) {
        assert!(rec.len() == FRAME && play.len() == FRAME && out.len() == FRAME, "1 フレームずつ渡す");
        for (d, s) in self.rec.iter_mut().zip(rec) {
            *d = to_i16(*s);
        }
        for (d, s) in self.play.iter_mut().zip(play) {
            *d = to_i16(*s);
        }
        // SAFETY: 3 つとも FRAME サンプルの配列。状態は new で作ったもの
        unsafe {
            speex_echo_cancellation(self.echo.as_ptr(), self.rec.as_ptr(), self.play.as_ptr(), self.out.as_mut_ptr());
            speex_preprocess_run(self.pre.as_ptr(), self.out.as_mut_ptr());
        }
        for (d, s) in out.iter_mut().zip(&self.out) {
            *d = f32::from(*s) / I16_SCALE;
        }
    }

    /// 学んだフィルタのピーク（直接届く音の位置。サンプル数、放物線で小数まで）。はっきりしなければ None
    fn peak(&mut self) -> Option<f64> {
        let mut size: i32 = 0;
        // SAFETY: SIZE は i32 を 1 つ書く。本体は size 個の i32 を書く
        if unsafe { speex_echo_ctl(self.echo.as_ptr(), SPEEX_ECHO_GET_IMPULSE_RESPONSE_SIZE, (&raw mut size).cast()) } != 0 {
            tracing::warn!("speexdsp のフィルタの長さを読めない");
            return None;
        }
        self.ir.resize(usize::try_from(size).ok()?, 0);
        if self.ir.len() < 3 {
            return None;
        }
        // SAFETY: ir は SIZE が返した数の i32（GET_IMPULSE_RESPONSE はちょうどその数を書く）
        if unsafe { speex_echo_ctl(self.echo.as_ptr(), SPEEX_ECHO_GET_IMPULSE_RESPONSE, self.ir.as_mut_ptr().cast()) } != 0 {
            tracing::warn!("speexdsp のフィルタを読めない");
            return None;
        }
        let mag: Vec<f64> = self.ir.iter().map(|&v| f64::from(v).abs()).collect();
        let total: f64 = mag.iter().map(|v| v * v).sum();
        let (k, &top) = mag.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1))?;
        if total <= 0.0 || top * top / total < PEAK_MIN_SHARE || k == 0 || k + 1 >= mag.len() {
            return None;
        }
        let (a, b, c) = (mag[k - 1], top, mag[k + 1]);
        let den = a - 2.0 * b + c;
        let off = if den.abs() > f64::EPSILON { 0.5 * (a - c) / den } else { 0.0 };
        Some(k as f64 + off.clamp(-0.5, 0.5))
    }

    /// 学んだ回り込みを忘れる（遅延を合わせ直したとき）
    pub fn reset(&mut self) {
        // SAFETY: new で作った状態
        unsafe { speex_echo_state_reset(self.echo.as_ptr()) };
    }
}

impl Drop for EchoCanceller {
    fn drop(&mut self) {
        // SAFETY: new で作った状態を一度だけ捨てる。pre は echo を指しているので先に捨てる
        unsafe {
            speex_preprocess_state_destroy(self.pre.as_ptr());
            speex_echo_state_destroy(self.echo.as_ptr());
        }
    }
}

fn to_i16(x: f32) -> i16 {
    (x.clamp(-1.0, 1.0) * I16_SCALE).round() as i16
}

/// 参照の 10 ms ごとの RMS（音がある区切りを数えるため）
struct Activity {
    acc: f64,
    n: usize,
}

impl Activity {
    /// 足して、できた区切りのうち音があったものの数を返す
    fn push(&mut self, x: &[f32]) -> u64 {
        let mut active_frames = 0;
        for &s in x {
            self.acc += f64::from(s) * f64::from(s);
            self.n += 1;
            if self.n == ENV_LEN {
                if active((self.acc / ENV_LEN as f64).sqrt() as f32) {
                    active_frames += 1;
                }
                self.acc = 0.0;
                self.n = 0;
            }
        }
        active_frames
    }
}

/// 推定用に 2 つずつ平均して 8 kHz にした音。先頭のサンプルの番号（数え始めからの、8 kHz での数）を持つ
struct Decimated {
    carry: Option<f32>,
    buf: VecDeque<f32>,
    start: u64,
    cap: usize,
}

impl Decimated {
    fn new(cap: usize) -> Self {
        Self { carry: None, buf: VecDeque::new(), start: 0, cap }
    }

    fn push(&mut self, x: &[f32]) {
        for &s in x {
            match self.carry.take() {
                None => self.carry = Some(s),
                Some(c) => {
                    self.buf.push_back(0.5 * (c + s));
                    if self.buf.len() > self.cap {
                        self.buf.pop_front();
                        self.start += 1;
                    }
                }
            }
        }
    }

    fn end(&self) -> u64 {
        self.start + self.buf.len() as u64
    }

    /// 番号 from から n 個（無いところは 0）
    fn slice(&self, from: u64, n: usize) -> Vec<f32> {
        (from..from + n as u64)
            .map(|i| i.checked_sub(self.start).and_then(|k| self.buf.get(k as usize)).copied().unwrap_or(0.0))
            .collect()
    }
}

/// 参照とマイクの波形の相関（GCC-PHAT）で、回り込みの遅延を推定する。
/// 包絡の相関は、関係の無い話し声どうしでも 0.9 近くになることがあり、見分けられなかった。
struct DelayEstimator {
    activity: Activity,
    reference: Decimated,
    mic: Decimated,
    fft: Arc<dyn RealToComplex<f32>>,
    ifft: Arc<dyn ComplexToReal<f32>>,
}

/// 推定の結果
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DelayEstimate {
    /// 遅延（サンプル数、16 kHz）
    pub samples: usize,
    /// 相関のピークの鋭さ（ピーク ÷ ほかの遅延の相関の RMS）
    pub sharpness: f32,
}

impl DelayEstimator {
    fn new() -> Self {
        let mut planner = RealFftPlanner::<f32>::new();
        Self {
            activity: Activity { acc: 0.0, n: 0 },
            reference: Decimated::new(EST_WINDOW + MAX_LAG + MAX_REFERENCE_LEAD),
            mic: Decimated::new(EST_WINDOW + MAX_REFERENCE_LAG),
            fft: planner.plan_fft_forward(EST_FFT_LEN),
            ifft: planner.plan_fft_inverse(EST_FFT_LEN),
        }
    }

    /// 参照に音がある区切りの数を返す
    fn push_reference(&mut self, x: &[f32]) -> u64 {
        self.reference.push(x);
        self.activity.push(x)
    }

    fn push_mic(&mut self, x: &[f32]) {
        self.mic.push(x);
    }

    /// 直近の窓で推定する。参照が足りない・音が少ない・ピークが鋭くないときは None
    fn estimate(&self) -> Option<DelayEstimate> {
        self.best_lag().filter(|e| e.sharpness >= MIN_SHARPNESS)
    }

    /// 直近の窓で、相関がいちばん高い遅延（鋭さは問わない）。参照が足りない・音が少ないときは None
    fn best_lag(&self) -> Option<DelayEstimate> {
        // 窓の終わり: マイクと参照の両方が届いているところまで
        let end = self.mic.end().min(self.reference.end());
        if self.mic.end() - end > MAX_REFERENCE_LAG as u64 {
            return None;
        }
        let first = end.checked_sub((EST_WINDOW + MAX_LAG) as u64)?;
        if self.mic.start > end - EST_WINDOW as u64 || self.reference.start > first {
            return None;
        }
        let refs = self.reference.slice(first, EST_WINDOW + MAX_LAG);
        let blocks = refs.chunks(EST_ACTIVITY_BLOCK);
        let n_blocks = blocks.len();
        let active_blocks = blocks.filter(|b| active((b.iter().map(|v| v * v).sum::<f32>() / b.len() as f32).sqrt())).count();
        if (active_blocks as f32) < MIN_ACTIVE_FRAC * n_blocks as f32 {
            return None;
        }
        // 参照は first から、マイクは first + MAX_LAG から置く。相関 r[k] は「マイク[t] と 参照[t - k]」（k = 0..=MAX_LAG）
        let mut a = vec![0.0f32; EST_FFT_LEN];
        a[..refs.len()].copy_from_slice(&refs);
        let mut b = vec![0.0f32; EST_FFT_LEN];
        b[MAX_LAG..MAX_LAG + EST_WINDOW].copy_from_slice(&self.mic.slice(end - EST_WINDOW as u64, EST_WINDOW));
        let mut fa = self.fft.make_output_vec();
        let mut fb = self.fft.make_output_vec();
        if let Err(e) = self.fft.process(&mut a, &mut fa).and_then(|()| self.fft.process(&mut b, &mut fb)) {
            tracing::warn!("回り込みの遅延の推定の FFT に失敗: {e}");
            return None;
        }
        let mut g: Vec<_> = fb.iter().zip(&fa).map(|(y, x)| y * x.conj()).collect();
        let mean = g.iter().map(|c| c.norm()).sum::<f32>() / g.len() as f32;
        for c in &mut g {
            *c /= c.norm() + PHAT_EPS * mean;
        }
        // 実数の逆変換では、両端の虚部を 0 にしておく
        if let Some(c) = g.first_mut() {
            c.im = 0.0;
        }
        if let Some(c) = g.last_mut() {
            c.im = 0.0;
        }
        let mut r = self.ifft.make_output_vec();
        if let Err(e) = self.ifft.process(&mut g, &mut r) {
            tracing::warn!("回り込みの遅延の推定の逆 FFT に失敗: {e}");
            return None;
        }
        let lags = &r[..=MAX_LAG];
        let (k, peak) = lags.iter().enumerate().map(|(k, v)| (k, v.abs())).max_by(|x, y| x.1.total_cmp(&y.1))?;
        let rest: Vec<f32> = lags.iter().enumerate().filter(|(j, _)| j.abs_diff(k) > PEAK_EXCLUDE).map(|(_, v)| *v).collect();
        let noise = (rest.iter().map(|v| v * v).sum::<f32>() / rest.len().max(1) as f32).sqrt();
        let sharpness = if noise > 0.0 { peak / noise } else { 0.0 };
        Some(DelayEstimate { samples: k * EST_DECIMATE, sharpness })
    }
}

fn active(rms: f32) -> bool {
    rms > 0.0 && 20.0 * rms.log10() >= ACTIVE_DB
}

/// マイクと参照（どちらも 16 kHz・モノラル・数え始めを揃えたもの）を受けて、回り込みを引いたマイクの音を返す
pub struct EchoPath {
    aec: EchoCanceller,
    est: DelayEstimator,
    reference: VecDeque<f32>,
    /// reference の先頭のサンプルの番号
    ref_start: u64,
    /// まだ処理していないマイクの音
    pending: Vec<f32>,
    /// pending の先頭のサンプルの番号
    mic_pos: u64,
    /// pending の先頭のサンプルに合わせる参照の位置（小数）。遅延を推定できるまで None で、何もせず通す
    read_pos: Option<f64>,
    /// 参照を読む速さのずれ（1 サンプルあたり）。マイクとスピーカーのクロックのずれを打ち消す
    skew: f64,
    drift: DriftTracker,
    last: Option<DelayEstimate>,
    /// 前に推定してから、参照に音があった区切りの数
    active_since: u64,
    timings: Vec<u32>,
    /// 受け取ったマイクのサンプルの数（推定を試す間隔を数える）
    mic_received: u64,
    /// 持ち越した数の合計・回数・最大（サンプル数）
    held: (u64, u64, u64),
}

/// クロックのずれの追い方: エコー除去のフィルタのピーク（直接届く音の位置）が動く速さを、参照を読む速さで打ち消す
#[derive(Default)]
struct DriftTracker {
    /// ピークを留めておく位置（合わせ直したあと、収束して最初に測った位置）
    target: Option<f64>,
    /// 前に測ったピークの位置と、そのときのマイクのサンプルの番号
    last: Option<(f64, u64)>,
    /// 前に測ってからのフレームの数
    frames: usize,
    /// 前に測ってから、参照に音があった区切りの数
    active: u64,
    /// 合わせ直してから、参照に音があった区切りの数
    since_reset: u64,
    /// 続けて捨てた測定の数
    rejected: u32,
}

impl DriftTracker {
    /// 測ったピーク（pos はそのときのマイクのサンプルの番号）から、読む速さのずれ skew を直して返す
    fn update(&mut self, skew: f64, peak: f64, pos: u64) -> f64 {
        let (Some(target), Some((last_peak, last_pos))) = (self.target, self.last) else {
            self.target = Some(peak);
            self.last = Some((peak, pos));
            return skew;
        };
        self.last = Some((peak, pos));
        // 相手の声が重なったときなどにピークが跳んだ測定は使わない（使うと読む速さが上限に張り付く）。
        // 何度も続くなら、ピークが本当に動いたとみなして、そこを新しい留め位置にする
        if (peak - last_peak).abs() > PEAK_JUMP_MAX || (peak - target).abs() > PEAK_TARGET_MAX {
            self.rejected += 1;
            if self.rejected >= PEAK_REJECT_RESET {
                self.target = Some(peak);
                self.rejected = 0;
            }
            return skew;
        }
        self.rejected = 0;
        let dt = pos.saturating_sub(last_pos).max(1) as f64;
        let rate = (peak - last_peak) / dt;
        let back = (peak - target) / (DRIFT_POSITION_TAU_SEC * AEC_SAMPLE_RATE as f64);
        (skew - DRIFT_GAIN * rate - back).clamp(-MAX_SKEW, MAX_SKEW)
    }
}

/// ずれを測る間隔（フレームの数。3 秒。短いとピークの位置の揺れで、読む速さが揺れる）
const DRIFT_EVERY_FRAMES: usize = 300;
/// その間に参照に音があった区切りがこれだけ無ければ測らない（半分）
const DRIFT_MIN_ACTIVE: u64 = 150;
/// 合わせ直してから、参照に音がある時間がこれだけ経つまでは測らない（フィルタが収束するまで。3 秒）
const DRIFT_CONVERGE_ACTIVE: u64 = 300;
/// フィルタのエネルギーのうち、ピークの割合がこれより小さければ測らない（はっきりしないため）
const PEAK_MIN_SHARE: f64 = 0.02;
/// 測った動く速さを、読む速さにどれだけ戻すか
const DRIFT_GAIN: f64 = 0.3;
/// ピークを元の位置へ戻す時定数
const DRIFT_POSITION_TAU_SEC: f64 = 10.0;
/// 読む速さのずれの上限（500 ppm）
const MAX_SKEW: f64 = 500e-6;
/// 前の測定からピークがこれ以上（サンプル数）動いたら、その測定は捨てる（3 秒で 500 ppm でも 24 サンプル。ふつうのずれなら 1 サンプル足らず）
const PEAK_JUMP_MAX: f64 = 4.0;
/// 留め位置からこれ以上（サンプル数）離れた測定も捨てる
const PEAK_TARGET_MAX: f64 = 8.0;
/// 捨てる測定がこれだけ続いたら、留め位置を今のピークにする
const PEAK_REJECT_RESET: u32 = 5;
/// ppm への換算
const PPM: f64 = 1e6;

impl EchoPath {
    pub fn new() -> Result<Self> {
        Ok(Self {
            aec: EchoCanceller::new()?,
            est: DelayEstimator::new(),
            reference: VecDeque::new(),
            ref_start: 0,
            pending: Vec::new(),
            mic_pos: 0,
            read_pos: None,
            skew: 0.0,
            drift: DriftTracker::default(),
            last: None,
            active_since: 0,
            timings: Vec::new(),
            mic_received: 0,
            held: (0, 0, 0),
        })
    }

    pub fn push_reference(&mut self, x: &[f32]) {
        let active = self.est.push_reference(x);
        self.active_since += active;
        self.drift.active += active;
        self.drift.since_reset += active;
        self.reference.extend(x);
        // 使い終わった（どの遅延でも、もう要らない）分と、溜まりすぎた分を捨てる
        let oldest = self.read_pos.map_or(self.mic_pos as f64, |r| r.min(self.mic_pos as f64));
        let keep_from = (oldest.max(0.0) as u64).saturating_sub((MAX_LAG * EST_DECIMATE + FRAME) as u64);
        let max_len = sec_to_samples(MAX_REFERENCE_SEC);
        while (self.ref_start < keep_from || self.reference.len() > max_len) && self.reference.pop_front().is_some() {
            self.ref_start += 1;
        }
    }

    /// マイクの音を受けて、処理できた分を返す（遅延が分かるまでは、そのまま全部返す）
    pub fn process(&mut self, mic: &[f32]) -> Vec<f32> {
        self.est.push_mic(mic);
        let before = self.mic_received;
        self.mic_received += mic.len() as u64;
        // TRY_EVERY をまたいだときだけ試す
        if before / TRY_EVERY != self.mic_received / TRY_EVERY {
            self.maybe_estimate();
        }
        self.pending.extend_from_slice(mic);
        if self.read_pos.is_none() {
            self.mic_pos += self.pending.len() as u64;
            return std::mem::take(&mut self.pending);
        }
        let mut out = Vec::with_capacity(self.pending.len());
        let mut done = 0;
        let mut play = [0.0f32; FRAME];
        let mut frame_out = [0.0f32; FRAME];
        let hold = sec_to_samples(HOLD_SEC);
        let ref_end = (self.ref_start + self.reference.len() as u64) as f64;
        while let Some(mut rp) = self.read_pos
            && self.pending.len() - done >= FRAME
        {
            let step = 1.0 + self.skew;
            // このフレームに要る参照（補間で INTERP_HALF 先まで）がまだ届いていなければ、少しだけ待つ。
            // 待ちきれなければ、参照が欠けたので揃え直す（無音の参照で進めると、あとで届いた参照とずれたままになる）
            if ref_end < rp + FRAME as f64 * step + INTERP_HALF as f64 {
                if self.pending.len() - done < hold {
                    break;
                }
                self.lose_lock("参照が届かない");
                break;
            }
            for p in play.iter_mut() {
                *p = self.reference_at(rp);
                rp += step;
            }
            let t = Instant::now();
            self.aec.process(&self.pending[done..done + FRAME], &play, &mut frame_out);
            if self.timings.len() < MAX_TIMINGS {
                self.timings.push(t.elapsed().as_micros().min(u128::from(u32::MAX)) as u32);
            }
            out.extend_from_slice(&frame_out);
            done += FRAME;
            self.read_pos = Some(rp);
            self.drift.frames += 1;
            if self.drift.frames >= DRIFT_EVERY_FRAMES {
                self.track_drift(self.mic_pos + done as u64);
            }
        }
        // 揃え直すことになったら、残りはそのまま通す
        if self.read_pos.is_none() {
            out.extend_from_slice(&self.pending[done..]);
            done = self.pending.len();
        }
        self.pending.drain(..done);
        let held = self.pending.len() as u64;
        self.held = (self.held.0 + held, self.held.1 + 1, self.held.2.max(held));
        self.mic_pos += done as u64;
        out
    }

    /// 参照の位置 x（小数）の値（窓付き sinc の補間。無いところは 0）
    fn reference_at(&self, x: f64) -> f32 {
        let start = self.ref_start as i64;
        sinc_at(|i| usize::try_from(i - start).ok().and_then(|j| self.reference.get(j)).copied().unwrap_or(0.0), x, INTERP_HALF)
    }

    /// フィルタのピークの動きから、参照を読む速さを直す。pos: いまのマイクのサンプルの番号
    fn track_drift(&mut self, pos: u64) {
        let active = std::mem::take(&mut self.drift.active);
        self.drift.frames = 0;
        if active < DRIFT_MIN_ACTIVE || self.drift.since_reset < DRIFT_CONVERGE_ACTIVE {
            return;
        }
        let Some(peak) = self.aec.peak() else { return };
        self.skew = self.drift.update(self.skew, peak, pos);
    }

    /// マイクと参照の対応が分からなくなった（どちらかが欠けた）。推定し直すまで、何もせず通す
    pub fn lose_lock(&mut self, why: &str) {
        if self.read_pos.take().is_some() {
            tracing::info!("回り込みの除去: {why}ので、遅延を推定し直す");
        }
        self.drift = DriftTracker::default();
    }

    fn maybe_estimate(&mut self) {
        let due = self.read_pos.is_none() || self.active_since >= REESTIMATE_ACTIVE;
        if !due {
            return;
        }
        let Some(e) = self.est.estimate() else { return };
        self.active_since = 0;
        let target = e.samples.saturating_sub(sec_to_samples(DELAY_MARGIN_SEC)) as f64;
        let now = self.mic_pos as f64;
        let moved = self.read_pos.is_none_or(|r| ((now - r) - target).abs() >= sec_to_samples(REALIGN_SEC) as f64);
        if moved {
            tracing::info!(
                "回り込みの遅延: {} ms（鋭さ {:.1}）{}",
                e.samples * 1000 / AEC_SAMPLE_RATE as usize,
                e.sharpness,
                if self.read_pos.is_some() { "。合わせ直した" } else { "" }
            );
            self.read_pos = Some(now - target);
            self.aec.reset();
            // クロックのずれ（skew）は持ち越す
            self.drift = DriftTracker::default();
        }
        self.last = Some(e);
    }

    /// 最後に推定した遅延
    pub fn estimate(&self) -> Option<DelayEstimate> {
        self.last
    }

    /// いま打ち消しているクロックのずれ（ppm）
    pub fn skew_ppm(&self) -> f64 {
        self.skew * PPM
    }

    /// 処理せずに持ち越したマイクの音（除去が足す遅延）の平均と最大（ms）。除去を始めてからの process の回ごと
    pub fn held_ms(&self) -> Option<(f64, f64)> {
        let (sum, n, max) = self.held;
        (n > 0).then(|| (sum as f64 / n as f64 * 1000.0 / AEC_SAMPLE_RATE as f64, max as f64 * 1000.0 / AEC_SAMPLE_RATE as f64))
    }

    /// 1 フレームの処理時間の平均と 95 パーセンタイル（ms）と、フレームの数
    pub fn timing(&self) -> Option<(f64, f64, usize)> {
        if self.timings.is_empty() {
            return None;
        }
        let mut t = self.timings.clone();
        t.sort_unstable();
        let mean = t.iter().map(|&v| f64::from(v)).sum::<f64>() / t.len() as f64 / 1000.0;
        let p95 = f64::from(t[(t.len() * 95 / 100).min(t.len() - 1)]) / 1000.0;
        Some((mean, p95, t.len()))
    }
}

/// 位置 x（小数）の値を、窓（Blackman）付きの sinc で補間する。half: 片側のタップ数。get(i): i 番目のサンプル
fn sinc_at(get: impl Fn(i64) -> f32, x: f64, half: usize) -> f32 {
    let base = x.floor();
    let frac = x - base;
    let base = base as i64;
    let h = half as i64;
    let mut acc = 0.0f64;
    for k in (1 - h)..=h {
        let d = k as f64 - frac;
        let s = if d.abs() < 1e-9 { 1.0 } else { (std::f64::consts::PI * d).sin() / (std::f64::consts::PI * d) };
        let w = {
            let u = (d + half as f64) / (2.0 * half as f64);
            if (0.0..=1.0).contains(&u) {
                let a = 2.0 * std::f64::consts::PI * u;
                0.42 - 0.5 * a.cos() + 0.08 * (2.0 * a).cos()
            } else {
                0.0
            }
        };
        acc += f64::from(get(base + k)) * s * w;
    }
    acc as f32
}

fn sec_to_samples(sec: f64) -> usize {
    (sec * AEC_SAMPLE_RATE as f64).round() as usize
}

/// Player が送る参照（デバイスのレート）を 16 kHz にして EchoPath に渡し、マイクの音から回り込みを引く
pub struct EchoFilter {
    path: EchoPath,
    rx: Receiver<Vec<f32>>,
    resampler: StreamResampler,
    buf: Vec<f32>,
    /// 前に見た、捨てたかたまりの数（マイクと参照の合計）
    dropped: u64,
}

impl EchoFilter {
    /// rx: Player::start_reference の受け口。device_rate: スピーカーのレート
    pub fn new(rx: Receiver<Vec<f32>>, device_rate: u32) -> Result<Self> {
        Ok(Self { path: EchoPath::new()?, rx, resampler: StreamResampler::new(device_rate, AEC_SAMPLE_RATE)?, buf: Vec::new(), dropped: 0 })
    }

    /// 届いている参照を先に取り込んでから、mic（16 kHz）を処理する。
    /// dropped: マイク（MicStream::dropped_chunks）と参照（Player::dropped_reference）の、捨てたかたまりの数の合計。
    /// 増えていたらサンプル数の対応が崩れたので、推定し直す
    pub fn process(&mut self, mic: &[f32], dropped: u64) -> Result<Vec<f32>> {
        while let Ok(chunk) = self.rx.try_recv() {
            self.buf.clear();
            self.resampler.push(&chunk, &mut self.buf)?;
            self.path.push_reference(&self.buf);
        }
        if dropped != self.dropped {
            self.dropped = dropped;
            self.path.lose_lock("マイクか参照の音が欠けた");
        }
        Ok(self.path.process(mic))
    }

    pub fn path(&self) -> &EchoPath {
        &self.path
    }
}

/// 推定した遅延を、表示用に
pub fn delay_of(e: &DelayEstimate) -> Duration {
    Duration::from_secs_f64(e.samples as f64 / AEC_SAMPLE_RATE as f64)
}

#[cfg(test)]
mod tests {
    use super::*;

    const RATE: f64 = AEC_SAMPLE_RATE as f64;

    /// 決まった並びの乱数（xorshift）
    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> f32 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            (self.0 >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0
        }
    }

    /// 話し声に近い音: 帯域を絞った雑音を、120〜300 ms の音節と 60〜200 ms の切れ目で区切る
    fn speechlike(sec: f64, seed: u64) -> Vec<f32> {
        let mut rng = Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1);
        let n = (sec * RATE) as usize;
        let (mut lp, mut hp_prev, mut hp) = (0.0f32, 0.0f32, 0.0f32);
        let mut out = Vec::with_capacity(n);
        let mut left = 0usize;
        let mut on = false;
        let mut amp = 0.0f32;
        while out.len() < n {
            if left == 0 {
                on = !on;
                let ms = if on { 120.0 + 180.0 * rng.next().abs() } else { 60.0 + 140.0 * rng.next().abs() };
                left = (f64::from(ms) / 1000.0 * RATE) as usize;
                amp = if on { 0.15 + 0.15 * rng.next().abs() } else { 0.0 };
            }
            left -= 1;
            let w = rng.next();
            lp += 0.3 * (w - lp); // 低域通過
            hp = 0.95 * (hp + lp - hp_prev); // 高域通過
            hp_prev = lp;
            out.push(hp * amp * 3.0);
        }
        out
    }

    /// x を delay だけ遅らせて gain を掛け、短い反響を足し、ppm だけクロックをずらす
    fn echo_of(x: &[f32], delay_sec: f64, gain: f32, ppm: f64) -> Vec<f32> {
        let d = delay_sec * RATE;
        let refl = 0.005 * RATE;
        // 本物のクロックのずれに近づけるため、精度の高い補間（片側 32 タップ）で作る
        let at = |t: f64| -> f32 { sinc_at(|i| usize::try_from(i).ok().and_then(|i| x.get(i)).copied().unwrap_or(0.0), t, 32) };
        (0..x.len())
            .map(|n| {
                let t = n as f64 * (1.0 + ppm * 1e-6) - d;
                gain * at(t) + 0.3 * gain * at(t - refl)
            })
            .collect()
    }

    fn energy(x: &[f32]) -> f64 {
        x.iter().map(|&v| f64::from(v) * f64::from(v)).sum::<f64>()
    }

    /// 参照とマイクを、別々の大きさのかたまりで流す（参照は少し先に届く）
    fn run(path: &mut EchoPath, reference: &[f32], mic: &[f32]) -> Vec<f32> {
        run_with(path, reference, mic, 441, 800)
    }

    /// 参照を ref_chunk ずつ、マイクより lead だけ先まで（負なら、それだけ遅れて）流す
    fn run_with(path: &mut EchoPath, reference: &[f32], mic: &[f32], ref_chunk: usize, lead: isize) -> Vec<f32> {
        let mic_chunk = 320;
        let mut out = Vec::new();
        let mut r = 0;
        let mut m = 0;
        while m < mic.len() {
            while r < reference.len() && (r as isize) < m as isize + lead {
                let e = (r + ref_chunk).min(reference.len());
                path.push_reference(&reference[r..e]);
                r = e;
            }
            let e = (m + mic_chunk).min(mic.len());
            out.extend(path.process(&mic[m..e]));
            m = e;
        }
        out
    }

    #[test]
    fn silence_in_silence_out() {
        let mut aec = EchoCanceller::new().unwrap();
        let mut out = [1.0f32; FRAME];
        for _ in 0..50 {
            aec.process(&[0.0; FRAME], &[0.0; FRAME], &mut out);
            assert!(out.iter().all(|&v| v == 0.0));
        }
        aec.reset();
    }

    /// Bluetooth の遅延（359 ms）とクロックのずれ（ppm）をかけた回り込みを流し、推定した遅延・ずれと、収束後の減衰（dB）を返す
    fn bluetooth_echo(sec: f64, ppm: f64) -> (f64, f64, f64) {
        let delay = 0.359;
        let reference = speechlike(sec, 7);
        let mut rng = Rng(99);
        let mic: Vec<f32> = echo_of(&reference, delay, 0.5, ppm).iter().map(|v| v + 0.0005 * rng.next()).collect();
        let mut path = EchoPath::new().unwrap();
        let out = run(&mut path, &reference, &mic);
        let e = path.estimate().expect("遅延を推定できる");
        let ms = delay_of(&e).as_secs_f64() * 1000.0;
        assert!((ms - delay * 1000.0).abs() <= 10.0, "推定 {ms} ms・鋭さ {}", e.sharpness);
        // 出力は入力より最大 HOLD 分だけ短い（残りは次に持ち越す）
        assert!(out.len() <= mic.len() && mic.len() - out.len() < sec_to_samples(HOLD_SEC) + FRAME);
        // 収束後（最後の 8 秒）の減衰
        let tail = (8.0 * RATE) as usize;
        let (m, o) = (&mic[out.len() - tail..out.len()], &out[out.len() - tail..]);
        let erle = 10.0 * (energy(m) / energy(o).max(1e-12)).log10();
        let (mean, p95, n) = path.timing().unwrap();
        eprintln!(
            "{ppm} ppm: ERLE {erle:.1} dB・遅延 {ms:.0} ms（鋭さ {:.1}）・ずれ {:.1} ppm・処理 平均 {mean:.3} ms・p95 {p95:.3} ms（{n} フレーム）",
            e.sharpness,
            path.skew_ppm()
        );
        (ms, path.skew_ppm(), erle)
    }

    #[test]
    fn removes_bluetooth_echo_without_drift() {
        let (_, _, erle) = bluetooth_echo(20.0, 0.0);
        assert!(erle >= 40.0, "ERLE {erle:.1} dB");
    }

    #[test]
    fn follows_clock_drift() {
        // 追わないと 50 ppm で 15 dB まで落ちた（追うと 23〜28 dB）
        let (_, skew, erle) = bluetooth_echo(40.0, 50.0);
        assert!((skew - 50.0).abs() <= 15.0, "ずれ {skew:.1} ppm");
        assert!(erle >= 20.0, "ERLE {erle:.1} dB");
    }

    #[test]
    fn estimates_when_reference_trails_the_mic() {
        // Soundcore 3 では、参照がコールバックごと（約 50 ms）にまとめて届き、マイクの末尾より 10〜50 ms 遅れていた
        let reference = speechlike(8.0, 13);
        let mic = echo_of(&reference, 0.359, 0.5, 0.0);
        let mut path = EchoPath::new().unwrap();
        run_with(&mut path, &reference, &mic, 800, -800);
        let e = path.estimate().expect("参照が遅れて届いても、遅延を推定できる");
        assert!((delay_of(&e).as_secs_f64() - 0.359).abs() <= 0.01, "{e:?}");
    }

    #[test]
    fn uncorrelated_mic_is_passed_through() {
        let reference = speechlike(6.0, 3);
        let mic = speechlike(6.0, 11);
        let mut path = EchoPath::new().unwrap();
        let out = run(&mut path, &reference, &mic);
        assert!(path.estimate().is_none(), "{:?}", path.estimate());
        assert_eq!(out, mic);
    }

    #[test]
    fn missing_reference_unlocks_and_passes_through() {
        // 遅延が分かったあと参照が止まったら、HOLD を待ってから揃え直しにし、マイクの音はそのまま通す
        let reference = speechlike(5.0, 5);
        let mic = echo_of(&reference, 0.2, 0.5, 0.0);
        let mut path = EchoPath::new().unwrap();
        let out = run(&mut path, &reference, &mic);
        assert!(path.read_pos.is_some());
        let more = vec![0.01f32; 16_000];
        let out2: Vec<f32> = more.chunks(320).flat_map(|c| path.process(c)).collect();
        assert!(path.read_pos.is_none());
        assert_eq!(out.len() + out2.len(), mic.len() + more.len(), "入れた分だけ出る");
        assert!(out2.ends_with(&more[more.len() - 8_000..]), "揃え直しのあとは、そのまま通す");
    }

    #[test]
    fn dropped_chunks_restart_the_estimate() {
        let reference = speechlike(5.0, 5);
        let mic = echo_of(&reference, 0.2, 0.5, 0.0);
        let (tx, rx) = crossbeam_channel::unbounded();
        let mut f = EchoFilter::new(rx, AEC_SAMPLE_RATE).unwrap();
        for (r, m) in reference.chunks(320).zip(mic.chunks(320)) {
            tx.send(r.to_vec()).unwrap();
            f.process(m, 0).unwrap();
        }
        assert!(f.path.read_pos.is_some());
        // どちらかが 1 かたまり捨てたら、推定し直すまで通す
        let x = vec![0.0f32; 320];
        tx.send(x.clone()).unwrap();
        f.process(&x, 1).unwrap();
        assert!(f.path.read_pos.is_none());
    }

    #[test]
    fn drift_update_ignores_peak_jumps() {
        let step = 48_000; // 3 秒
        let mut d = DriftTracker::default();
        assert_eq!(d.update(0.0, 800.0, 0), 0.0, "最初の測定は留め位置にするだけ");
        // ピークが 3 秒で 0.15 サンプル遅れる（50 ppm 弱）と、読む速さを上げる
        let s = d.update(0.0, 800.15, step);
        assert!(s < 0.0 && s > -MAX_SKEW, "{s}");
        // 相手の声などでピークが跳んだ測定は使わない
        assert_eq!(d.update(s, 850.0, 2 * step), s);
        assert_eq!(d.update(s, 800.2, 3 * step), s, "跳んだ直後の戻りも、前の測定から跳んでいるので使わない");
        let s2 = d.update(s, 800.25, 4 * step);
        assert_ne!(s2, s, "落ち着いたらまた使う");
        // 跳んだ先に居続けたら、そこを新しい留め位置にする
        let mut t = s2;
        for k in 0..PEAK_REJECT_RESET as u64 {
            t = d.update(t, 900.0, (5 + k) * step);
        }
        assert_eq!(t, s2);
        assert_eq!(d.target, Some(900.0));
    }
}
