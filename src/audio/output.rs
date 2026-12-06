//! スピーカーへの出力。合成した音声（クリップ）を順に鳴らす。
//! - クリップはデバイスのレートに変換してから積む（変換は呼び出し側のスレッドで。コールバックは写すだけ）。
//! - 割り込みのために、いま鳴っているクリップの ID と再生済みのサンプル数を返せる。stop() で黙る（切れ目のクリックを避けるため、鳴っている音は FADE_SEC かけて絞ってから）。
//! - 回り込みの除去のために、デバイスに渡した音（参照）をチャネルで送れる（start_reference のあと。コールバックは try_send だけ）。
//!
//! cpal::Stream は作ったスレッドから動かせないので、Player もそのスレッドで使う。
//! 同じ USB 機器のマイクとスピーカーを使うとき、マイクを先に開くとスピーカーが開けないことがある（Windows・WASAPI で確認）。
//! 両方使うときは Player を先に開く。
//! 音量（Volume）は鳴らしている間も変えられる。ダッキングと同じく参照を取る前に掛けるので、回り込みの除去の基準とずれない。
//! 音量の上限（Compressor）: 鳴らす音の短い間の大きさが COMP_THRESHOLD_DB を超えたぶんを、その場で COMP_RATIO 分の 1 に抑える（Windows のラウドネス平均化に近い）。

use super::devices::{Direction, find};
use super::resample::resample;
use anyhow::{Result, bail};
use cpal::traits::{DeviceTrait, StreamTrait};
use cpal::{FromSample, SampleFormat, SizedSample};
use crossbeam_channel::{Receiver, Sender, TrySendError};
use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, TryLockError};
use std::time::Duration;

/// 参照のかたまりを溜めておける数（1 つ 10 ms ほど。数秒ぶん。マイクと同じ）
const REFERENCE_CAPACITY: usize = 512;
/// stop() で音を絞りきるまでの時間（秒）。急に 0 にするとクリックが出る。割り込みの遅れにならない程度に短く
const FADE_SEC: f64 = 0.015;
/// ダッキングで絞る先のゲイン（約 -15 dB。#94 手順 2）
const DUCK_GAIN: f32 = 0.178;
/// ダッキングの attack（秒）: 絞り始めてから絞り切るまで。割り込みの体感を速くするため短く
const DUCK_ATTACK_SEC: f64 = 0.030;
/// ダッキングの release（秒）: 割り込みにならなかったときに元へ戻し切るまで。咳・相づち程度では会話が揺れないよう長く
const DUCK_RELEASE_SEC: f64 = 0.300;
/// 音量の上限: これを超えた大きさ（短い間の RMS、dBFS）を抑える。文ごとに揃えた声（-18 dBFS）の強いところから効く
const COMP_THRESHOLD_DB: f32 = -20.0;
/// 音量の上限: しきい値を超えたぶんを何分の 1 にするか
const COMP_RATIO: f32 = 4.0;
/// 音量の上限: 平均の二乗がこれより小さければ 0 とみなす（-200 dBFS。非正規化数を避ける）
const COMP_MS_FLOOR: f32 = 1e-20;
/// 音量の上限: 大きさを測る長さ（秒。声の 1 周期より十分長く）
const COMP_RMS_SEC: f32 = 0.010;
/// 音量の上限: 大きくなったのを捉える速さ（秒）。短いほど急な大声を逃さないが、音がひずみやすい
const COMP_ATTACK_SEC: f32 = 0.010;
/// 音量の上限: 抑えたのを戻す速さ（秒）。短いと音量が揺れて聞こえる
const COMP_RELEASE_SEC: f32 = 0.250;

/// 音量の上限（1.0 = 合成したままの大きさ。上げると割れるので上げない）
pub const MAX_VOLUME: f32 = 1.0;

/// 音量（0.0〜MAX_VOLUME の振幅の倍率）。画面とコールバックで共有し、鳴らしている間も変えられる
#[derive(Debug, Clone)]
pub struct Volume(Arc<AtomicU32>);

impl Volume {
    pub fn new(v: f32) -> Self {
        Self(Arc::new(AtomicU32::new(clamp_volume(v).to_bits())))
    }

    pub fn set(&self, v: f32) {
        self.0.store(clamp_volume(v).to_bits(), Ordering::Relaxed);
    }

    pub fn get(&self) -> f32 {
        f32::from_bits(self.0.load(Ordering::Relaxed))
    }
}

impl Default for Volume {
    fn default() -> Self {
        Self::new(MAX_VOLUME)
    }
}

/// 範囲の外と NaN は丸める（NaN は上限に。黙ってしまうより気付きやすい）
fn clamp_volume(v: f32) -> f32 {
    if v.is_nan() { MAX_VOLUME } else { v.clamp(0.0, MAX_VOLUME) }
}

/// コールバックと共有するもの（キュー・終わったクリップの通知・遅延・参照の口・ダッキング中か・音量）
type Shared = (Arc<Mutex<Queue>>, Sender<u64>, Arc<AtomicU64>, ReferenceTap, Arc<AtomicBool>, Volume, Option<Compressor>);

/// コールバックから参照を送る口
#[derive(Clone)]
struct ReferenceTap {
    on: Arc<AtomicBool>,
    tx: Sender<Vec<f32>>,
    /// 受け取る側が遅れて捨てた数
    dropped: Arc<AtomicU64>,
}

struct Clip {
    id: u64,
    /// デバイスのレートのモノラル
    samples: Vec<f32>,
    pos: usize,
    /// stop() で絞っている最中（もう止めた音。鳴り終えても finished に知らせず、playing にも出さない）
    fading: bool,
}

#[derive(Default)]
struct Queue {
    clips: VecDeque<Clip>,
}

/// いま鳴っているクリップ
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Playing {
    pub id: u64,
    /// 再生済みのサンプル数（デバイスのレート）
    pub played: usize,
    pub len: usize,
}

pub struct Player {
    _stream: cpal::Stream,
    queue: Arc<Mutex<Queue>>,
    finished_rx: Receiver<u64>,
    /// デバイスが報告する出力の遅延（コールバックから鳴るまで、µs）。報告が無ければ 0
    latency_us: Arc<AtomicU64>,
    /// 鳴らした音（参照）を回り込みの除去に渡す口。start_reference で開く
    tap: ReferenceTap,
    /// ダッキング中か（コールバックが読む。Player::duck / unduck で切り替える）
    ducked: Arc<AtomicBool>,
    reference_rx: Receiver<Vec<f32>>,
    volume: Volume,
    pub device_name: String,
    pub device_rate: u32,
}

impl Player {
    /// name: デバイスの名前の一部（None なら既定）
    pub fn open(name: Option<&str>) -> Result<Self> {
        Self::open_with(name, Volume::default(), false)
    }

    /// open と同じ。音量は volume に従う（あとから volume.set で変えると、鳴っている音にも効く）。
    /// compress なら音量の上限（コンプレッサー）を掛ける
    pub fn open_with(name: Option<&str>, volume: Volume, compress: bool) -> Result<Self> {
        let device = find(Direction::Output, name)?;
        let device_name = device.name().unwrap_or_else(|_| "?".into());
        let cfg = device.default_output_config()?;
        let (rate, channels, format) = (cfg.sample_rate().0, cfg.channels() as usize, cfg.sample_format());
        if channels == 0 {
            bail!("スピーカー {device_name} のチャネル数が 0");
        }
        let config: cpal::StreamConfig = cfg.into();
        let queue = Arc::new(Mutex::new(Queue::default()));
        let (tx, finished_rx) = crossbeam_channel::unbounded();
        let latency_us = Arc::new(AtomicU64::new(0));
        let (reference_tx, reference_rx) = crossbeam_channel::bounded(REFERENCE_CAPACITY);
        let tap = ReferenceTap { on: Arc::new(AtomicBool::new(false)), tx: reference_tx, dropped: Arc::new(AtomicU64::new(0)) };
        let ducked = Arc::new(AtomicBool::new(false));
        let compressor = compress.then(|| Compressor::new(rate));
        let sh: Shared = (queue.clone(), tx, latency_us.clone(), tap.clone(), ducked.clone(), volume.clone(), compressor);
        let stream = match format {
            SampleFormat::F32 => build::<f32>(&device, &config, channels, rate, sh)?,
            SampleFormat::I16 => build::<i16>(&device, &config, channels, rate, sh)?,
            SampleFormat::U16 => build::<u16>(&device, &config, channels, rate, sh)?,
            SampleFormat::I32 => build::<i32>(&device, &config, channels, rate, sh)?,
            f => bail!("スピーカーの形式 {f:?} は未対応"),
        };
        stream.play()?;
        tracing::info!("スピーカー: {device_name}（{rate} Hz・{channels} ch・{format:?}）・音量の上限 {}", if compress { "入" } else { "切" });
        Ok(Self { _stream: stream, queue, finished_rx, latency_us, tap, ducked, reference_rx, volume, device_name, device_rate: rate })
    }

    /// 鳴らした音（デバイスのレートのモノラル。無音の回も含め、デバイスに渡した順）を、ここから送り始める。
    /// 回り込みの除去は、マイクとサンプル数で時刻を揃えるので、マイクを開いた直後に呼ぶ。
    pub fn start_reference(&self) -> Receiver<Vec<f32>> {
        // 前に開いていたときの残りを捨ててから数え始める
        while self.reference_rx.try_recv().is_ok() {}
        self.tap.on.store(true, Ordering::Release);
        self.reference_rx.clone()
    }

    /// 参照を送るのをやめる（回り込みの除去をやめたとき）
    pub fn stop_reference(&self) {
        self.tap.on.store(false, Ordering::Release);
    }

    /// 受け取る側が遅れて捨てた参照のかたまりの数
    pub fn dropped_reference(&self) -> u64 {
        self.tap.dropped.load(Ordering::Relaxed)
    }

    /// samples（rate の モノラル）を鳴らす順番の最後に積む
    pub fn enqueue(&self, id: u64, samples: &[f32], rate: u32) -> Result<()> {
        let samples = resample(samples, rate, self.device_rate)?;
        self.lock().clips.push_back(Clip { id, samples, pos: 0, fading: false });
        Ok(())
    }

    /// 積んである分を捨てて黙る。鳴っている分は FADE_SEC かけて絞ってから黙る。止める直前に鳴っていたクリップを返す。
    pub fn stop(&self) -> Option<Playing> {
        // ダッキングは解除する（絞ったまま次の返答が始まらないように。絞っている最中の音は FADE の方が速く終わる）
        self.ducked.store(false, Ordering::Release);
        stop_queue(&mut self.lock(), (self.device_rate as f64 * FADE_SEC).round() as usize)
    }

    /// 割り込み候補が出ている間だけ音量を絞る（ダッキング。#94 手順 2）。
    /// 絞る速さ（attack）と戻す速さ（release）はコールバック側の apply_gain が持つ。参照（回り込み除去用）も絞ったあとの音なので、AEC の基準とずれない
    /// 絞り始めたとき（前は絞っていなかったとき）true
    pub fn duck(&self) -> bool {
        !self.ducked.swap(true, Ordering::AcqRel)
    }

    /// ダッキングをやめて音量を戻す（割り込みにならず、数え直しになったとき）
    pub fn unduck(&self) {
        self.ducked.store(false, Ordering::Release);
    }

    /// いまの音量
    pub fn volume(&self) -> f32 {
        self.volume.get()
    }

    pub fn playing(&self) -> Option<Playing> {
        playing_of(&self.lock())
    }

    /// 積んである分をすべてデバイスに渡し終えたか（stop() で絞っている最中の音は、もう止めたので数えない）。
    /// 渡した時点で true になるので、実際に鳴り終わるのは reported_latency（とデバイスのバッファ）のぶん後。
    pub fn is_idle(&self) -> bool {
        self.lock().clips.iter().all(|c| c.fading)
    }

    /// デバイスが報告する出力の遅延（最後のコールバックの値）
    pub fn reported_latency(&self) -> Duration {
        Duration::from_micros(self.latency_us.load(Ordering::Relaxed))
    }

    /// 鳴らし終わったクリップの ID（溜まっている分）。is_idle と同じく、デバイスに渡し終えた時点で知らせる。
    pub fn finished(&self) -> Vec<u64> {
        self.finished_rx.try_iter().collect()
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, Queue> {
        // コールバックが panic しても続けられるよう、毒入りでも中身を使う
        self.queue.lock().unwrap_or_else(|e| e.into_inner())
    }
}

/// いま鳴っているクリップ（絞っている最中のものは、もう止めたので出さない）
fn playing_of(q: &Queue) -> Option<Playing> {
    q.clips.front().filter(|c| !c.fading).map(|c| Playing { id: c.id, played: c.pos, len: c.samples.len() })
}

/// stop() の中身。先頭が鳴り始めていれば fade サンプルで絞って残し（もう絞っている最中ならそのまま）、ほかは捨てる。
/// 鳴り始めていない先頭は、絞ると頭から大きな音が短く出るので、そのまま捨てる。
fn stop_queue(q: &mut Queue, fade: usize) -> Option<Playing> {
    let now = playing_of(q);
    let front = q.clips.pop_front();
    q.clips.clear();
    let kept = match front {
        Some(c) if c.fading => Some(c),
        Some(c) if c.pos > 0 => fade_out(c, fade),
        _ => None,
    };
    q.clips.extend(kept);
    now
}

/// c の残りを fade サンプルまでに切り、0 へ向けて直線で絞る。残りが無ければ None
fn fade_out(mut c: Clip, fade: usize) -> Option<Clip> {
    let end = (c.pos + fade).min(c.samples.len());
    let n = end.saturating_sub(c.pos);
    if n == 0 {
        return None;
    }
    c.samples.truncate(end);
    for (i, v) in c.samples[c.pos..].iter_mut().enumerate() {
        *v *= (n - 1 - i) as f32 / n as f32;
    }
    c.fading = true;
    Some(c)
}

/// out（フレーム × チャネル）を、積んであるクリップで埋める。足りない分は無音。鳴らし終えたクリップの ID を finished に送る。
fn fill(out: &mut [f32], channels: usize, q: &mut Queue, finished: &Sender<u64>) {
    for frame in out.chunks_mut(channels) {
        let v = loop {
            let Some(c) = q.clips.front_mut() else { break 0.0 };
            if c.pos < c.samples.len() {
                c.pos += 1;
                break c.samples[c.pos - 1];
            }
            let (id, fading) = (c.id, c.fading);
            q.clips.pop_front();
            // 受け取り側は Player が持つ無制限のチャネルなので、送れないことは無い
            if !fading {
                let _ = finished.send(id);
            }
        };
        frame.fill(v);
    }
    // 最後のサンプルでちょうど終わったクリップ（と、続く長さ 0 のクリップ）も、この回のうちに知らせる
    while let Some(c) = q.clips.front()
        && c.pos >= c.samples.len()
    {
        let (id, fading) = (c.id, c.fading);
        q.clips.pop_front();
        if !fading {
            let _ = finished.send(id);
        }
    }
}

/// buf（フレーム × チャネル）のゲインを current から target へ寄せながら掛ける。戻り値はこのかたまりの最後のゲイン。
/// 下げる（attack）は速く、戻す（release）はゆっくり。フレーム単位で寄せるので、チャネル間でゲインがずれることはない
fn apply_gain(buf: &mut [f32], channels: usize, current: f32, target: f32, rate: u32) -> f32 {
    if channels == 0 || rate == 0 {
        return current;
    }
    let sec = if target < current { DUCK_ATTACK_SEC } else { DUCK_RELEASE_SEC };
    let step = (1.0 / (sec * rate as f64)) as f32;
    let mut gain = current;
    for frame in buf.chunks_mut(channels) {
        if gain < target {
            gain = (gain + step).min(target);
        } else if gain > target {
            gain = (gain - step).max(target);
        }
        for v in frame.iter_mut() {
            *v *= gain;
        }
    }
    gain
}

/// 音量の上限（フィードフォワードのコンプレッサー）。1 ch 目で大きさを測り、どのチャネルにも同じゲインを掛ける。
/// 大きさは COMP_RMS_SEC の平均の二乗で測り、ゲインは下げるとき attack・戻すとき release の速さで動かす
#[derive(Debug, Clone)]
struct Compressor {
    /// 短い間の平均の二乗
    ms: f32,
    /// いま掛けているゲイン（倍率）
    gain: f32,
    rms_coef: f32,
    attack: f32,
    release: f32,
}

impl Compressor {
    fn new(rate: u32) -> Self {
        let coef = |sec: f32| (-1.0 / (sec * rate.max(1) as f32)).exp();
        Self { ms: 0.0, gain: 1.0, rms_coef: coef(COMP_RMS_SEC), attack: coef(COMP_ATTACK_SEC), release: coef(COMP_RELEASE_SEC) }
    }

    /// この大きさ（平均の二乗）で掛けたいゲイン（倍率）
    fn target(ms: f32) -> f32 {
        let over = 10.0 * ms.max(1e-12).log10() - COMP_THRESHOLD_DB;
        if over <= 0.0 { 1.0 } else { 10f32.powf(-over * (1.0 - 1.0 / COMP_RATIO) / 20.0) }
    }

    fn process(&mut self, buf: &mut [f32], channels: usize) {
        if channels == 0 {
            return;
        }
        for frame in buf.chunks_mut(channels) {
            self.ms = self.rms_coef * self.ms + (1.0 - self.rms_coef) * frame[0] * frame[0];
            // 無音が続くと非正規化数まで小さくなり、x86 では計算が遅くなるので 0 に落とす
            if self.ms < COMP_MS_FLOOR {
                self.ms = 0.0;
            }
            let t = Self::target(self.ms);
            let a = if t < self.gain { self.attack } else { self.release };
            self.gain = a * self.gain + (1.0 - a) * t;
            for v in frame.iter_mut() {
                *v *= self.gain;
            }
        }
    }
}

fn build<T>(
    device: &cpal::Device,
    config: &cpal::StreamConfig,
    channels: usize,
    rate: u32,
    (queue, finished, latency_us, tap, ducked, volume, mut compressor): Shared,
) -> Result<cpal::Stream>
where
    T: SizedSample + FromSample<f32>,
{
    let mut buf: Vec<f32> = Vec::new();
    let mut gain = volume.get();
    let stream = device.build_output_stream(
        config,
        move |data: &mut [T], info: &cpal::OutputCallbackInfo| {
            let ts = info.timestamp();
            if let Some(d) = ts.playback.duration_since(&ts.callback) {
                latency_us.store(d.as_micros() as u64, Ordering::Relaxed);
            }
            buf.resize(data.len(), 0.0);
            match queue.try_lock() {
                Ok(mut q) => fill(&mut buf, channels, &mut q, &finished),
                // 前のコールバックが panic していても中身を使い続ける（Player の lock と同じ）
                Err(TryLockError::Poisoned(p)) => fill(&mut buf, channels, &mut p.into_inner(), &finished),
                // enqueue/stop が持っている間は、この回だけ無音にする（待つと音が途切れる）
                Err(TryLockError::WouldBlock) => buf.fill(0.0),
            }
            // 音量の上限は合成した音そのものに掛ける（ダッキング・音量より前。音量を下げても上限の効き方が変わらないように）
            if let Some(c) = compressor.as_mut() {
                c.process(&mut buf, channels);
            }
            // ダッキングと音量のゲインは fill のあと・参照を取る前に掛ける（参照も実際に鳴る音と揃える）。
            // 音量を変えたときも apply_gain で寄せるので、急に変わってクリックが出ることはない
            let duck = if ducked.load(Ordering::Acquire) { DUCK_GAIN } else { 1.0 };
            let target = duck * volume.get();
            gain = apply_gain(&mut buf, channels, gain, target, rate);
            for (d, s) in data.iter_mut().zip(&buf) {
                *d = T::from_sample(*s);
            }
            // fill はどのチャネルにも同じ値を書くので、1 ch 目が鳴らしたモノラル
            if tap.on.load(Ordering::Acquire)
                && let Err(TrySendError::Full(_)) = tap.tx.try_send(buf.iter().step_by(channels).copied().collect())
            {
                tap.dropped.fetch_add(1, Ordering::Relaxed);
            }
        },
        |e| tracing::error!("スピーカーのストリームのエラー: {e}"),
        None,
    )?;
    Ok(stream)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fill_plays_clips_in_order_and_reports_finished() {
        let (tx, rx) = crossbeam_channel::bounded(8);
        let mut q = Queue::default();
        q.clips.push_back(Clip { id: 1, samples: vec![0.1, 0.2, 0.3], pos: 0, fading: false });
        q.clips.push_back(Clip { id: 2, samples: vec![0.5], pos: 0, fading: false });
        // 2 チャネル × 3 フレーム
        let mut out = vec![9.0; 6];
        fill(&mut out, 2, &mut q, &tx);
        assert_eq!(out, vec![0.1, 0.1, 0.2, 0.2, 0.3, 0.3]);
        assert_eq!(rx.try_iter().collect::<Vec<_>>(), vec![1]);
        let mut out = vec![9.0; 4];
        fill(&mut out, 2, &mut q, &tx);
        assert_eq!(out, vec![0.5, 0.5, 0.0, 0.0]);
        assert_eq!(rx.try_iter().collect::<Vec<_>>(), vec![2]);
        assert!(q.clips.is_empty());
    }

    #[test]
    fn fade_out_ramps_the_rest_down_and_stays_silent_in_reports() {
        let c = Clip { id: 7, samples: vec![1.0; 10], pos: 2, fading: false };
        let c = fade_out(c, 4).unwrap();
        // 鳴らした分はそのまま、残りは 4 サンプルで 0 まで
        assert_eq!(c.samples, vec![1.0, 1.0, 0.75, 0.5, 0.25, 0.0]);
        let mut q = Queue::default();
        q.clips.push_back(c);
        assert_eq!(playing_of(&q), None, "絞っている音はもう止めたもの");
        let (tx, rx) = crossbeam_channel::bounded(8);
        let mut out = vec![9.0; 6];
        fill(&mut out, 1, &mut q, &tx);
        assert_eq!(out, vec![0.75, 0.5, 0.25, 0.0, 0.0, 0.0]);
        assert!(q.clips.is_empty());
        assert!(rx.try_iter().next().is_none(), "止めた音は鳴り終えたと知らせない");
        // 鳴り終えていたら絞るものが無い
        assert!(fade_out(Clip { id: 1, samples: vec![1.0; 3], pos: 3, fading: false }, 4).is_none());
    }

    fn rms_db(x: &[f32]) -> f32 {
        10.0 * (x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32).log10()
    }

    fn tone(amplitude: f32, n: usize) -> Vec<f32> {
        (0..n).map(|i| amplitude * (i as f32 * 0.05).sin()).collect()
    }

    #[test]
    fn compressor_holds_loud_parts_down_and_leaves_quiet_parts() {
        let rate = 48_000;
        // -9 dBFS ほどの大声は、しきい値からの超過が 1/4 になる（最後の 0.5 秒で測る）
        let mut c = Compressor::new(rate);
        let mut loud = tone(0.5, rate as usize);
        c.process(&mut loud, 1);
        let got = rms_db(&loud[rate as usize / 2..]);
        let input = rms_db(&tone(0.5, rate as usize));
        let want = COMP_THRESHOLD_DB + (input - COMP_THRESHOLD_DB) / COMP_RATIO;
        assert!((got - want).abs() < 0.5, "got {got} want {want}");
        // しきい値より小さい音は変えない
        let mut c = Compressor::new(rate);
        let quiet = tone(0.05, rate as usize);
        let mut out = quiet.clone();
        c.process(&mut out, 1);
        assert!(out.iter().zip(&quiet).all(|(o, q)| (o - q).abs() < 1e-6));
    }

    #[test]
    fn compressor_applies_same_gain_to_every_channel() {
        let mut c = Compressor::new(48_000);
        let mut buf: Vec<f32> = tone(0.8, 2_000).into_iter().flat_map(|v| [v, v]).collect();
        c.process(&mut buf, 2);
        assert!(buf.chunks(2).all(|f| f[0] == f[1]));
    }

    #[test]
    fn volume_is_clamped_and_shared() {
        let v = Volume::new(2.0);
        assert_eq!(v.get(), MAX_VOLUME);
        let w = v.clone();
        w.set(0.25);
        assert_eq!(v.get(), 0.25);
        v.set(-1.0);
        assert_eq!(w.get(), 0.0);
        v.set(f32::NAN);
        assert_eq!(w.get(), MAX_VOLUME);
    }

    #[test]
    fn apply_gain_reaches_volume_times_duck() {
        let mut buf = vec![1.0; 48_000];
        let g = apply_gain(&mut buf, 1, 1.0, 0.5 * DUCK_GAIN, 48_000);
        assert_eq!(g, 0.5 * DUCK_GAIN);
        assert_eq!(*buf.last().unwrap(), 0.5 * DUCK_GAIN);
    }

    #[test]
    fn apply_gain_ducks_fast_and_releases_slowly() {
        // attack 30 ms: 10 ms 分ではまだ途中、40 ms 分で絞り切る（48 kHz）
        let mut buf = vec![1.0; 480];
        let g = apply_gain(&mut buf, 1, 1.0, DUCK_GAIN, 48_000);
        assert!(DUCK_GAIN < g && g < 1.0);
        assert!(buf.windows(2).all(|w| w[0] >= w[1]), "絞る間は単調に下がる");
        let mut buf = vec![1.0; 1_920];
        let g = apply_gain(&mut buf, 1, 1.0, DUCK_GAIN, 48_000);
        assert_eq!(g, DUCK_GAIN);
        assert_eq!(*buf.last().unwrap(), DUCK_GAIN);
        // release 300 ms: 40 ms 分では戻り切らない
        let mut buf = vec![1.0; 1_920];
        let g = apply_gain(&mut buf, 1, DUCK_GAIN, 1.0, 48_000);
        assert!(DUCK_GAIN < g && g < 0.5);
        // 2 ch でもフレームの中では同じゲイン（左右でずれない）
        let mut buf = vec![1.0; 4];
        apply_gain(&mut buf, 2, 1.0, DUCK_GAIN, 48_000);
        assert_eq!(buf[0], buf[1]);
        assert_eq!(buf[2], buf[3]);
        assert!(buf[2] < buf[0]);
    }

    #[test]
    fn stop_queue_keeps_only_the_faded_playing_clip() {
        let clip = |id, pos| Clip { id, samples: vec![1.0; 10], pos, fading: false };
        let mut q = Queue::default();
        q.clips.extend([clip(1, 3), clip(2, 0)]);
        assert_eq!(stop_queue(&mut q, 4), Some(Playing { id: 1, played: 3, len: 10 }));
        assert_eq!(q.clips.len(), 1);
        assert!(q.clips[0].fading && q.clips[0].samples.len() == 7);
        // もう一度止めても、絞っている音はそのまま（2 回絞らない）。返すものも無い
        let before = q.clips[0].samples.clone();
        assert_eq!(stop_queue(&mut q, 4), None);
        assert_eq!(q.clips[0].samples, before);
        // 鳴り始めていない先頭は捨てる
        let mut q = Queue::default();
        q.clips.push_back(clip(3, 0));
        assert_eq!(stop_queue(&mut q, 4), Some(Playing { id: 3, played: 0, len: 10 }));
        assert!(q.clips.is_empty());
    }
}
