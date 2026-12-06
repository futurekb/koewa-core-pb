//! GPU のスレッド。Whisper（文字起こし）と TTS（合成）をここだけが持ち、仕事を 1 つずつこなす。
//! - 文字起こしは合成より先にこなす（話し終わりの判定を遅らせないため）。相づちの音（Clip）は、返答の合成よりも後（呼び出し側も、静かなときに 1 つずつ頼む）。
//! - 合成の前に、その返答がまだ生きているか（current_generation と同じか）を見る。割り込みで捨てた返答は合成しない。
//! - 合成の間は gen_lock を一人で持つ（write）。LLM の依頼は生成の間、同じ鍵を分け合って持つ（read）ので、TTS と LLM が同じ GPU で同時に生成することはない
//!   （LLM どうしは同時でよい: 記憶の整理は llama-server の別の枠で、会話の先読みと並べて走る）
//!   （CLAUDE.md の約束。koewa-suite で、同時だと短い句が 0.3 秒 → 4〜11 秒になった）。文字起こしは鍵を持たない。

use crate::audio::stretch::{fit_clip, split_speech_rate, time_stretch};
use crate::config::ModelPaths;
use crate::device::{gpu_memory, parse_device};
use crate::stt::transcribe::{SttOptions, Transcriber};
use crate::stt::uncertain::Uncertain;
use crate::tts::codec::DacvaeDecoder;
use crate::tts::frontend::TextTokenizer;
use crate::tts::model::{ModelConfig, RfDit};
use crate::tts::synth::{SynthOptions, Synthesizer};
use crate::tts::voice::Voice;
use crate::turn::backchannel::BackchannelKind;
use anyhow::{Context, Result, anyhow};
use candle_core::DType;
use candle_nn::VarBuilder;
use crossbeam_channel::{Receiver, Sender, select_biased};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, RwLock};
use std::time::{Duration, Instant};

/// RoPE の表の長さ（潜在の最大 30 秒 = 750 フレームより十分長く）
const TTS_MAX_SEQ: usize = 4096;
/// 文字起こしの言語
const LANGUAGE: &str = "ja";
const MIB: usize = 1 << 20;

/// 文字起こしの種類
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SttKind {
    /// 話している最中の途中の文字起こし（1 回目だけ。速さを優先）
    Partial,
    /// 間に入ったときの文字起こし（確定と同じ品質。そのまま確定に使える）
    Decode,
    /// 確定したターンの文字起こし
    Final,
}

/// 相づちの音の作り方（koewa-suite の TALK_BACKCHANNEL_SPEED・TALK_BACKCHANNEL_MAX_MS・BACKCHANNEL_MAX_FIT）
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ClipSpec {
    /// 読む速さ（話速の倍率。TTS は短い言葉を約 1 秒に伸ばすので速めに読ませる）
    pub speed: f64,
    /// 前後の無音を削って、これより長いものは縮める（秒）
    pub max_sec: f64,
    /// 縮めてよい倍率（これより長いものは使わない）
    pub max_fit: f64,
}

pub enum GpuJob {
    Stt { turn: u64, kind: SttKind, audio: Vec<f32>, audio_until: f64 },
    /// duration_scale: 感情の印の反映（話速。1 で通常。印が無ければ 1）
    Tts { generation: u64, index: usize, text: String, duration_scale: f64 },
    /// 相づちの音を作る（会話を始めたときに。返答の合成より後に回す）
    Clip { kind: BackchannelKind, phrase: String, spec: ClipSpec },
}

/// 失敗した仕事
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FailedJob {
    /// 読み込み
    Load,
    Stt { turn: u64, kind: SttKind },
    Tts { generation: u64, index: usize },
    Clip { kind: BackchannelKind },
}

pub enum GpuEvent {
    /// 読み込みが終わった（使っている GPU のメモリ）
    Ready { gpu_mib: Option<usize>, load: Duration },
    Stt { turn: u64, kind: SttKind, audio_until: f64, text: String, confidence: f64, uncertain: Vec<Uncertain>, audio_sec: f64, elapsed: Duration },
    Tts { generation: u64, index: usize, samples: Vec<f32>, rate: u32, elapsed: Duration },
    /// 捨てた合成（返答が古くなった）
    TtsSkipped { generation: u64, index: usize },
    /// 相づちの音（長すぎて使えなければ samples が None）
    Clip { kind: BackchannelKind, phrase: String, samples: Option<Vec<f32>>, rate: u32, elapsed: Duration },
    Error { job: FailedJob, what: String },
}

/// GPU のスレッドへの口
pub struct GpuWorker {
    stt_tx: Sender<GpuJob>,
    tts_tx: Sender<GpuJob>,
    clip_tx: Sender<GpuJob>,
    pub events: Receiver<GpuEvent>,
    handle: Option<std::thread::JoinHandle<()>>,
}

impl GpuWorker {
    /// 別のスレッドで読み込みを始める（終わったら Ready が来る）
    pub fn spawn(paths: ModelPaths, device: String, hotwords: String, gen_lock: Arc<RwLock<()>>, current_generation: Arc<AtomicU64>) -> Result<Self> {
        let (stt_tx, stt_rx) = crossbeam_channel::unbounded();
        let (tts_tx, tts_rx) = crossbeam_channel::unbounded();
        let (clip_tx, clip_rx) = crossbeam_channel::unbounded();
        let (ev_tx, events) = crossbeam_channel::unbounded();
        let handle = std::thread::Builder::new().name("gpu".into()).spawn(move || {
            if let Err(e) = run(paths, device, hotwords, gen_lock, current_generation, [stt_rx, tts_rx, clip_rx], &ev_tx) {
                tracing::error!("GPU のスレッドが止まった: {e:#}");
                // 受け取る側が先に終わっていれば送れないが、ログには出してある
                if ev_tx.send(GpuEvent::Error { job: FailedJob::Load, what: format!("{e:#}") }).is_err() {
                    tracing::debug!("GPU のエラーを受け取る側がもう無い");
                }
            }
        })?;
        Ok(Self { stt_tx, tts_tx, clip_tx, events, handle: Some(handle) })
    }

    pub fn send(&self, job: GpuJob) -> Result<()> {
        let tx = match job {
            GpuJob::Stt { .. } => &self.stt_tx,
            GpuJob::Tts { .. } => &self.tts_tx,
            GpuJob::Clip { .. } => &self.clip_tx,
        };
        tx.send(job).map_err(|_| anyhow!("GPU のスレッドが止まっている"))
    }
}

impl Drop for GpuWorker {
    fn drop(&mut self) {
        // 送り口を閉じるとスレッドが抜ける
        let (dummy, _) = crossbeam_channel::unbounded();
        self.stt_tx = dummy.clone();
        self.tts_tx = dummy.clone();
        self.clip_tx = dummy;
        if let Some(h) = self.handle.take()
            && h.join().is_err()
        {
            tracing::error!("GPU のスレッドが panic した");
        }
    }
}

fn meta(path: &std::path::Path) -> Result<std::collections::HashMap<String, String>> {
    let buf = std::fs::read(path).with_context(|| format!("{} を読めない", path.display()))?;
    let (_, m) = safetensors::SafeTensors::read_metadata(&buf)?;
    Ok(m.metadata().clone().unwrap_or_default())
}

struct Models {
    stt: Transcriber,
    tts: Synthesizer,
    voice: Voice,
}

fn load(paths: &ModelPaths, device: &str) -> Result<(Models, candle_core::Device)> {
    let dev = parse_device(device)?;
    let dtype = if dev.is_cuda() { DType::BF16 } else { DType::F32 };
    let stt = Transcriber::load(&paths.whisper_dir, LANGUAGE, dtype, &dev)?;
    let cfg = ModelConfig::from_json(meta(&paths.tts_model)?.get("config_json").ok_or_else(|| anyhow!("{} に config_json が無い", paths.tts_model.display()))?)?;
    // SAFETY: 読み込み中に重みのファイルを書き換えない
    let vb = unsafe { VarBuilder::from_mmaped_safetensors(&[&paths.tts_model], dtype, &dev)? };
    let model = RfDit::new(cfg, vb, TTS_MAX_SEQ)?;
    // デコーダは koewa-suite と同じく f32
    // SAFETY: 同上
    let vb = unsafe { VarBuilder::from_mmaped_safetensors(&[&paths.tts_decoder], DType::F32, &dev)? };
    let decoder = DacvaeDecoder::new(vb, &meta(&paths.tts_decoder)?)?;
    let tokenizer = TextTokenizer::from_dir(&paths.tts_tokenizer_dir)?;
    let voice = Voice::load(&paths.voice, model.cfg.speaker_dim, dtype, &dev)?;
    let tts = Synthesizer::new(model, decoder, tokenizer)?;
    Ok((Models { stt, tts, voice }, dev))
}

fn run(
    paths: ModelPaths,
    device: String,
    hotwords: String,
    gen_lock: Arc<RwLock<()>>,
    current: Arc<AtomicU64>,
    [stt_rx, tts_rx, clip_rx]: [Receiver<GpuJob>; 3],
    ev: &Sender<GpuEvent>,
) -> Result<()> {
    let t = Instant::now();
    let (m, dev) = load(&paths, &device)?;
    let gpu_mib = gpu_memory(&dev).map(|(u, _)| u / MIB);
    if ev.send(GpuEvent::Ready { gpu_mib, load: t.elapsed() }).is_err() {
        return Ok(()); // 受け取る側が終わった
    }
    let full = SttOptions { hotwords, ..SttOptions::default() };
    let quick = SttOptions { retry: None, ..full.clone() };
    let synth_opt = SynthOptions::default();
    loop {
        // 文字起こしを先に（select_biased は上から見る）
        let job = select_biased! {
            recv(stt_rx) -> j => j,
            recv(tts_rx) -> j => j,
            recv(clip_rx) -> j => j,
        };
        let Ok(job) = job else { return Ok(()) };
        let failed = match &job {
            GpuJob::Stt { turn, kind, .. } => FailedJob::Stt { turn: *turn, kind: *kind },
            GpuJob::Tts { generation, index, .. } => FailedJob::Tts { generation: *generation, index: *index },
            GpuJob::Clip { kind, .. } => FailedJob::Clip { kind: *kind },
        };
        let res = match job {
            GpuJob::Stt { turn, kind, audio, audio_until } => {
                let t = Instant::now();
                let opt = if kind == SttKind::Partial { &quick } else { &full };
                m.stt.transcribe(&audio, opt).map(|r| GpuEvent::Stt {
                    turn,
                    kind,
                    audio_until,
                    text: r.text().to_string(),
                    confidence: r.confidence(),
                    uncertain: r.uncertain().to_vec(),
                    audio_sec: audio.len() as f64 / crate::audio::input::STT_SAMPLE_RATE as f64,
                    elapsed: t.elapsed(),
                })
            }
            GpuJob::Tts { generation, index, text, duration_scale } => {
                let t = Instant::now();
                // 合成は一人で（LLM の依頼がすべて終わるまで待つ）
                let _gpu = gen_lock.write().unwrap_or_else(|e| e.into_inner());
                // 鍵を待つ間に古くなったかもしれないので、取ってから見る
                if current.load(Ordering::SeqCst) != generation {
                    Ok(GpuEvent::TtsSkipped { generation, index })
                } else {
                    let opt = SynthOptions { duration_scale, ..synth_opt.clone() };
                    m.tts
                        .synthesize(&text, &m.voice, &opt)
                        .map(|s| GpuEvent::Tts { generation, index, samples: s.samples, rate: s.sample_rate, elapsed: t.elapsed() })
                }
            }
            GpuJob::Clip { kind, phrase, spec } => {
                let t = Instant::now();
                let (model_rate, stretch) = split_speech_rate(spec.speed);
                let opt = SynthOptions { duration_scale: 1.0 / model_rate, ..synth_opt.clone() };
                let synth = {
                    let _gpu = gen_lock.write().unwrap_or_else(|e| e.into_inner());
                    m.tts.synthesize(&phrase, &m.voice, &opt)
                };
                // 縮めるのは CPU で（鍵を放してから）
                synth.map(|s| {
                    let rate = s.sample_rate;
                    let samples = fit_clip(&time_stretch(&s.samples, stretch, rate), rate, spec.max_sec, spec.max_fit);
                    GpuEvent::Clip { kind, phrase, samples, rate, elapsed: t.elapsed() }
                })
            }
        };
        let ev_out = res.unwrap_or_else(|e| {
            tracing::error!("GPU の仕事が失敗した: {e:#}");
            GpuEvent::Error { job: failed, what: format!("{e:#}") }
        });
        if ev.send(ev_out).is_err() {
            return Ok(()); // 受け取る側が終わった
        }
    }
}
