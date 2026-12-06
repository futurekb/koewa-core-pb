//! 文字列と声から波形を作る（TTS の入口から出口まで）。
//! 元: koewa-suite/irodori_tts/inference_runtime.py の InferenceRuntime.synthesize（候補 1 つ・参照音声なし・話者は埋め込み）。
//! 手順: 正規化 → トークン化 → テキストのエンコード → 長さの予測 → 初期ノイズ → サンプリング → デコード → 前後の切り落とし。

use super::codec::DacvaeDecoder;
use super::frontend::{TextTokenizer, prepare_text};
use super::model::{EncodedConditions, RfDit};
use super::postprocess::{LeadingTrim, TailTrim, trim_range};
use super::sampler::{SamplerConfig, initial_noise, sample_euler_rf_cfg};
use super::voice::Voice;
use anyhow::{Result, bail};
use candle_core::{DType, Tensor};
use std::time::{Duration, Instant};

/// koewa-suite の既定のシード（tts_config.py の TTS_SEED）
pub const DEFAULT_SEED: u64 = 7_112_805_793_123_399_869;

/// 1 回の合成の設定。既定は koewa-suite の会話モードと同じ（voice_engine.py の SamplingRequest）。
#[derive(Debug, Clone)]
pub struct SynthOptions {
    pub seed: u64,
    /// 予測した長さに掛ける倍率（話速の逆数。1 で予測どおり）
    pub duration_scale: f64,
    pub min_seconds: f64,
    pub max_seconds: f64,
    pub sampler: SamplerConfig,
    pub tail_trim: Option<TailTrim>,
    pub leading_trim: Option<LeadingTrim>,
}

impl Default for SynthOptions {
    fn default() -> Self {
        Self {
            seed: DEFAULT_SEED,
            duration_scale: 1.0,
            min_seconds: 0.5,
            max_seconds: 30.0,
            sampler: SamplerConfig::default(),
            tail_trim: Some(TailTrim::default()),
            leading_trim: Some(LeadingTrim::default()),
        }
    }
}

/// 段ごとにかかった時間
#[derive(Debug, Clone, Default)]
pub struct SynthTimings {
    pub text: Duration,
    pub duration: Duration,
    pub sampling: Duration,
    pub decode: Duration,
}

#[derive(Debug, Clone)]
pub struct Synthesis {
    /// モノラル・f32・[-1, 1]
    pub samples: Vec<f32>,
    pub sample_rate: u32,
    /// 正規化したあとの文
    pub text: String,
    /// 使った潜在のフレーム数（予測を倍率・範囲で調整したあと）
    pub latent_steps: usize,
    pub timings: SynthTimings,
}

/// 予測したフレーム数 → 使うフレーム数（inference_runtime.py の synthesize と同じ計算）
fn frames_to_steps(frames: f64, opt: &SynthOptions, sample_rate: u32, hop: usize) -> usize {
    let (sr, hop) = (sample_rate as f64, hop as f64);
    // 掛ける順番も同じ（seconds * sr / hop）
    let min_frames = ((opt.min_seconds * sr / hop).ceil() as usize).max(1);
    let max_frames = ((opt.max_seconds * sr / hop).floor() as usize).max(1);
    // Python の round() と同じ偶数丸め（x.5 は偶数の側へ）。範囲は max(min, min(max, x)) で、min > max でも止まらない
    let steps = (frames * opt.duration_scale).round_ties_even().max(0.0) as usize;
    steps.min(max_frames).max(min_frames)
}

pub struct Synthesizer {
    pub model: RfDit,
    pub decoder: DacvaeDecoder,
    pub tokenizer: TextTokenizer,
}

impl Synthesizer {
    /// トークナイザの語彙数がモデルと合うかを確かめる（inference_runtime.py と同じ）
    pub fn new(model: RfDit, decoder: DacvaeDecoder, tokenizer: TextTokenizer) -> Result<Self> {
        if tokenizer.vocab_size() != model.cfg.text_vocab_size {
            bail!(
                "トークナイザの語彙数 {} がモデルの text_vocab_size {} と違う（text_tokenizer_repo = {}）",
                tokenizer.vocab_size(),
                model.cfg.text_vocab_size,
                model.cfg.text_tokenizer_repo
            );
        }
        if model.duration.is_none() {
            bail!("長さの予測器が無いチェックポイントは未対応");
        }
        Ok(Self { model, decoder, tokenizer })
    }

    /// 文と声のテキスト条件まで（声ごと・文ごとに 1 回）
    pub fn encode(&self, text: &str, voice: &Voice) -> Result<(String, EncodedConditions)> {
        let text = prepare_text(text)?;
        let enc = self.tokenizer.encode(&text, self.model.cfg.max_text_len)?;
        let dev = voice.state.device();
        let len = enc.ids.len();
        let ids = Tensor::from_vec(enc.ids, (1, len), dev)?;
        let text_mask = Tensor::from_vec(enc.mask, (1, len), dev)?;
        let text_state = self.model.encode_text(&ids, &text_mask)?;
        let cond = EncodedConditions {
            text_state,
            text_mask,
            speaker_state: voice.state.clone(),
            speaker_mask: voice.mask.clone(),
        };
        Ok((text, cond))
    }

    /// 予測したフレーム数（倍率を掛け、丸めて min/max 秒の範囲に収めたもの）
    pub fn latent_steps(&self, cond: &EncodedConditions, opt: &SynthOptions) -> Result<usize> {
        let dp = self.model.duration.as_ref().ok_or_else(|| anyhow::anyhow!("長さの予測器が無い"))?;
        let log_frames = dp.predict_log_frames(&cond.text_state, &cond.text_mask, Some(&cond.speaker_state))?;
        let frames = log_frames.to_vec1::<f32>()?[0].exp_m1() as f64;
        Ok(frames_to_steps(frames, opt, self.decoder.sample_rate, self.decoder.hop))
    }

    /// 設定の値を確かめる（inference_runtime.py の synthesize の入口と同じ条件）
    fn check_options(opt: &SynthOptions) -> Result<()> {
        // NaN も弾くため、正の有限値かどうかで見る
        if !(opt.duration_scale.is_finite() && opt.duration_scale > 0.0) {
            bail!("duration_scale は 0 より大きいこと: {}", opt.duration_scale);
        }
        let min_ok = opt.min_seconds.is_finite() && opt.min_seconds > 0.0;
        if !min_ok || opt.max_seconds.is_nan() || opt.max_seconds < opt.min_seconds {
            bail!("min_seconds > 0 かつ max_seconds >= min_seconds であること: {} / {}", opt.min_seconds, opt.max_seconds);
        }
        Ok(())
    }

    pub fn synthesize(&self, text: &str, voice: &Voice, opt: &SynthOptions) -> Result<Synthesis> {
        Self::check_options(opt)?;
        let dev = voice.state.device().clone();
        let mut timings = SynthTimings::default();
        let t = Instant::now();
        let (text, cond) = self.encode(text, voice)?;
        dev.synchronize()?;
        timings.text = t.elapsed();

        let t = Instant::now();
        let steps = self.latent_steps(&cond, opt)?;
        timings.duration = t.elapsed();

        let t = Instant::now();
        let cfg = &self.model.cfg;
        let patched = steps.div_ceil(cfg.latent_patch_size);
        let x0 = initial_noise(1, patched, cfg.patched_latent_dim(), opt.seed, &dev)?;
        let lat = sample_euler_rf_cfg(&self.model, &cond, &x0, &opt.sampler)?;
        let z = cfg.unpatchify(&lat)?.narrow(1, 0, steps)?;
        dev.synchronize()?;
        timings.sampling = t.elapsed();

        let t = Instant::now();
        let wav = self.decoder.decode(&z)?.flatten_all()?.to_vec1::<f32>()?;
        timings.decode = t.elapsed();

        let latent = z.squeeze(0)?.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
        // 末尾の上限は steps × hop（inference_runtime.py の target_samples）
        let wav = &wav[..wav.len().min(steps * self.decoder.hop)];
        let (start, end) = trim_range(
            wav,
            &latent,
            cfg.latent_dim,
            self.decoder.hop,
            self.decoder.sample_rate,
            opt.tail_trim.as_ref(),
            opt.leading_trim.as_ref(),
        );
        Ok(Synthesis {
            samples: wav[start..end].to_vec(),
            sample_rate: self.decoder.sample_rate,
            text,
            latent_steps: steps,
            timings,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frames_to_steps_matches_python() {
        let opt = SynthOptions::default();
        // 48 kHz・hop 1920 = 25 フレーム/秒。範囲は [13, 750]
        assert_eq!(frames_to_steps(90.6, &opt, 48_000, 1920), 91);
        assert_eq!(frames_to_steps(2.0, &opt, 48_000, 1920), 13);
        assert_eq!(frames_to_steps(5000.0, &opt, 48_000, 1920), 750);
        // 偶数丸め
        assert_eq!(frames_to_steps(100.5, &opt, 48_000, 1920), 100);
        assert_eq!(frames_to_steps(101.5, &opt, 48_000, 1920), 102);
        // min の切り上げが max の切り捨てを越えても止まらない（Python と同じく min が勝つ）
        let narrow = SynthOptions { min_seconds: 0.49, max_seconds: 0.5, ..SynthOptions::default() };
        assert_eq!(frames_to_steps(5.0, &narrow, 48_000, 1920), 13);
    }

    #[test]
    fn rejects_bad_options() {
        let bad = [
            SynthOptions { duration_scale: 0.0, ..SynthOptions::default() },
            SynthOptions { min_seconds: 0.0, ..SynthOptions::default() },
            SynthOptions { min_seconds: 2.0, max_seconds: 1.0, ..SynthOptions::default() },
        ];
        for o in &bad {
            assert!(Synthesizer::check_options(o).is_err());
        }
        assert!(Synthesizer::check_options(&SynthOptions::default()).is_ok());
    }
}
