//! 1 つの発話の文字起こし（koewa-suite の stt.transcribe の流れ）。
//! 前処理 → メル → 30 秒の窓ごとにエンコードしてデコード → 時刻で区切った文をつなぐ → 信頼度を出す。
//! 信頼度が低い（または空）なら、設定を変えてもう一度デコードし、良い方を返す。
//!
//! koewa-suite との違い:
//! - Silero VAD で区間を詰める処理は無い（2 回目も同じ音声を使う）。
//! - 幻覚の判定（定型句・記号だけ・繰り返し）はここではしない。会話の側で行う。

use super::decode::{DecodeOptions, Generation, WindowDecoder};
use super::mel::{MelExtractor, N_FRAMES};
use super::preprocess::{PrepareOptions, prepare};
use super::tokens::{TIME_PRECISION, WhisperTokenizer};
use super::uncertain::{UNCERTAIN_TOKEN_PROB, Uncertain, char_probs, uncertain_words};
use super::whisper::{Whisper, WhisperConfig};
use anyhow::{Context, Result};
use candle_core::{DType, Device};
use candle_nn::VarBuilder;
use std::path::Path;
use std::time::{Duration, Instant};

/// 言い淀みをそのまま書かせるための短い初期プロンプト（koewa-suite の DEFAULT_STYLE_PROMPT）
pub const DEFAULT_STYLE_PROMPT: &str =
    "以下は日本語の会話です。えーと、あのー、んー、といった言い淀みもそのまま書き起こします。";
/// メルの 1 フレームの秒数
const FRAME_SEC: f64 = 0.01;
/// エンコーダの出力 1 つぶんのメルのフレーム数（畳み込みの stride）
const INPUT_STRIDE: usize = 2;
/// 圧縮率がこれを超えると信頼度を下げる（Whisper の繰り返しの目安）
const COMPRESSION_PENALTY_FROM: f64 = 2.4;
/// 区間の長さで重み付けするときの最小の長さ（秒）
const MIN_SEGMENT_WEIGHT: f64 = 1e-3;
/// 何も出なかったときの平均の対数確率（koewa-suite の EMPTY_RESULT）。信頼度でもこれより下は切る
const EMPTY_AVG_LOGPROB: f64 = -10.0;
/// 圧縮率で信頼度を下げるときの、掛ける値の下限
const MIN_COMPRESSION_FACTOR: f64 = 0.1;
/// 発話 1 つで拾う、聞き取りがあいまいな語の上限
const MAX_UNCERTAIN: usize = 3;

#[derive(Debug, Clone, PartialEq)]
pub struct SttOptions {
    pub language: String,
    pub prepare: PrepareOptions,
    pub first: DecodeOptions,
    /// None なら 2 回目はしない
    pub retry: Option<DecodeOptions>,
    /// 1 回目の信頼度がこれ未満なら 2 回目をする（約 exp(-0.8)。トークンの確率の幾何平均で 45%）
    pub confidence_min: f64,
    /// 1 回目だけに付ける初期プロンプト
    pub initial_prompt: Option<String>,
    /// 語彙（「、」区切り）。両方の回に付ける
    pub hotwords: String,
}

impl Default for SttOptions {
    fn default() -> Self {
        Self {
            language: "ja".into(),
            prepare: PrepareOptions::default(),
            first: DecodeOptions::first_pass(),
            retry: Some(DecodeOptions::retry_pass()),
            confidence_min: 0.45,
            initial_prompt: Some(DEFAULT_STYLE_PROMPT.into()),
            hotwords: String::new(),
        }
    }
}

/// 時刻で区切った 1 区間
#[derive(Debug, Clone, PartialEq)]
pub struct Segment {
    pub start: f64,
    pub end: f64,
    pub text: String,
    pub avg_logprob: f64,
    pub no_speech_prob: f64,
    pub compression_ratio: f64,
    pub temperature: f32,
    /// 聞き取りがあいまいな語（トークンの確率が低い所）
    pub uncertain: Vec<Uncertain>,
}

/// 1 回のデコードの結果
#[derive(Debug, Clone, PartialEq)]
pub struct PassResult {
    /// 区間をつないで、端の句読点を除いた文
    pub text: String,
    pub segments: Vec<Segment>,
    /// 区間の長さで重み付けした平均
    pub avg_logprob: f64,
    pub no_speech_prob: f64,
    /// 区間の中の最大
    pub compression_ratio: f64,
    /// 0〜1（koewa-suite の confidence_score）
    pub confidence: f64,
    /// 聞き取りがあいまいな語（確率の低い順・最大 3 つ）
    pub uncertain: Vec<Uncertain>,
    pub elapsed: Duration,
    /// そのうちエンコーダにかかった時間（窓の数ぶんの合計）
    pub encode_elapsed: Duration,
    /// どれかの窓が、どの温度でも EOT の前にトークンの上限で打ち切られた（音声に対して長すぎる。幻覚の疑い）
    pub truncated: bool,
}

impl PassResult {
    fn empty(elapsed: Duration) -> Self {
        Self {
            text: String::new(),
            segments: Vec::new(),
            avg_logprob: EMPTY_AVG_LOGPROB,
            no_speech_prob: 1.0,
            compression_ratio: 0.0,
            confidence: 0.0,
            uncertain: Vec::new(),
            elapsed,
            encode_elapsed: Duration::ZERO,
            truncated: false,
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct Transcript {
    /// 選んだ方の回
    pub best: PassResult,
    /// 何回デコードしたか（1 か 2）
    pub passes: usize,
    /// 2 回したとき、選んだのが 2 回目か
    pub chose_retry: bool,
    pub elapsed: Duration,
}

impl Transcript {
    pub fn text(&self) -> &str {
        &self.best.text
    }
    pub fn confidence(&self) -> f64 {
        self.best.confidence
    }
    pub fn uncertain(&self) -> &[Uncertain] {
        &self.best.uncertain
    }
}

pub struct Transcriber {
    pub model: Whisper,
    pub tok: WhisperTokenizer,
    mel: MelExtractor,
}

impl Transcriber {
    /// dir: HF の whisper のフォルダ（config.json・model.safetensors・tokenizer.json）
    pub fn load(dir: &Path, language: &str, dtype: DType, dev: &Device) -> Result<Self> {
        let cfg_path = dir.join("config.json");
        let cfg = WhisperConfig::from_json(
            &std::fs::read_to_string(&cfg_path).with_context(|| format!("{} を読めない", cfg_path.display()))?,
        )?;
        let weights = dir.join("model.safetensors");
        // SAFETY: 読み込み中にファイルを書き換えない（重みのファイルは読むだけ）
        let vb = unsafe { VarBuilder::from_mmaped_safetensors(&[&weights], dtype, dev)? };
        let model = Whisper::new(cfg, vb).with_context(|| format!("{} を読めない", weights.display()))?;
        let tok = WhisperTokenizer::from_file(&dir.join("tokenizer.json"), language)?;
        if tok.vocab_size() != model.cfg.vocab_size {
            anyhow::bail!("tokenizer の語彙 {} とモデルの語彙 {} が違う", tok.vocab_size(), model.cfg.vocab_size);
        }
        let mel = MelExtractor::new(model.cfg.num_mel_bins);
        Ok(Self { model, tok, mel })
    }

    /// audio: 16 kHz・モノラル（前処理の前）
    pub fn transcribe(&self, audio: &[f32], opt: &SttOptions) -> Result<Transcript> {
        let t0 = Instant::now();
        let prepared = prepare(audio, super::mel::SAMPLE_RATE, &opt.prepare);
        if prepared.is_empty() {
            return Ok(Transcript { best: PassResult::empty(t0.elapsed()), passes: 0, chose_retry: false, elapsed: t0.elapsed() });
        }
        let first = self.run_pass(&prepared, &opt.first, opt.initial_prompt.as_deref(), &opt.hotwords)?;
        let needs_retry = first.text.is_empty() || first.confidence < opt.confidence_min;
        let Some(retry_opt) = opt.retry.as_ref().filter(|_| needs_retry) else {
            return Ok(Transcript { best: first, passes: 1, chose_retry: false, elapsed: t0.elapsed() });
        };
        tracing::debug!("文字起こし: 信頼度 {:.2} が低いので 2 回目をする（{:?}）", first.confidence, first.text);
        let second = self.run_pass(&prepared, retry_opt, None, &opt.hotwords)?;
        let chose_retry = better(&second, &first);
        tracing::info!(
            "文字起こし: 1 回目の信頼度が低いので 2 回目をした: 1 回目「{}」{:.2}・2 回目「{}」{:.2} → {} 回目を使う",
            first.text,
            first.confidence,
            second.text,
            second.confidence,
            if chose_retry { 2 } else { 1 }
        );
        let best = if chose_retry { second } else { first };
        Ok(Transcript { best, passes: 2, chose_retry, elapsed: t0.elapsed() })
    }

    /// 前処理ずみの音声を 1 回デコードする（faster-whisper の generate_segments の流れ。condition_on_previous_text は false）
    pub fn run_pass(
        &self,
        prepared: &[f32],
        opt: &DecodeOptions,
        initial_prompt: Option<&str>,
        hotwords: &str,
    ) -> Result<PassResult> {
        let t0 = Instant::now();
        let mel = self.mel.compute(prepared)?;
        let content = mel.content_frames();
        let dec = WindowDecoder::new(&self.model, &self.tok, opt.clone())?;
        let encode_prompt = |s: &str| -> Result<Vec<u32>> {
            let s = s.trim();
            if s.is_empty() { Ok(Vec::new()) } else { self.tok.encode(&format!(" {s}")) }
        };
        let hot = encode_prompt(hotwords)?;
        // 初期プロンプトは最初の窓だけ（前の文を続けて使わないので、2 つ目からは空）
        let mut previous = encode_prompt(initial_prompt.unwrap_or(""))?;
        let mut segments = Vec::new();
        let mut seek = 0usize;
        let mut encode_elapsed = Duration::ZERO;
        let mut truncated = false;
        while seek < content {
            let size = N_FRAMES.min(content - seek);
            let te = Instant::now();
            let audio = self.model.encode(&mel.window(seek, size))?;
            self.model.device().synchronize()?;
            encode_elapsed += te.elapsed();
            let (prompt, sot_index) = dec.prompt(&hot, &previous);
            let g = dec.generate(&audio, &prompt, sot_index, size as f64 * FRAME_SEC)?;
            truncated |= g.truncated;
            if let Some(t) = opt.no_speech_threshold
                && g.no_speech_prob > t
                && opt.log_prob_threshold.is_none_or(|lt| g.avg_logprob <= lt)
            {
                tracing::debug!("窓 {seek}: 無音として飛ばす（無音の確率 {:.2}・平均 {:.2}）", g.no_speech_prob, g.avg_logprob);
                seek += size;
                continue;
            }
            // faster-whisper は無音で飛ばした窓では前の文を消さないので、ここで消す（次の窓からは付けない）
            previous.clear();
            let (segs, next) = self.split_segments(&g, seek, size)?;
            segments.extend(segs);
            // 時刻が 0 のまま進まないときは、窓の終わりまで進める（同じ窓を繰り返さない）
            seek = if next > seek { next } else { seek + size };
        }
        let mut r = summarize(segments, t0.elapsed());
        r.encode_elapsed = encode_elapsed;
        r.truncated = truncated;
        Ok(r)
    }

    /// faster-whisper の _split_segments_by_timestamps。返すのは区間と次の seek
    fn split_segments(&self, g: &Generation, seek: usize, size: usize) -> Result<(Vec<Segment>, usize)> {
        let tsb = self.tok.timestamp_begin;
        let toks = &g.tokens;
        let offset = seek as f64 * FRAME_SEC;
        let is_ts = |t: u32| t >= tsb;
        let ts_time = |t: u32| t.saturating_sub(tsb) as f64 * TIME_PRECISION;
        let single_ending = toks.len() >= 2 && !is_ts(toks[toks.len() - 2]) && is_ts(toks[toks.len() - 1]);
        let consecutive: Vec<usize> = (1..toks.len()).filter(|&i| is_ts(toks[i]) && is_ts(toks[i - 1])).collect();
        let mut raw: Vec<(f64, f64, std::ops::Range<usize>)> = Vec::new();
        let next_seek = if !consecutive.is_empty() {
            let mut slices = consecutive.clone();
            if single_ending {
                slices.push(toks.len());
            }
            let mut last = 0;
            for &cur in &slices {
                let s = &toks[last..cur];
                raw.push((offset + ts_time(s[0]), offset + ts_time(s[s.len() - 1]), last..cur));
                last = cur;
            }
            if single_ending {
                seek + size
            } else {
                // 終わっていない区間は捨て、最後の時刻から次の窓を始める
                seek + toks[last - 1].saturating_sub(tsb) as usize * INPUT_STRIDE
            }
        } else {
            let mut duration = size as f64 * FRAME_SEC;
            if let Some(&last) = toks.iter().rev().find(|&&t| is_ts(t))
                && last != tsb
            {
                duration = ts_time(last);
            }
            raw.push((offset, offset + duration, 0..toks.len()));
            seek + size
        };
        let mut out = Vec::new();
        for (start, end, range) in raw {
            let text = self.tok.decode(&toks[range.clone()])?;
            if start == end || text.trim().is_empty() {
                continue;
            }
            // 文字のトークンだけ（時刻・特殊トークンは文字を出さない）
            let (ids, lps): (Vec<u32>, Vec<f32>) = toks[range.clone()]
                .iter()
                .zip(g.token_logprobs.get(range).unwrap_or_default())
                .filter(|&(&t, _)| t < self.tok.eot)
                .map(|(&t, &lp)| (t, lp))
                .unzip();
            let chars = char_probs(&ids, &lps, |x| self.tok.decode(x))?;
            out.push(Segment {
                uncertain: uncertain_words(&chars, UNCERTAIN_TOKEN_PROB),
                start,
                end,
                text,
                avg_logprob: g.avg_logprob,
                no_speech_prob: g.no_speech_prob,
                compression_ratio: g.compression_ratio,
                temperature: g.temperature,
            });
        }
        Ok((out, next_seek))
    }
}

/// 区間をまとめる（koewa-suite の _run_pass）
fn summarize(segments: Vec<Segment>, elapsed: Duration) -> PassResult {
    if segments.is_empty() {
        return PassResult::empty(elapsed);
    }
    let raw: String = segments.iter().map(|s| s.text.as_str()).collect();
    let w: Vec<f64> = segments.iter().map(|s| (s.end - s.start).max(MIN_SEGMENT_WEIGHT)).collect();
    let total: f64 = w.iter().sum();
    let avg = |f: fn(&Segment) -> f64| segments.iter().zip(&w).map(|(s, w)| f(s) * w).sum::<f64>() / total;
    let avg_logprob = avg(|s| s.avg_logprob);
    let no_speech_prob = avg(|s| s.no_speech_prob);
    let compression_ratio = segments.iter().map(|s| s.compression_ratio).fold(0.0, f64::max);
    let mut uncertain: Vec<Uncertain> = segments.iter().flat_map(|s| s.uncertain.iter().cloned()).collect();
    uncertain.sort_by(|a, b| a.prob.total_cmp(&b.prob));
    // 区間をまたいで同じ語が出たら、確率の低い方だけ残す（並べたあとなので最初のもの）
    let mut seen = std::collections::HashSet::new();
    uncertain.retain(|u| seen.insert(u.word.clone()));
    uncertain.truncate(MAX_UNCERTAIN);
    PassResult {
        uncertain,
        text: strip_edge_punctuation(raw.trim()),
        confidence: confidence_score(avg_logprob, no_speech_prob, compression_ratio),
        avg_logprob,
        no_speech_prob,
        compression_ratio,
        segments,
        elapsed,
        encode_elapsed: Duration::ZERO,
        truncated: false,
    }
}

/// カタカナが主の文とみなす割合（かな・カタカナ・漢字のうち）。「コーヒーください」（0.5）は外れる
const KATAKANA_HEAVY_RATIO: f64 = 0.7;
/// 2 回目だけがカタカナ主の文になったとき、2 回目を使うのに要る信頼度の上乗せ
const KATAKANA_RETRY_MARGIN: f64 = 0.15;

/// カタカナ（長音を含む）が主の文か。聞き取れない音を、意味の無いカタカナ語（「モーネギャッター」「マンゴーハン」）にしやすい
fn katakana_heavy(text: &str) -> bool {
    let chars: Vec<char> = text.chars().filter(|c| matches!(c, 'ぁ'..='ゖ' | 'ァ'..='ヺ' | 'ー' | '一'..='鿿' | '々')).collect();
    if chars.is_empty() {
        return false;
    }
    let kata = chars.iter().filter(|c| matches!(c, 'ァ'..='ヺ' | 'ー')).count();
    kata as f64 / chars.len() as f64 >= KATAKANA_HEAVY_RATIO
}

/// a（2 回目）の方が b（1 回目）より良いか（空でない方、次に信頼度が高い方。同じなら b）。
/// 2 回目は温度を上げて語彙のプロンプト無しで読むので、1 回目の「もう寝ちゃった?」を「モーネギャッター」にしたらしい
/// （2026-12-06 の会話）。2 回目だけがカタカナ主の文なら、信頼度がはっきり上回るときだけ使う
fn better(a: &PassResult, b: &PassResult) -> bool {
    let (ok_a, ok_b) = (!a.text.is_empty(), !b.text.is_empty());
    if ok_a != ok_b {
        return ok_a;
    }
    let margin = if katakana_heavy(&a.text) && !katakana_heavy(&b.text) { KATAKANA_RETRY_MARGIN } else { 0.0 };
    a.confidence > b.confidence + margin
}

/// 0〜1 の信頼度: exp(平均の対数確率) × (1 − 無音の確率)。圧縮率が 2.4 を超えたらその分下げる
pub fn confidence_score(avg_logprob: f64, no_speech_prob: f64, compression_ratio: f64) -> f64 {
    let token_prob = avg_logprob.clamp(EMPTY_AVG_LOGPROB, 0.0).exp();
    let mut score = token_prob * (1.0 - no_speech_prob.clamp(0.0, 1.0));
    if compression_ratio > COMPRESSION_PENALTY_FROM {
        score *= (COMPRESSION_PENALTY_FROM / compression_ratio).max(MIN_COMPRESSION_FACTOR);
    }
    score.clamp(0.0, 1.0)
}

/// 句読点（全角・半角）と、そのほかの区切りの記号
const MARK_CHARS: &str = "、。，．,.…‥・!！?？;；:：\"'“”‘’「」『』()（）[]【】〈〉《》~〜-—―";
/// 末尾から除くもの（。！？ は文末の調子に効くので残す）
const TRAILING_CHARS: &str = "、，,.…‥・;；:：";

/// 文頭の記号の連なりと、文末の読点などを除く（koewa-suite の strip_edge_punctuation）。
/// 残すと TTS が何も無いところで間を空ける
pub fn strip_edge_punctuation(text: &str) -> String {
    let lead = |c: char| MARK_CHARS.contains(c) || c.is_whitespace();
    let trail = |c: char| TRAILING_CHARS.contains(c) || c.is_whitespace();
    text.trim_start_matches(lead).trim_end_matches(trail).trim().to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_katakana_retry_needs_a_clear_lead() {
        let pass = |text: &str, confidence: f64| PassResult { text: text.into(), confidence, ..PassResult::empty(Duration::ZERO) };
        assert!(katakana_heavy("モーネギャッター モーネギャッター") && !katakana_heavy("もう寝ちゃった?") && !katakana_heavy("ひより、今日は何した?") && !katakana_heavy("コーヒーください") && !katakana_heavy("PCをオン"));
        assert!(!better(&pass("モーネギャッター", 0.40), &pass("もう寝ちゃった?", 0.30)));
        assert!(better(&pass("モーネギャッター", 0.50), &pass("もう寝ちゃった?", 0.30)));
        // どちらもカタカナ主・どちらもそうでないなら、信頼度だけで選ぶ
        assert!(better(&pass("もう寝ちゃったの?", 0.31), &pass("もう寝ちゃった?", 0.30)));
    }

    #[test]
    fn confidence_matches_koewa_suite() {
        // stt.confidence_score(-0.2, 0.1, 1.5) と (−0.5, 0.0, 4.8)
        assert!((confidence_score(-0.2, 0.1, 1.5) - 0.736_857_68).abs() < 1e-6);
        assert!((confidence_score(-0.5, 0.0, 4.8) - 0.303_265_33).abs() < 1e-6);
        assert_eq!(confidence_score(-20.0, 2.0, 1.0), 0.0);
    }

    #[test]
    fn strips_edge_punctuation() {
        assert_eq!(strip_edge_punctuation(",,,、 そうだね、"), "そうだね");
        assert_eq!(strip_edge_punctuation("「え？」"), "え？」");
        assert_eq!(strip_edge_punctuation("本当に？"), "本当に？");
        assert_eq!(strip_edge_punctuation("……"), "");
        assert_eq!(strip_edge_punctuation("まあ…"), "まあ");
    }

    #[test]
    fn summarize_weights_by_duration() {
        let seg = |start: f64, end: f64, text: &str, lp: f64| Segment {
            start,
            end,
            text: text.into(),
            avg_logprob: lp,
            no_speech_prob: 0.0,
            compression_ratio: 1.0,
            uncertain: Vec::new(),
            temperature: 0.0,
        };
        let r = summarize(vec![seg(0.0, 3.0, "、こんにちは", -0.1), seg(3.0, 4.0, "。", -0.5)], Duration::ZERO);
        assert_eq!(r.text, "こんにちは。");
        assert!((r.avg_logprob - (-0.1 * 3.0 - 0.5) / 4.0).abs() < 1e-12);
        assert_eq!(summarize(vec![], Duration::ZERO).confidence, 0.0);
    }
}
