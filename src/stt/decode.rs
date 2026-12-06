//! 1 つの窓（30 秒まで）のデコード。faster-whisper（CTranslate2）の generate_with_fallback に合わせる。
//! - 対数オッズのフィルタ: 最初の空白と EOT、記号などの抑制、時刻の規則、n-gram の繰り返し禁止。
//! - 温度 0 はビームサーチ、0 より大きいときは best_of 本をサンプリングして一番良いものを選ぶ。
//! - 圧縮率が高すぎる（繰り返し）か、平均の対数確率が低すぎると、次の温度でやり直す。
//!   どの温度でも駄目なら、圧縮率が基準以下のもの（無ければ全部）から平均の対数確率が一番高いものを選ぶ。
//!
//! 時刻の規則とビームサーチの手順は OpenAI の whisper（decoding.py）と同じ。

use super::tokens::WhisperTokenizer;
use super::whisper::{DecoderState, Whisper, at, rows, softmax};
use anyhow::Result;
use candle_core::Tensor;
use std::io::Write;

/// デコードの設定
#[derive(Debug, Clone, PartialEq)]
pub struct DecodeOptions {
    pub beam_size: usize,
    /// 温度が 0 より大きいときにサンプリングする本数
    pub best_of: usize,
    /// ビームサーチで、終わった候補をビーム幅の何倍集めたら止めるか
    pub patience: f32,
    /// 長さで割るときの指数（スコア = 対数確率の和 / 長さ^length_penalty）
    pub length_penalty: f32,
    pub temperatures: Vec<f32>,
    /// これより圧縮率が高ければやり直す（同じ言葉の繰り返し）
    pub compression_ratio_threshold: Option<f64>,
    /// 平均の対数確率がこれより低ければやり直す
    pub log_prob_threshold: Option<f64>,
    /// 無音の確率がこれより高く、平均の対数確率も低ければ、その窓は無音として飛ばす
    pub no_speech_threshold: Option<f64>,
    /// 最初のトークンに空白と EOT を出させない
    pub suppress_blank: bool,
    /// 話し言葉でない記号（♪・かっこなど）を出させない（faster-whisper の suppress_tokens=[-1]）
    pub suppress_non_speech: bool,
    /// 時刻のトークンを使わない
    pub without_timestamps: bool,
    /// 最初の時刻の上限（秒）
    pub max_initial_timestamp: f64,
    /// 0 でなければ、この長さの同じ並びを 2 回出させない
    pub no_repeat_ngram_size: usize,
    /// サンプリングの乱数のシード
    pub seed: u64,
    /// 窓の音声 1 秒あたりに出してよいトークンの数（これに TOKEN_BUDGET_BASE を足した数まで）。None なら上限はデコーダの長さだけ。
    /// 話し言葉は多くても 1 秒 8 トークンほど（koewa-suite の録音で 7.6）。無音で止まらなくなったサンプリングを早く打ち切るため
    pub max_tokens_per_sec: Option<f64>,
}

/// max_tokens_per_sec に足すトークンの数（時刻のトークンと、短い音声のぶん）
const TOKEN_BUDGET_BASE: usize = 16;

impl DecodeOptions {
    /// koewa-suite の 1 回目（stt._first_pass_options）。言い淀みを残すため、記号も空白も抑えない
    pub fn first_pass() -> Self {
        Self {
            beam_size: 5,
            best_of: 5,
            patience: 1.0,
            length_penalty: 1.0,
            temperatures: vec![0.0, 0.2, 0.4],
            compression_ratio_threshold: Some(2.4),
            log_prob_threshold: Some(-1.5),
            no_speech_threshold: Some(0.9),
            suppress_blank: false,
            suppress_non_speech: false,
            without_timestamps: false,
            max_initial_timestamp: 1.0,
            no_repeat_ngram_size: 0,
            seed: 0,
            max_tokens_per_sec: Some(25.0),
        }
    }

    /// koewa-suite の 2 回目（stt._second_pass_options）。ビームを広げ、温度を最後まで上げ、記号と繰り返しを抑える
    pub fn retry_pass() -> Self {
        Self {
            beam_size: 8,
            temperatures: vec![0.0, 0.2, 0.4, 0.6, 0.8, 1.0],
            log_prob_threshold: Some(-1.0),
            no_speech_threshold: Some(0.6),
            suppress_blank: true,
            suppress_non_speech: true,
            no_repeat_ngram_size: 3,
            ..Self::first_pass()
        }
    }
}

/// 1 つの窓をデコードした結果
#[derive(Debug, Clone)]
pub struct Generation {
    /// 出したトークン（時刻を含む。EOT は含まない）
    pub tokens: Vec<u32>,
    /// tokens のそれぞれの対数確率（聞き取りがあいまいな語を拾う）
    pub token_logprobs: Vec<f32>,
    pub text: String,
    /// faster-whisper と同じ: 対数確率の和 / (トークン数 + 1)
    pub avg_logprob: f64,
    /// プロンプトの <|startoftranscript|> の位置で <|nospeech|> が出る確率
    pub no_speech_prob: f64,
    pub compression_ratio: f64,
    pub temperature: f32,
    /// EOT の前に上限（max_tokens_per_sec かデコーダの長さ）で打ち切った。このときは次の温度でやり直す
    pub truncated: bool,
}

/// デコードの候補 1 本
struct Hypothesis {
    tokens: Vec<u32>,
    /// tokens のそれぞれの対数確率
    logprobs: Vec<f32>,
    /// 対数確率の和（EOT を含む）
    sum: f64,
    /// EOT で終わったか
    ended: bool,
}

/// 対数オッズのフィルタ。どの行（ビーム）にも、それまでに出したトークンを渡して使う
struct LogitFilter {
    /// 常に抑える ID（昇順）
    suppress: Vec<u32>,
    /// 最初に抑える ID（空白と EOT）
    blank: Vec<u32>,
    suppress_blank: bool,
    without_timestamps: bool,
    max_initial_ts: usize,
    no_repeat: usize,
    eot: usize,
    ts_begin: usize,
    no_timestamps: usize,
}

impl LogitFilter {
    fn new(tok: &WhisperTokenizer, opt: &DecodeOptions) -> Result<Self> {
        let mut suppress = if opt.suppress_non_speech { tok.non_speech_tokens()? } else { Vec::new() };
        // faster-whisper の get_suppressed_tokens が必ず足すもの
        suppress.extend([tok.transcribe, tok.translate, tok.sot, tok.sot_prev, tok.sot_lm, tok.no_speech]);
        suppress.sort_unstable();
        suppress.dedup();
        let mut blank = tok.encode(" ")?;
        blank.push(tok.eot);
        Ok(Self {
            suppress,
            blank,
            suppress_blank: opt.suppress_blank,
            without_timestamps: opt.without_timestamps,
            max_initial_ts: (opt.max_initial_timestamp / super::tokens::TIME_PRECISION).round() as usize,
            no_repeat: opt.no_repeat_ngram_size,
            eot: tok.eot as usize,
            ts_begin: tok.timestamp_begin as usize,
            no_timestamps: tok.no_timestamps as usize,
        })
    }

    /// generated: プロンプトのあとに出したトークン
    fn apply(&self, logits: &mut [f32], generated: &[u32]) {
        let ninf = f32::NEG_INFINITY;
        let set = |l: &mut [f32], ids: &[u32]| ids.iter().for_each(|&i| l[i as usize] = ninf);
        if self.suppress_blank && generated.is_empty() {
            set(logits, &self.blank);
        }
        set(logits, &self.suppress);
        if self.without_timestamps {
            logits[self.ts_begin..].fill(ninf);
        } else {
            self.timestamp_rules(logits, generated);
        }
        let n = self.no_repeat;
        if n > 0 && generated.len() + 1 >= n {
            let prefix = &generated[generated.len() + 1 - n..];
            for w in generated.windows(n) {
                if &w[..n - 1] == prefix {
                    logits[w[n - 1] as usize] = ninf;
                }
            }
        }
    }

    /// 時刻は対になって増えていく。最初は時刻（max_initial_ts まで）。時刻の確率の合計が文字のどれよりも高ければ時刻を出す
    fn timestamp_rules(&self, logits: &mut [f32], g: &[u32]) {
        let ninf = f32::NEG_INFINITY;
        let tsb = self.ts_begin;
        logits[self.no_timestamps] = ninf;
        let is_ts = |t: u32| t as usize >= tsb;
        let n = g.len();
        let last_ts = n >= 1 && is_ts(g[n - 1]);
        let penult_ts = n < 2 || is_ts(g[n - 2]);
        if last_ts {
            if penult_ts {
                logits[tsb..].fill(ninf); // 時刻が 2 つ続いたあとは文字
            } else {
                logits[..self.eot].fill(ninf); // 区切りの時刻のあとは、終わりの時刻か EOT
            }
        }
        if let Some(&last) = g.iter().rev().find(|&&t| is_ts(t)) {
            // 時刻は減らない。対の閉じのときだけ同じ時刻を許す
            let lim = if last_ts && !penult_ts { last as usize } else { last as usize + 1 };
            let end = lim.min(logits.len());
            logits[tsb..end].fill(ninf);
        }
        if n == 0 {
            logits[..tsb].fill(ninf);
            let last_allowed = tsb + self.max_initial_ts;
            if last_allowed + 1 < logits.len() {
                logits[last_allowed + 1..].fill(ninf);
            }
        }
        let ts_lse = log_sum_exp(&logits[tsb..]);
        let text_max = logits[..tsb].iter().copied().fold(ninf, f32::max);
        if ts_lse > text_max {
            logits[..tsb].fill(ninf);
        }
    }
}

fn log_sum_exp(x: &[f32]) -> f32 {
    let m = x.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    if m == f32::NEG_INFINITY {
        return m;
    }
    m + x.iter().map(|&v| (v - m).exp()).sum::<f32>().ln()
}

/// 大きい順に k 個の (値, 位置)
fn top_k(x: &[f32], k: usize) -> Vec<(f32, u32)> {
    let mut best: Vec<(f32, u32)> = Vec::with_capacity(k + 1);
    for (i, &v) in x.iter().enumerate() {
        if v == f32::NEG_INFINITY || (best.len() == k && v <= best[k - 1].0) {
            continue;
        }
        let pos = best.partition_point(|&(b, _)| b >= v);
        best.insert(pos, (v, i as u32));
        best.truncate(k);
    }
    best
}

/// zlib で縮めたときの長さの比（faster-whisper の get_compression_ratio。繰り返しが多いほど大きい）
pub fn compression_ratio(text: &str) -> Result<f64> {
    let bytes = text.as_bytes();
    let mut enc = flate2::write::ZlibEncoder::new(Vec::new(), flate2::Compression::default());
    enc.write_all(bytes)?;
    let compressed = enc.finish()?.len();
    Ok(bytes.len() as f64 / compressed.max(1) as f64)
}

/// 再現できる乱数（SplitMix64）
struct Rng(u64);
impl Rng {
    fn uniform(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        (z >> 11) as f64 / (1u64 << 53) as f64 // [0, 1)
    }
}

/// プロンプトを入れたあとの状態（温度を変えてやり直すたびに複製して使う）
struct Primed {
    state: DecoderState,
    /// 最後の位置の対数オッズ
    logits: Vec<f32>,
    no_speech_prob: f64,
    /// 出してよいトークンの数
    max_new: usize,
}

pub struct WindowDecoder<'a> {
    model: &'a Whisper,
    tok: &'a WhisperTokenizer,
    filter: LogitFilter,
    opt: DecodeOptions,
}

impl<'a> WindowDecoder<'a> {
    pub fn new(model: &'a Whisper, tok: &'a WhisperTokenizer, opt: DecodeOptions) -> Result<Self> {
        Ok(Self { model, tok, filter: LogitFilter::new(tok, &opt)?, opt })
    }

    pub fn options(&self) -> &DecodeOptions {
        &self.opt
    }

    /// faster-whisper の get_prompt: [<|startofprev|> ホットワード 前の文] <|startoftranscript|> <|言語|> <|transcribe|> [<|notimestamps|>]。
    /// 返すのはプロンプトと <|startoftranscript|> の位置
    pub fn prompt(&self, hotwords: &[u32], previous: &[u32]) -> (Vec<u32>, usize) {
        let max = self.model.cfg.max_target_positions;
        let half = max / 2;
        let mut p = Vec::new();
        if !hotwords.is_empty() || !previous.is_empty() {
            p.push(self.tok.sot_prev);
            let hot = &hotwords[..hotwords.len().min(half - 1)];
            p.extend_from_slice(hot);
            // faster-whisper はそれぞれ半分までだが、両方が長いと上限を超えるので、前の文をさらに詰める
            // （<|startofprev|>・sot の 3 つ・<|notimestamps|>・出すトークン 1 つぶんを残す）
            let room = max.saturating_sub(hot.len() + 6).min(half - 1);
            p.extend_from_slice(&previous[previous.len().saturating_sub(room)..]);
        }
        let sot_index = p.len();
        p.extend(self.tok.sot_sequence());
        if self.opt.without_timestamps {
            p.push(self.tok.no_timestamps);
        }
        (p, sot_index)
    }

    /// audio: エンコーダの出力 (1, 1500, D)、audio_sec: 窓の中の音声の長さ（秒）
    pub fn generate(&self, audio: &Tensor, prompt: &[u32], sot_index: usize, audio_sec: f64) -> Result<Generation> {
        let mut primed = self.prime(audio, prompt, sot_index)?;
        if let Some(rate) = self.opt.max_tokens_per_sec {
            primed.max_new = primed.max_new.min(TOKEN_BUDGET_BASE + (audio_sec * rate).ceil() as usize);
        }
        let mut all: Vec<Generation> = Vec::new();
        for (attempt, &temp) in self.opt.temperatures.iter().enumerate() {
            let Hypothesis { tokens, logprobs, sum, ended } = if temp > 0.0 {
                self.sample(&primed, temp, self.opt.seed.wrapping_add(attempt as u64))?
            } else {
                self.beam_search(&primed)?
            };
            // faster-whisper は CTranslate2 のスコア（和 / 長さ^penalty）に長さ^penalty を掛けて和に戻すので、長さ 0 なら和は 0 になる。
            // 長さに EOT を含める形も試したが、koewa-suite の会話の録音（短い発話）で平均の対数確率が合わなくなった（比 0.996 → 0.918）
            let n = tokens.len();
            let cum = if n == 0 { 0.0 } else { sum };
            let text = self.tok.decode(&tokens)?.trim().to_string();
            let g = Generation {
                avg_logprob: cum / (n + 1) as f64,
                no_speech_prob: primed.no_speech_prob,
                compression_ratio: compression_ratio(&text)?,
                temperature: temp,
                truncated: !ended,
                tokens,
                token_logprobs: logprobs,
                text,
            };
            let too_repetitive =
                g.truncated || self.opt.compression_ratio_threshold.is_some_and(|t| g.compression_ratio > t);
            let low_logprob = self.opt.log_prob_threshold.is_some_and(|t| g.avg_logprob < t);
            let silence = low_logprob && self.opt.no_speech_threshold.is_some_and(|t| g.no_speech_prob > t);
            if silence || !(too_repetitive || low_logprob) {
                return Ok(g);
            }
            all.push(g);
        }
        let below: Vec<&Generation> = all
            .iter()
            .filter(|g| !g.truncated && self.opt.compression_ratio_threshold.is_none_or(|t| g.compression_ratio <= t))
            .collect();
        let pool: Vec<&Generation> = if below.is_empty() { all.iter().collect() } else { below };
        pool.into_iter()
            .max_by(|a, b| a.avg_logprob.total_cmp(&b.avg_logprob))
            .cloned()
            .ok_or_else(|| anyhow::anyhow!("温度の候補が空"))
    }

    fn prime(&self, audio: &Tensor, prompt: &[u32], sot_index: usize) -> Result<Primed> {
        let mut state = self.model.start(audio)?;
        let ids = Tensor::new(prompt, self.model.device())?.unsqueeze(0)?;
        let h = self.model.decode(&ids, &mut state)?;
        let sot = self.model.logits(&h.narrow(1, sot_index, 1)?)?;
        let no_speech = rows(&softmax(&at(&sot, 0)?)?)?[0][self.tok.no_speech as usize] as f64;
        let last = self.model.logits(&h.narrow(1, prompt.len() - 1, 1)?)?;
        let logits = rows(&at(&last, 0)?)?.remove(0);
        let max_new = self.model.cfg.max_target_positions.saturating_sub(prompt.len());
        Ok(Primed { state, logits, no_speech_prob: no_speech, max_new })
    }

    /// 次のトークンを入れて、各ビームの最後の位置の対数オッズを返す
    fn step(&self, state: &mut DecoderState, last: &[u32]) -> Result<Vec<Vec<f32>>> {
        let ids = Tensor::new(last, self.model.device())?.unsqueeze(1)?;
        let h = self.model.decode(&ids, state)?;
        rows(&at(&self.model.logits(&h)?, 0)?)
    }

    /// 長さ（EOT を含まない）で割ったスコア
    fn score(&self, sum: f64, len: usize) -> f64 {
        sum / (len.max(1) as f64).powf(self.opt.length_penalty as f64)
    }

    /// スコアが一番高い候補。候補が無い（すべてのトークンが抑えられた）ときは、空の打ち切りとして返す（次の温度でやり直す）
    fn best(&self, hs: Vec<Hypothesis>, what: &str) -> Hypothesis {
        let key = |h: &Hypothesis| self.score(h.sum, h.tokens.len());
        hs.into_iter().max_by(|a, b| key(a).total_cmp(&key(b))).unwrap_or_else(|| {
            tracing::warn!("{what}: 候補が無い（すべてのトークンが抑えられた）");
            Hypothesis { tokens: Vec::new(), logprobs: Vec::new(), sum: f64::NEG_INFINITY, ended: false }
        })
    }

    /// 温度 0
    fn beam_search(&self, p: &Primed) -> Result<Hypothesis> {
        let beam = self.opt.beam_size.max(1);
        let max_cand = ((beam as f32 * self.opt.patience).round() as usize).max(1);
        let eot = self.tok.eot;
        let mut state = p.state.clone();
        let mut logits = vec![p.logits.clone()];
        let mut beams: Vec<(Vec<u32>, f64, Vec<f32>)> = vec![(Vec::new(), 0.0, Vec::new())];
        let mut finished: Vec<Hypothesis> = Vec::new();
        for _ in 0..p.max_new {
            let mut cands: Vec<(f64, usize, u32, f32)> = Vec::new();
            for (i, ((toks, lp, _), row)) in beams.iter().zip(logits.iter_mut()).enumerate() {
                self.filter.apply(row, toks);
                // 対数確率 = 対数オッズ − log Σexp。上位を選ぶのは対数オッズのままでよい
                let lse = log_sum_exp(row);
                for (l, t) in top_k(row, beam + 1) {
                    cands.push((lp + (l - lse) as f64, i, t, l - lse));
                }
            }
            // 同点は先に来たもの（ビームの順・確率の順）を優先する
            cands.sort_by(|a, b| b.0.total_cmp(&a.0));
            let (mut next, mut src) = (Vec::new(), Vec::new());
            for &(s, i, t, tlp) in &cands {
                if t == eot {
                    if finished.len() < max_cand {
                        finished.push(Hypothesis { tokens: beams[i].0.clone(), logprobs: beams[i].2.clone(), sum: s, ended: true });
                    }
                } else {
                    let mut seq = beams[i].0.clone();
                    seq.push(t);
                    let mut lps = beams[i].2.clone();
                    lps.push(tlp);
                    next.push((seq, s, lps));
                    src.push(i as u32);
                    if next.len() == beam {
                        break;
                    }
                }
            }
            if finished.len() >= max_cand || next.is_empty() {
                beams = next;
                break;
            }
            state.reorder(&src)?;
            let last: Vec<u32> = next.iter().map(|(s, _, _)| s[s.len() - 1]).collect();
            logits = self.step(&mut state, &last)?;
            beams = next;
        }
        // 終わった候補が足りなければ、続いているビームを確率の高い順に足す（OpenAI の finalize）
        beams.sort_by(|a, b| b.1.total_cmp(&a.1));
        for (tokens, sum, logprobs) in beams {
            if finished.len() >= beam {
                break;
            }
            finished.push(Hypothesis { tokens, logprobs, sum, ended: false });
        }
        Ok(self.best(finished, "ビームサーチ"))
    }

    /// 温度 temp で best_of 本を並べてサンプリングし、スコアが一番高いものを返す
    fn sample(&self, p: &Primed, temp: f32, seed: u64) -> Result<Hypothesis> {
        let n = self.opt.best_of.max(1);
        let eot = self.tok.eot;
        let mut rng = Rng(seed ^ (temp.to_bits() as u64).rotate_left(32));
        let mut state = p.state.clone();
        state.reorder(&vec![0; n])?;
        let mut logits = vec![p.logits.clone(); n];
        let mut seqs: Vec<Vec<u32>> = vec![Vec::new(); n];
        let mut sums = vec![0f64; n];
        let mut lps: Vec<Vec<f32>> = vec![Vec::new(); n];
        let mut done = vec![false; n];
        for _ in 0..p.max_new {
            let mut last = vec![eot; n];
            for i in 0..n {
                if done[i] {
                    continue;
                }
                let row = &mut logits[i];
                self.filter.apply(row, &seqs[i]);
                let t = sample_index(row, temp, &mut rng);
                let tlp = row[t as usize] - log_sum_exp(row);
                sums[i] += tlp as f64;
                if t == eot {
                    done[i] = true;
                } else {
                    seqs[i].push(t);
                    lps[i].push(tlp);
                    last[i] = t;
                }
            }
            if done.iter().all(|&d| d) {
                break;
            }
            logits = self.step(&mut state, &last)?;
        }
        let hs = seqs.into_iter().zip(lps).zip(sums).zip(done).map(|(((tokens, logprobs), sum), ended)| Hypothesis { tokens, logprobs, sum, ended });
        Ok(self.best(hs.collect(), "サンプリング"))
    }
}

/// softmax(logits / temp) から 1 つ選ぶ
fn sample_index(logits: &[f32], temp: f32, rng: &mut Rng) -> u32 {
    let m = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let w: Vec<f64> = logits.iter().map(|&v| (((v - m) / temp) as f64).exp()).collect();
    let total: f64 = w.iter().sum();
    let mut r = rng.uniform() * total;
    for (i, &x) in w.iter().enumerate() {
        if x > 0.0 {
            if r < x {
                return i as u32;
            }
            r -= x;
        }
    }
    // 丸めで最後まで来たら、確率が 0 でない最後のもの
    w.iter().rposition(|&x| x > 0.0).unwrap_or(0) as u32
}

#[cfg(test)]
mod tests {
    use super::*;

    fn filter(without_timestamps: bool) -> LogitFilter {
        // 語彙 20: 0..10 が文字、10 が EOT、11..15 が特殊、15 が <|notimestamps|>、16.. が時刻
        LogitFilter {
            suppress: vec![12],
            blank: vec![1, 10],
            suppress_blank: true,
            without_timestamps,
            max_initial_ts: 2,
            no_repeat: 0,
            eot: 10,
            ts_begin: 16,
            no_timestamps: 15,
        }
    }

    fn allowed(l: &[f32]) -> Vec<usize> {
        l.iter().enumerate().filter(|(_, v)| v.is_finite()).map(|(i, _)| i).collect()
    }

    #[test]
    fn first_token_is_an_early_timestamp() {
        let mut l = vec![0f32; 20];
        filter(false).apply(&mut l, &[]);
        assert_eq!(allowed(&l), vec![16, 17, 18]);
    }

    #[test]
    fn timestamps_pair_and_do_not_decrease() {
        let f = filter(false);
        // 時刻 1 つのあと（区切り）: 文字は出せない。EOT・特殊トークン・同じかそれより後の時刻
        // （EOT の対数オッズを上げておく。時刻の確率の合計の方が大きいと EOT も抑えられる）
        let mut l = vec![0f32; 20];
        l[10] = 3.0;
        f.apply(&mut l, &[17, 3, 18]);
        assert_eq!(allowed(&l), vec![10, 11, 13, 14, 18, 19]);
        // 時刻が 2 つ続いたあと: 文字か EOT
        let mut l = vec![0f32; 20];
        l[3] = 5.0;
        f.apply(&mut l, &[17, 3, 18, 18]);
        assert_eq!(allowed(&l), vec![0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 14]);
    }

    #[test]
    fn timestamp_mass_beats_text() {
        let mut l = vec![0f32; 20];
        l[3] = 1.0; // 文字の最大
        l[18] = 0.9;
        l[19] = 0.9; // 時刻の合計の確率は文字のどれよりも大きい
        filter(false).apply(&mut l, &[16, 3]);
        // 16 は前の時刻より前なので出せない
        assert_eq!(allowed(&l), vec![17, 18, 19]);
    }

    #[test]
    fn without_timestamps_suppresses_them() {
        let mut l = vec![0f32; 20];
        filter(true).apply(&mut l, &[3]);
        assert_eq!(allowed(&l), vec![0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 14, 15]);
    }

    #[test]
    fn no_repeat_ngram_blocks_the_repeat() {
        let mut f = filter(true);
        f.no_repeat = 3;
        let mut l = vec![0f32; 20];
        // 1 2 3 1 2 のあとに 3 を出すと「1 2 3」が 2 回になる
        f.apply(&mut l, &[1, 2, 3, 1, 2]);
        assert!(l[3].is_infinite());
        assert!(l[4].is_finite());
    }

    #[test]
    fn top_k_keeps_order() {
        let x = [0.1, 3.0, f32::NEG_INFINITY, 2.0, 3.0, -1.0];
        assert_eq!(top_k(&x, 3), vec![(3.0, 1), (3.0, 4), (2.0, 3)]);
    }

    #[test]
    fn compression_ratio_grows_with_repetition() {
        assert_eq!(compression_ratio("").unwrap(), 0.0);
        let plain = compression_ratio("今日は特に目的を決めずに思いついたことを話します").unwrap();
        let loop_ = compression_ratio(&"あなたは".repeat(30)).unwrap();
        assert!(plain < 2.4 && loop_ > 2.4, "{plain} {loop_}");
    }
}
