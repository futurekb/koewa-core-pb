//! Whisper のトークン化（HF の tokenizer.json）と特殊トークンの ID。
//! 特殊トークンの ID は名前で引く（モデルによって番号がずれるため。large-v3 系は語彙が 51866）。

use anyhow::{Result, anyhow};
use std::path::Path;
use tokenizers::Tokenizer;

/// 時刻のトークン 1 つぶんの秒数
pub const TIME_PRECISION: f64 = 0.02;

pub struct WhisperTokenizer {
    tok: Tokenizer,
    pub eot: u32,
    pub sot: u32,
    pub sot_prev: u32,
    pub sot_lm: u32,
    pub transcribe: u32,
    pub translate: u32,
    pub no_speech: u32,
    pub no_timestamps: u32,
    /// <|0.00|>。これ以上の ID は時刻
    pub timestamp_begin: u32,
    /// 言語のトークン（<|ja|> など）
    pub language: u32,
}

impl WhisperTokenizer {
    /// path: tokenizer.json、language: "ja" など
    pub fn from_file(path: &Path, language: &str) -> Result<Self> {
        let tok = Tokenizer::from_file(path).map_err(|e| anyhow!("{}: {e}", path.display()))?;
        let id = |s: &str| tok.token_to_id(s).ok_or_else(|| anyhow!("{}: {s} が無い", path.display()));
        Ok(Self {
            eot: id("<|endoftext|>")?,
            sot: id("<|startoftranscript|>")?,
            sot_prev: id("<|startofprev|>")?,
            sot_lm: id("<|startoflm|>")?,
            transcribe: id("<|transcribe|>")?,
            translate: id("<|translate|>")?,
            no_speech: id("<|nospeech|>")?,
            no_timestamps: id("<|notimestamps|>")?,
            timestamp_begin: id("<|0.00|>")?,
            language: id(&format!("<|{language}|>"))?,
            tok,
        })
    }

    /// 特殊トークンを付けずに ID にする
    pub fn encode(&self, text: &str) -> Result<Vec<u32>> {
        Ok(self.tok.encode(text, false).map_err(|e| anyhow!("トークン化: {e}"))?.get_ids().to_vec())
    }

    /// 文字の ID（EOT より小さいもの）だけを文字列に戻す。時刻や特殊トークンは捨てる
    pub fn decode(&self, ids: &[u32]) -> Result<String> {
        let text: Vec<u32> = ids.iter().copied().filter(|&t| t < self.eot).collect();
        self.tok.decode(&text, false).map_err(|e| anyhow!("トークンを戻す: {e}"))
    }

    /// <|startoftranscript|> <|言語|> <|transcribe|>
    pub fn sot_sequence(&self) -> [u32; 3] {
        [self.sot, self.language, self.transcribe]
    }

    pub fn vocab_size(&self) -> usize {
        self.tok.get_vocab_size(true)
    }

    /// 話し言葉でない記号（♪・かっこ・話者名の [ ] など）のトークン。faster-whisper の non_speech_tokens と同じ選び方
    pub fn non_speech_tokens(&self) -> Result<Vec<u32>> {
        let mut symbols: Vec<String> = "\"#()*+/:;<=>@[\\]^_`{|}~「」『』".chars().map(String::from).collect();
        symbols.extend(
            "<< >> <<< >>> -- --- -( -[ (' (\" (( )) ((( ))) [[ ]] {{ }} ♪♪ ♪♪♪".split(' ').map(String::from),
        );
        // 1 トークンにならないときは最初のトークンを抑える（U+2640〜267F は 3 バイトの頭 2 バイトが同じなので安全）
        let misc: Vec<String> = "♩♪♫♬♭♮♯".chars().map(String::from).collect();
        let first = |s: &str| -> Result<Option<u32>> { Ok(self.encode(s)?.first().copied()) };
        let mut out: Vec<u32> = [first(" -")?, first(" '")?].into_iter().flatten().collect();
        for (s, is_misc) in symbols.iter().map(|s| (s, false)).chain(misc.iter().map(|s| (s, true))) {
            for t in [self.encode(s)?, self.encode(&format!(" {s}"))?] {
                if (t.len() == 1 || is_misc) && !t.is_empty() {
                    out.push(t[0]);
                }
            }
        }
        out.sort_unstable();
        out.dedup();
        Ok(out)
    }
}
