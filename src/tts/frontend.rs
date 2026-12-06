//! TTS の入口: 文字列の正規化とトークン化。
//! 元: koewa-suite/irodori_tts/text_normalization.py（normalize_text）と tokenizer.py（batch_encode）。
//! トークナイザは checkpoint の text_tokenizer_repo（v3 は llm-jp/llm-jp-3-150m）の tokenizer.json をそのまま読む。

use anyhow::{Result, bail};
use regex::Regex;
use std::path::Path;
use std::sync::LazyLock;
use unicode_normalization::UnicodeNormalization;

/// 文字列のまま置き換えるもの（順番も元と同じ）
const SIMPLE_REPLACE: [(&str, &str); 10] = [
    ("\t", ""),
    ("[n]", ""),
    (r"\[n\]", ""),
    ("\u{3000}", ""),
    ("？", "?"),
    ("！", "!"),
    ("♥", "♡"),
    ("●", "○"),
    ("◯", "○"),
    ("〇", "○"),
];

/// 正規表現で置き換えるもの（順番も元と同じ）
static REGEX_REPLACE: LazyLock<Vec<(Regex, &'static str)>> = LazyLock::new(|| {
    [
        (r"[;▼♀♂《》≪≫①②③④⑤⑥]", ""),
        (r"[\u{02d7}\u{2010}-\u{2015}\u{2043}\u{2212}\u{23af}\u{23e4}\u{2500}\u{2501}\u{2e3a}\u{2e3b}]", ""),
        (r"[\u{ff5e}\u{301c}]", "ー"),
        (r"…{3,}", "……"),
    ]
    .into_iter()
    .map(|(p, r)| (Regex::new(p).expect("固定の正規表現"), r))
    .collect()
});

/// 外側を囲むかっこの組
const BRACKET_PAIRS: [(char, char); 5] = [('「', '」'), ('『', '』'), ('（', '）'), ('【', '】'), ('(', ')')];

/// 文全体を囲むかっこを外す（入れ子も外側から順に）。「a」「b」のように別々に閉じるものは外さない。
pub fn strip_outer_brackets(text: &str) -> String {
    let mut chars: Vec<char> = text.chars().collect();
    while chars.len() >= 2 {
        let (start, end) = (chars[0], chars[chars.len() - 1]);
        let Some(&(_, close)) = BRACKET_PAIRS.iter().find(|(o, _)| *o == start) else { break };
        if close != end {
            break;
        }
        let mut depth = 0i64;
        let mut enclosing_all = true;
        for (i, &c) in chars.iter().enumerate() {
            if c == start {
                depth += 1;
            } else if c == end {
                depth -= 1;
            }
            if depth == 0 && i < chars.len() - 1 {
                enclosing_all = false;
                break;
            }
        }
        if !(enclosing_all && depth == 0) {
            break;
        }
        chars = chars[1..chars.len() - 1].to_vec();
    }
    chars.into_iter().collect()
}

/// normalize_text と同じ（前後の空白は残す。合成の入口では prepare_text で落とす）
pub fn normalize_text(text: &str) -> String {
    let mut t = text.to_string();
    for (old, new) in SIMPLE_REPLACE {
        t = t.replace(old, new);
    }
    for (re, new) in REGEX_REPLACE.iter() {
        t = re.replace_all(&t, *new).into_owned();
    }
    let t: String = strip_outer_brackets(&t).nfkc().collect();
    t.replace("...", "…").replace("..", "…")
}

/// 合成に渡す文: 正規化して前後の空白を落とす（inference_runtime.py の synthesize と同じ）。空になったらエラー。
pub fn prepare_text(text: &str) -> Result<String> {
    let t = normalize_text(text).trim_matches(is_python_space).to_string();
    if t.is_empty() {
        bail!("正規化したら文が空になった: {text:?}");
    }
    Ok(t)
}

/// Python の str.strip() が落とす文字（Unicode の空白に加えて、区切り文字 U+001C〜U+001F）
fn is_python_space(c: char) -> bool {
    c.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&c)
}

/// 右詰めの固定長に揃えたトークン列
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EncodedText {
    pub ids: Vec<u32>,
    /// 本物のトークンが 1、PAD が 0
    pub mask: Vec<u8>,
}

/// テキスト条件用のトークナイザ（tokenizer.py の PretrainedTextTokenizer、add_bos=True）
pub struct TextTokenizer {
    inner: tokenizers::Tokenizer,
    bos_id: u32,
    pad_id: u32,
}

impl TextTokenizer {
    /// dir: tokenizer.json と tokenizer_config.json のあるフォルダ（HF のスナップショット）
    pub fn from_dir(dir: &Path) -> Result<Self> {
        let mut inner = tokenizers::Tokenizer::from_file(dir.join("tokenizer.json"))
            .map_err(|e| anyhow::anyhow!("tokenizer.json を読めない（{}）: {e}", dir.display()))?;
        // 長さ揃えは batch_encode と同じ手順で自分で行う
        inner.with_truncation(None).map_err(|e| anyhow::anyhow!("{e}"))?;
        inner.with_padding(None);
        let cfg: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(dir.join("tokenizer_config.json"))?)?;
        let id_of = |key: &str| -> Result<u32> {
            // 文字列か {"content": ...} のどちらか
            let tok = cfg[key].as_str().or_else(|| cfg[key]["content"].as_str());
            let tok = tok.ok_or_else(|| anyhow::anyhow!("tokenizer_config.json に {key} が無い"))?;
            inner.token_to_id(tok).ok_or_else(|| anyhow::anyhow!("{key} {tok:?} が語彙に無い"))
        };
        let bos_id = id_of("bos_token")?;
        // pad が無いときは eos を使う（tokenizer.py と同じ）
        let pad_id = id_of("pad_token").or_else(|_| id_of("eos_token"))?;
        Ok(Self { inner, bos_id, pad_id })
    }

    /// 語彙数（len(tokenizer) と同じく追加トークンも数える）
    pub fn vocab_size(&self) -> usize {
        self.inner.get_vocab_size(true)
    }

    /// batch_encode([text], max_length) の1行分: 先頭に BOS、本文は max_length-1 で切り、PAD で右を埋める
    pub fn encode(&self, text: &str, max_length: usize) -> Result<EncodedText> {
        if max_length == 0 {
            bail!("max_length は 1 以上");
        }
        let enc = self.inner.encode(text, false).map_err(|e| anyhow::anyhow!("トークン化に失敗: {e}"))?;
        let body: Vec<u32> = enc.get_ids().iter().copied().take(max_length - 1).collect();
        let mut ids = Vec::with_capacity(max_length);
        let mut mask = Vec::with_capacity(max_length);
        ids.push(self.bos_id);
        mask.push(1);
        ids.extend_from_slice(&body);
        mask.extend(std::iter::repeat_n(1, body.len()));
        ids.resize(max_length, self.pad_id);
        mask.resize(max_length, 0);
        Ok(EncodedText { ids, mask })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn simple_and_regex_replacements() {
        assert_eq!(normalize_text("こんにちは？\t元気！"), "こんにちは?元気!");
        assert_eq!(normalize_text("ちょっと～待って〜"), "ちょっとー待ってー");
        assert_eq!(normalize_text("えっ………"), "えっ……");
        assert_eq!(normalize_text("あ―い−う"), "あいう");
        assert_eq!(normalize_text("●◯〇"), "○○○");
        assert_eq!(normalize_text("全角　スペース"), "全角スペース");
    }

    #[test]
    fn nfkc_and_dots() {
        // 半角カナ・全角英数は NFKC で揃う。「...」「..」は「…」になる
        assert_eq!(normalize_text("ｱｲｳ ＡＢＣ１２３"), "アイウ ABC123");
        assert_eq!(normalize_text("えー...そう.."), "えー…そう…");
    }

    #[test]
    fn outer_brackets() {
        assert_eq!(strip_outer_brackets("「こんにちは」"), "こんにちは");
        assert_eq!(strip_outer_brackets("「『入れ子』」"), "入れ子");
        assert_eq!(strip_outer_brackets("「a」と「b」"), "「a」と「b」");
        assert_eq!(strip_outer_brackets("(笑)"), "笑");
        assert_eq!(strip_outer_brackets("「"), "「");
        assert_eq!(strip_outer_brackets("「閉じない"), "「閉じない");
    }

    #[test]
    fn prepare_rejects_empty() {
        assert!(prepare_text("　\t").is_err());
        assert_eq!(prepare_text("  やあ  ").unwrap(), "やあ");
    }
}
