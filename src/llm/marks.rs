//! 返答の文頭に LLM が付ける感情の印（koewa-suite の voice_suite/remote/emotion_marks.py の移植）。
//! - 印は `[[fear]]`／`[[sad]]` の形で、その文 1 つにだけ効く（scope_marks と同じく、文末で閉じる）。
//! - 印は合成用テキスト・画面・履歴・記憶のどれにも残さない。extract_marks が返答を受け取った所で
//!   印（と、ほかの完全な `[[ ]]` タグ）をすべて剥がし、感情と効く範囲（文字位置）だけを返す。
//! - ストリーム用には MarkFilter（印が断片に割れても漏らさない）も移した。
//! - 感情の反映先は、いまの SynthOptions にあるものだけ: duration_scale（話速）と、チャンク間の間の倍率。
//!   ピッチや感情 ID のような実体の無いパラメータは作らない（将来足すときは effect を差し替える）。
//! - psyche の mood（相手の発言から検出する側）とは別物。こちらは「AI が自分の返答に付けた印」。

use regex::Regex;
use std::sync::LazyLock;

/// LLM が付けてよい感情（koewa-suite の MARK_EMOTIONS。声のバンクがあるもの）
pub const MARK_EMOTIONS: [&str; 2] = ["fear", "sad"];
/// 印の効く範囲の終わりに付ける印（koewa-suite の RESET_TAG。scope_marks の出力用）
pub const RESET_TAG: &str = "[[reset]]";
/// プロンプトに足す印のルール（koewa-suite の MARK_RULE と同じ文言）
pub const MARK_RULE: &str = "- 本当に怖い場面・悲しい場面を話す文にだけ、その文の頭に [[fear]] か [[sad]] を付ける（声がその文だけ怖そう・悲しそうになる）。1回の返事で多くて2文。「怖い話する？」のように話題として言うだけの文、謝る文、ほかの気持ちの文には付けない。ほかの [[ ]] は書かない。";

static MARK_RE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"\[\[\s*(fear|sad)\s*\]\]").expect("regex"));
/// koewa-suite の speech_control._TAG_RE と同じ（完全なタグ）
static TAG_RE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"\[\[([^\[\]\n]{0,300})\]\]").expect("regex"));
/// koewa-suite の speech_control._PENDING_TAG_RE と同じ（書きかけのタグ）
static PENDING_TAG_RE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"\[(\[[^\[\]\n]{0,300})?$").expect("regex"));
/// koewa-suite の _SENTENCE_END_RE と同じ（文末と、その後ろの閉じかっこ）
static SENTENCE_END_RE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"[。！？!?…]+[」』）)]*").expect("regex"));

/// 印の感情
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Emotion {
    Fear,
    Sad,
}

impl Emotion {
    pub fn name(&self) -> &'static str {
        match self {
            Emotion::Fear => "fear",
            Emotion::Sad => "sad",
        }
    }

    fn from_name(name: &str) -> Option<Self> {
        match name {
            "fear" => Some(Emotion::Fear),
            "sad" => Some(Emotion::Sad),
            _ => None,
        }
    }
}

/// 抽出した印 1 つ。start..end は、印を剥がしたあとの文での文字位置（その文の範囲）
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EmotionMark {
    pub emotion: Emotion,
    pub start: usize,
    pub end: usize,
}

/// extract_marks の結果: 印を剥がした文と、抽出した印
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct MarkedReply {
    pub text: String,
    pub marks: Vec<EmotionMark>,
}

/// 文 chars の from 以後で、文末（続く印と閉じかっこを含む）の直後の位置。文末が無ければ最後
fn sentence_end_chars(chars: &[char], from: usize) -> usize {
    let mut i = from;
    while i < chars.len() && !"。！？!?…".contains(chars[i]) {
        i += 1;
    }
    if i >= chars.len() {
        return chars.len();
    }
    while i < chars.len() && "。！？!?…".contains(chars[i]) {
        i += 1;
    }
    while i < chars.len() && "」』）)".contains(chars[i]) {
        i += 1;
    }
    i
}

/// 返答から印を抽出して剥がす。完全な `[[ ]]` タグは感情の印でなくても剥がす
/// （koewa-suite の strip_tags と同じ保証: 印は合成・画面・履歴・記憶に残らない）。
/// 印の効く範囲はその文だけ（scope_marks と同じ）。前の印の文の中にある印は数えない。
/// 書きかけ（閉じていない）タグは koewa-suite と同じく剥がさない。
pub fn extract_marks(text: &str) -> MarkedReply {
    if !text.contains("[[") {
        return MarkedReply { text: text.to_string(), marks: Vec::new() };
    }
    let mut cleaned = String::new();
    let mut found: Vec<(usize, Emotion)> = Vec::new();
    let mut cursor = 0usize;
    for m in TAG_RE.find_iter(text) {
        cleaned.push_str(&text[cursor..m.start()]);
        if let Some(cap) = MARK_RE.captures(m.as_str())
            && let Some(emotion) = Emotion::from_name(&cap[1])
        {
            found.push((cleaned.chars().count(), emotion));
        }
        cursor = m.end();
    }
    cleaned.push_str(&text[cursor..]);
    let chars: Vec<char> = cleaned.chars().collect();
    let mut marks: Vec<EmotionMark> = Vec::new();
    for (pos, emotion) in found {
        if marks.last().is_some_and(|last| pos >= last.start && pos < last.end) {
            continue; // 前の印の文の中にある印は数えない
        }
        let end = sentence_end_chars(&chars, pos);
        if chars[pos..end].iter().collect::<String>().trim().is_empty() {
            continue; // 文が空なら印だけ落ちる（koewa-suite の scope_marks と同じ）
        }
        marks.push(EmotionMark { emotion, start: pos, end });
    }
    MarkedReply { text: cleaned, marks }
}

/// 文字位置 pos が印の範囲の中なら、その感情
pub fn emotion_at(marks: &[EmotionMark], pos: usize) -> Option<Emotion> {
    marks.iter().find(|m| m.start <= pos && pos < m.end).map(|m| m.emotion)
}

/// 完全なタグをすべて除く（koewa-suite の speech_control.strip_tags）
pub fn strip_tags(text: &str) -> String {
    if text.contains("[[") { TAG_RE.replace_all(text, "").into_owned() } else { text.to_string() }
}

/// 書きかけのタグを分ける（koewa-suite の speech_control.split_pending_tag）。
/// 返り値は（出してよい前半, 抱える後半）
pub fn split_pending_tag(text: &str) -> (String, String) {
    match PENDING_TAG_RE.find(text) {
        Some(m) => (text[..m.start()].to_string(), text[m.start()..].to_string()),
        None => (text.to_string(), String::new()),
    }
}

/// 印の範囲を `[[reset]]` で閉じた形にする（koewa-suite の scope_marks）。
/// 読み上げ側のタグ解析に渡す形。印の無い文・ほかのタグはそのまま
pub fn scope_marks(text: &str) -> String {
    if !text.contains("[[") {
        return text.to_string();
    }
    let mut out = String::new();
    let mut pos = 0usize;
    for m in MARK_RE.find_iter(text) {
        if m.start() < pos {
            continue; // 前の印の文の中
        }
        let emotion = MARK_RE.captures(m.as_str()).map(|c| c[1].to_string()).unwrap_or_default();
        out.push_str(&text[pos..m.start()]);
        let after = m.end();
        let end = SENTENCE_END_RE.find_at(text, after).map_or(text.len(), |e| e.end());
        let sentence = strip_tags(&text[after..end]);
        if !sentence.trim().is_empty() {
            out.push_str(&format!("[[{emotion}]]{sentence}{RESET_TAG}"));
        }
        pos = end;
    }
    out.push_str(&text[pos..]);
    out
}

/// 断片を入れると、印を除いた断片が出る MarkFilter（koewa-suite の emotion_marks.MarkFilter）。
/// 印が断片に割れたときは、閉じるまで抱える
pub struct MarkFilter {
    held: String,
}

impl Default for MarkFilter {
    fn default() -> Self {
        Self::new()
    }
}

impl MarkFilter {
    pub fn new() -> Self {
        Self { held: String::new() }
    }

    pub fn feed(&mut self, piece: &str) -> String {
        let buf = format!("{}{}", self.held, piece);
        let (ready, held) = split_pending_tag(&buf);
        self.held = held;
        strip_tags(&ready)
    }

    pub fn finish(&mut self) -> String {
        strip_tags(&std::mem::take(&mut self.held))
    }
}

/// 感情 → 合成パラメータへの変換（第一段階は duration_scale と間の倍率だけ）
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EmotionEffect {
    /// SynthOptions::duration_scale に掛ける倍率（1 より大きいと遅くなる）
    pub duration_scale: f64,
    /// チャンク間の間の長さに掛ける倍率
    pub pause_scale: f64,
}

impl Default for EmotionEffect {
    fn default() -> Self {
        Self { duration_scale: 1.0, pause_scale: 1.0 }
    }
}

/// 感情の反映（値の目安は実機で聞いて調整する。大きくしすぎない）
pub fn effect(emotion: Option<Emotion>) -> EmotionEffect {
    match emotion {
        None => EmotionEffect::default(),
        // 悲しい文は、少し遅く・間を長めに
        Some(Emotion::Sad) => EmotionEffect { duration_scale: 1.15, pause_scale: 1.3 },
        // 怖い文は、速さはほぼそのまま・間を長めに
        Some(Emotion::Fear) => EmotionEffect { duration_scale: 1.05, pause_scale: 1.4 },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn marks_are_extracted_scoped_and_stripped() {
        let r = extract_marks("[[sad]]ごめんね、言いすぎた。[[fear]]その夜、誰もいないはずの部屋から音がしたの。ふつうの文だよ。");
        assert_eq!(r.text, "ごめんね、言いすぎた。その夜、誰もいないはずの部屋から音がしたの。ふつうの文だよ。");
        assert!(!r.text.contains("[["));
        assert_eq!(r.marks.len(), 2);
        assert_eq!(r.marks[0].emotion, Emotion::Sad);
        let chars: Vec<char> = r.text.chars().collect();
        let s0: String = chars[r.marks[0].start..r.marks[0].end].iter().collect();
        let s1: String = chars[r.marks[1].start..r.marks[1].end].iter().collect();
        assert_eq!(s0, "ごめんね、言いすぎた。");
        assert_eq!(s1, "その夜、誰もいないはずの部屋から音がしたの。");
        assert_eq!(emotion_at(&r.marks, r.marks[1].start), Some(Emotion::Fear));
        assert_eq!(emotion_at(&r.marks, chars.len() - 1), None, "印の無い文には効かない");
    }

    #[test]
    fn other_and_unknown_tags_are_stripped_too() {
        let r = extract_marks("あのね、[[reset]]うん。[[何か]]それと [[ joy ]] これ。");
        assert_eq!(r.text, "あのね、うん。それと  これ。");
        assert!(r.marks.is_empty());
    }

    #[test]
    fn mark_only_reply_and_plain_reply() {
        let r = extract_marks("[[sad]]");
        assert_eq!(r.text, "");
        assert!(r.marks.is_empty(), "文が無ければ印も落ちる");
        let plain = extract_marks("ふつうの返事だよ。");
        assert_eq!(plain.text, "ふつうの返事だよ。");
        assert!(plain.marks.is_empty());
    }

    #[test]
    fn mark_inside_a_marked_sentence_is_ignored() {
        let r = extract_marks("[[sad]]悲しい[[fear]]話だよ。次の文。");
        assert_eq!(r.text, "悲しい話だよ。次の文。");
        assert_eq!(r.marks.len(), 1);
        assert_eq!(r.marks[0].emotion, Emotion::Sad);
    }

    #[test]
    fn scope_marks_closes_each_marked_sentence() {
        assert_eq!(scope_marks("[[sad]]悲しい話。次は明るい話。"), "[[sad]]悲しい話。[[reset]]次は明るい話。");
        assert_eq!(scope_marks("印は無いよ。"), "印は無いよ。");
    }

    #[test]
    fn filter_holds_a_mark_split_across_pieces() {
        let mut f = MarkFilter::new();
        assert_eq!(f.feed("[[sa"), "");
        assert_eq!(f.feed("d]]ごめんね。"), "ごめんね。");
        assert_eq!(f.feed("つぎは[[fe"), "つぎは");
        assert_eq!(f.feed("ar]]こわい。"), "こわい。");
        assert_eq!(f.finish(), "");
        let mut g = MarkFilter::new();
        assert_eq!(g.feed("印なしの文。"), "印なしの文。");
        assert_eq!(g.finish(), "");
    }

    #[test]
    fn effects_are_modest_and_neutral_is_identity() {
        assert_eq!(effect(None), EmotionEffect::default());
        assert!(effect(Some(Emotion::Sad)).duration_scale > 1.0 && effect(Some(Emotion::Sad)).pause_scale > 1.0);
        assert!(effect(Some(Emotion::Fear)).pause_scale > effect(Some(Emotion::Sad)).pause_scale);
        for e in [Emotion::Fear, Emotion::Sad] {
            let f = effect(Some(e));
            assert!(f.duration_scale <= 1.3 && f.pause_scale <= 1.5, "大げさにしない");
        }
    }
}
