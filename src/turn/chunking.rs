//! 返答の文を、合成に回すかたまりに分ける（koewa-suite の irodori_tts/text_chunking.py の plan_known_text_chunks と同じ規則）。
//! 返答は LLM が最後まで作ってから合成するので、全文が分かっている前提で分ける。
//! - 1 つ目は早めに切る（16 文字以上進んだ最初の文末か読点。40 文字まで）。最初の音を早く出すため。
//! - 2 つ目からは文ごとに 80 文字まで足していく。
//! - 16 文字未満のかたまりは単独で合成しない（単独だと声の高さ・話速が前後とずれる。koewa-suite の計測）。
//! - 切る位置は、文末 → 読点 → 空白 → 単語の途中でない文字種の変わり目の順に選ぶ（食|べる のようには切らない）。
//!
//! 文字の数え方は Python と同じく 1 文字 = 1 コードポイント。
//! かたまりには、直前の区切り記号の種別（PauseKind）も持たせる。間の長さそのものは置かず、
//! 呼び出し側が PauseConfig（設定）と感情の倍率から決める（無音は Player のキューに積む。talk.rs）。

const SENTENCE_ENDERS: &str = "。！？!?…‥";
const OPENERS: &str = "「『（(［[｛{〈《【〔“‘";
const CLOSERS: &str = "」』）)］]｝}〉》】〕”’";
const SOFT_BREAKS: &str = "、，,；;：:";
/// 数字をまとめる・区切る記号（1,234 / 12.5）
const NUMBER_SEPARATORS: &str = ",，、.．";
/// かたまりの先頭に来てはいけない文字（前の文字に属する）
const NO_LEAD: &str = concat!(
    "」』）)］]｝}〉》】〕”’",
    "。、，．,！？!?…‥・;；:：",
    "ーゝゞヽヾ々゛゜",
    "ぁぃぅぇぉっゃゅょゎヵヶァィゥェォッャュョヮ"
);
/// これより短い残りは、前のかたまりに付ける（2〜3 文字だけの合成は不自然になる）
const MIN_TAIL_CHARS: usize = 6;
/// 全文が分かっているとき、これより短いかたまりは単独で合成しない
pub const KNOWN_TEXT_MIN_CHUNK_CHARS: usize = 16;
/// 1 つ目は、最初の区切りで切るが、これより後ろにはしない
pub const KNOWN_TEXT_FIRST_MAX_CHARS: usize = 40;
/// 2 つ目からのかたまりの文字数の目安（koewa-suite の READ_CHUNK_CHARS）
pub const CHUNK_MAX_CHARS: usize = 80;

/// かたまりの直前の区切り記号の種別（そのあとに置く間の目安）
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PauseKind {
    /// 読点「、」
    Comma,
    /// 句点「。」と改行
    Sentence,
    /// 「！」「？」
    Exclamation,
    /// 「…」「‥」と「ーー」
    Ellipsis,
}

/// 区切りごとの間の長さ（ms。設定で変えられる。既定は Issue #104 の案の中間）
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PauseConfig {
    pub comma_ms: u32,
    pub sentence_ms: u32,
    pub exclamation_ms: u32,
    pub ellipsis_ms: u32,
}

impl Default for PauseConfig {
    fn default() -> Self {
        Self { comma_ms: 160, sentence_ms: 320, exclamation_ms: 380, ellipsis_ms: 650 }
    }
}

impl PauseConfig {
    pub fn ms(&self, kind: PauseKind) -> u32 {
        match kind {
            PauseKind::Comma => self.comma_ms,
            PauseKind::Sentence => self.sentence_ms,
            PauseKind::Exclamation => self.exclamation_ms,
            PauseKind::Ellipsis => self.ellipsis_ms,
        }
    }
}

/// 計画したかたまり 1 つ。pause は直前の区切りの種別（最後のかたまりは None）
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PlannedChunk {
    pub text: String,
    pub pause: Option<PauseKind>,
}

impl PlannedChunk {
    /// このかたまりのあとに置く間（ms）。倍率は感情の反映（marks::effect の pause_scale）
    pub fn pause_ms(&self, cfg: &PauseConfig, scale: f64) -> u32 {
        self.pause.map_or(0, |k| (cfg.ms(k) as f64 * scale).round() as u32)
    }
}

/// 文の終わりの記号（閉じかっこは除いて見る）から間の種別を決める。区切りで終わっていなければ None
fn pause_kind(text: &str) -> Option<PauseKind> {
    let t: Vec<char> = text.chars().collect();
    let mut end = t.len();
    while end > 0 && CLOSERS.contains(t[end - 1]) {
        end -= 1;
    }
    if end == 0 {
        return None;
    }
    let last = t[end - 1];
    if last == '…' || last == '‥' || (last == 'ー' && end >= 2 && t[end - 2] == 'ー') {
        return Some(PauseKind::Ellipsis);
    }
    if last == '！' || last == '？' || last == '!' || last == '?' {
        return Some(PauseKind::Exclamation);
    }
    if last == '。' || last == '\n' {
        return Some(PauseKind::Sentence);
    }
    if SOFT_BREAKS.contains(last) {
        return Some(PauseKind::Comma);
    }
    None
}

#[derive(PartialEq, Eq, Clone, Copy)]
enum Class {
    Word,
    Kata,
    Kana,
    Kanji,
    Other,
}

fn class(c: char) -> Class {
    match c {
        '0'..='9' | 'A'..='Z' | 'a'..='z' | '０'..='９' | 'Ａ'..='Ｚ' | 'ａ'..='ｚ' => Class::Word,
        'ァ'..='ヺ' | 'ー' => Class::Kata,
        'ぁ'..='ゟ' => Class::Kana,
        '一'..='鿿' | '々' => Class::Kanji,
        _ => Class::Other,
    }
}

fn is_word(c: char) -> bool {
    class(c) == Class::Word
}

/// Python の str.isdigit に近いもの（数字の文字）
fn is_digit(c: char) -> bool {
    c.is_numeric()
}

/// t[i-1] と t[i] の間で、単語を割らずに切れるか
fn is_safe_break(t: &[char], i: usize) -> bool {
    if i == 0 || i >= t.len() {
        return false;
    }
    let (prev, next) = (t[i - 1], t[i]);
    if NO_LEAD.contains(next) || OPENERS.contains(prev) {
        return false;
    }
    if prev.is_whitespace() {
        return true;
    }
    if is_digit(prev) {
        return false; // 数と単位・助数詞を離さない（100|円）
    }
    if NUMBER_SEPARATORS.contains(prev) && i >= 2 && is_digit(t[i - 2]) && is_digit(next) {
        return false; // 1 つの数の中（1,|234・12.|5）
    }
    let (before, after) = (class(prev), class(next));
    if before == after && before != Class::Other {
        return false; // 同じ文字種の中（インフ|ラ・東京|都・しか|し）
    }
    !(before == Class::Kanji && after == Class::Kana) // 送り仮名（食|べる）
}

fn is_soft_break(t: &[char], i: usize) -> bool {
    i >= 1 && SOFT_BREAKS.contains(t[i - 1]) && is_safe_break(t, i)
}

/// limit 以前でかたまりを終える一番よい位置（1 以上）
fn find_cut(t: &[char], limit: usize) -> usize {
    if let Some(i) = (1..=limit).rev().find(|&i| is_soft_break(t, i)) {
        return i;
    }
    if let Some(i) = (1..=limit).rev().find(|&i| t[i - 1].is_whitespace()) {
        return i;
    }
    (1..=limit).rev().find(|&i| is_safe_break(t, i)).unwrap_or(limit)
}

fn s(t: &[char]) -> String {
    t.iter().collect()
}

fn strip(t: &[char]) -> Vec<char> {
    let a = t.iter().position(|c| !c.is_whitespace()).unwrap_or(t.len());
    let b = t.iter().rposition(|c| !c.is_whitespace()).map_or(a, |i| i + 1);
    t[a..b.max(a)].to_vec()
}

/// 文末と改行で分ける（かっこの中の文末では分けない。！？ や 。」 は前の文に付ける）
fn split_sentences(t: &[char]) -> Vec<Vec<char>> {
    let mut out = Vec::new();
    let mut buf = Vec::new();
    let mut depth = 0usize;
    for (i, &c) in t.iter().enumerate() {
        buf.push(c);
        if OPENERS.contains(c) {
            depth += 1;
        } else if CLOSERS.contains(c) {
            depth = depth.saturating_sub(1);
        }
        if c != '\n' && !(SENTENCE_ENDERS.contains(c) && depth == 0) {
            continue;
        }
        if let Some(&n) = t.get(i + 1)
            && (SENTENCE_ENDERS.contains(n) || CLOSERS.contains(n))
        {
            continue;
        }
        out.push(std::mem::take(&mut buf));
    }
    out.push(buf);
    out.into_iter().map(|p| strip(&p)).filter(|p| !p.is_empty()).collect()
}

fn split_overlong(sentence: &[char], max: usize) -> Vec<Vec<char>> {
    let mut parts = Vec::new();
    let mut rest = sentence.to_vec();
    while rest.len() > max {
        let cut = find_cut(&rest, max);
        let head = strip(&rest[..cut]);
        rest = strip(&rest[cut..]);
        if !head.is_empty() {
            parts.push(head);
        }
    }
    if !rest.is_empty() {
        parts.push(rest);
    }
    parts
}

/// 読む文字（記号だけでない）があるか
fn speakable(t: &[char]) -> bool {
    t.iter().any(|c| c.is_alphanumeric())
}

/// つなぐ（単語どうしなら間の空白を戻す）
fn join(l: &[char], r: &[char]) -> Vec<char> {
    let mut out = l.to_vec();
    if l.last().is_some_and(|&c| is_word(c)) && r.first().is_some_and(|&c| is_word(c)) {
        out.push(' ');
    }
    out.extend_from_slice(r);
    out
}

/// 文ごとに max 文字まで足していく（koewa-suite の split_text_into_chunks）
pub fn split_text_into_chunks(text: &str, max: usize) -> Vec<String> {
    split_chars(&text.chars().collect::<Vec<_>>(), max).iter().map(|c| s(c)).collect()
}

fn split_chars(t: &[char], max: usize) -> Vec<Vec<char>> {
    let max = max.max(1);
    let pieces: Vec<Vec<char>> = split_sentences(t).iter().flat_map(|x| split_overlong(x, max)).collect();
    let tail_room = MIN_TAIL_CHARS.min(max / 4);
    let mut chunks: Vec<Vec<char>> = Vec::new();
    for p in pieces {
        let Some(last) = chunks.last_mut() else {
            chunks.push(p);
            continue;
        };
        let merged = join(last, &p);
        let silent = !speakable(&p) || !speakable(last);
        let short_tail = p.len() <= tail_room && merged.len() <= max + tail_room;
        if silent || merged.len() <= max || short_tail {
            *last = merged;
        } else {
            chunks.push(p);
        }
    }
    chunks
}

/// limit までの中で、最後の「終わった」文の直後の位置（後ろに続きがある文末だけ）。無ければ 0
fn sentence_end_before(t: &[char], limit: usize) -> usize {
    let (mut depth, mut end) = (0usize, 0usize);
    for (i, &c) in t.iter().enumerate().take(limit) {
        if OPENERS.contains(c) {
            depth += 1;
        } else if CLOSERS.contains(c) {
            depth = depth.saturating_sub(1);
        }
        if c != '\n' && !(SENTENCE_ENDERS.contains(c) && depth == 0) {
            continue;
        }
        match t.get(i + 1) {
            None => continue,
            Some(&n) if SENTENCE_ENDERS.contains(n) || CLOSERS.contains(n) => continue,
            _ => end = i + 1,
        }
    }
    end
}

/// 先頭の、もう読んでよいかたまりを切り出す（koewa-suite の take_ready_chunk。punctuation_only は false）
fn take_ready_chunk(t: &[char], max: usize, min_chars: usize, allow_soft_break: bool) -> (Vec<char>, Vec<char>) {
    let a = t.iter().position(|c| !c.is_whitespace()).unwrap_or(t.len());
    let t = &t[a..];
    if t.is_empty() {
        return (Vec::new(), Vec::new());
    }
    let limit = t.len().min(max);
    let mut cut = sentence_end_before(t, limit);
    if cut < min_chars
        && allow_soft_break
        && let Some(i) = (min_chars..=limit).rev().find(|&i| is_soft_break(t, i))
    {
        cut = i;
    }
    if cut < min_chars && t.len() > max {
        cut = find_cut(t, max);
    }
    if cut < min_chars {
        return (Vec::new(), t.to_vec());
    }
    let head = strip(&t[..cut]);
    let b = t[cut..].iter().position(|c| !c.is_whitespace()).map_or(t.len(), |i| cut + i);
    let rest = t[b..].to_vec();
    if !speakable(&head) {
        let mut all = head;
        if rest.is_empty() {
            return (Vec::new(), Vec::new());
        }
        all.extend(rest);
        return (Vec::new(), all);
    }
    (head, rest)
}

/// t[i-1] と t[i] の間で息つぎをするか（文末（と閉じかっこ）か読点の後ろ。次の文字が来ていること）
fn is_breath_end(t: &[char], i: usize) -> bool {
    if i == 0 || i >= t.len() {
        return false;
    }
    let (prev, next) = (t[i - 1], t[i]);
    if prev == '\n' {
        return true;
    }
    if SENTENCE_ENDERS.contains(next) || CLOSERS.contains(next) {
        return false;
    }
    if SENTENCE_ENDERS.contains(prev) {
        return true;
    }
    if CLOSERS.contains(prev) && i >= 2 && SENTENCE_ENDERS.contains(t[i - 2]) {
        return true;
    }
    is_soft_break(t, i)
}

fn merge_short(chunks: Vec<Vec<char>>, min_chars: usize) -> Vec<Vec<char>> {
    let mut out: Vec<Vec<char>> = Vec::new();
    for c in chunks {
        match out.last_mut() {
            Some(last) if c.len() < min_chars || last.len() < min_chars => *last = join(last, &c),
            _ => out.push(c),
        }
    }
    out
}

/// 全文が分かっている返答のかたまり（koewa-suite の plan_known_text_chunks。first は「まだ何も読んでいない」）。
/// 各かたまりには直前の区切りの種別も付ける（最後のかたまりは pause 無し）
pub fn plan_known_text_chunks(text: &str, max: usize, first: bool) -> Vec<PlannedChunk> {
    let (min_chars, first_max) = (KNOWN_TEXT_MIN_CHUNK_CHARS, KNOWN_TEXT_FIRST_MAX_CHARS);
    let mut t = strip(&text.chars().collect::<Vec<_>>());
    if t.is_empty() {
        return Vec::new();
    }
    let mut head: Vec<char> = Vec::new();
    if first && t.len() >= 2 * min_chars {
        let hi = (t.len() - min_chars).min(first_max);
        if let Some(i) = (min_chars..=hi).find(|&i| is_breath_end(&t, i)) {
            head = strip(&t[..i]);
            t = strip(&t[i..]);
        } else {
            let (h, rest) = take_ready_chunk(&t, first_max, MIN_TAIL_CHARS, true);
            if !h.is_empty() {
                head = h;
                t = rest;
            } else {
                // それでも切れなければ通常の規則で 40 文字以内に切る（全文を 1 つ目にしない。102 文字で最初の音まで 4.4 秒かかった）
                head = split_chars(&t, first_max).into_iter().next().unwrap_or_default();
                // Python の text[text.find(head) + len(head):]。見つからなければ find は -1
                let pos = match find_sub(&t, &head) {
                    Some(p) => p + head.len(),
                    None => head.len().saturating_sub(1),
                };
                t = strip(&t[pos.min(t.len())..]);
            }
        }
    }
    let rest = if t.is_empty() { Vec::new() } else { merge_short(split_chars(&t, max), min_chars) };
    let mut texts = Vec::new();
    if !head.is_empty() {
        texts.push(s(&head));
    }
    texts.extend(rest.iter().map(|c| s(c)));
    let last = texts.len().saturating_sub(1);
    texts
        .into_iter()
        .enumerate()
        .map(|(i, text)| {
            let pause = if i == last { None } else { pause_kind(&text) };
            PlannedChunk { text, pause }
        })
        .collect()
}

/// hay の中で needle が最初に現れる位置（Python の str.find）
fn find_sub(hay: &[char], needle: &[char]) -> Option<usize> {
    if needle.is_empty() {
        return Some(0);
    }
    hay.windows(needle.len()).position(|w| w == needle)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn first_chunk_is_cut_early_and_short_pieces_merge() {
        let text = "今日は雨だったけど、夕方には晴れて虹が見えたよ。駅前のパン屋さんにも寄って、クロワッサンを買ったんだ。おいしかった！";
        let c = plan_known_text_chunks(text, CHUNK_MAX_CHARS, true);
        assert_eq!(c[0].text, "今日は雨だったけど、夕方には晴れて虹が見えたよ。");
        assert_eq!(c[0].pause, Some(PauseKind::Sentence));
        assert_eq!(c.iter().map(|x| x.text.as_str()).collect::<String>(), text);
        assert!(c.iter().all(|x| x.text.chars().count() >= KNOWN_TEXT_MIN_CHUNK_CHARS));
        assert_eq!(c.last().map(|x| x.pause), Some(None), "最後のかたまりのあとには間を置かない");
    }

    #[test]
    fn short_text_stays_whole() {
        assert_eq!(
            plan_known_text_chunks("うん、そうだね。", CHUNK_MAX_CHARS, true),
            vec![PlannedChunk { text: "うん、そうだね。".into(), pause: None }]
        );
        assert!(plan_known_text_chunks("  ", CHUNK_MAX_CHARS, true).is_empty());
    }

    #[test]
    fn pause_kinds_follow_the_break_marks() {
        assert_eq!(pause_kind("そうだね、"), Some(PauseKind::Comma));
        assert_eq!(pause_kind("そうだね。"), Some(PauseKind::Sentence));
        assert_eq!(pause_kind("ほんとに！"), Some(PauseKind::Exclamation));
        assert_eq!(pause_kind("なんだって？」"), Some(PauseKind::Exclamation), "閉じかっこの前を見る");
        assert_eq!(pause_kind("えっと…"), Some(PauseKind::Ellipsis));
        assert_eq!(pause_kind("あーー"), Some(PauseKind::Ellipsis));
        assert_eq!(pause_kind("コーヒー"), None, "単独の「ー」は伸ばし棒");
        assert_eq!(pause_kind("そうだね"), None);
        let cfg = PauseConfig::default();
        let chunk = PlannedChunk { text: "x。".into(), pause: Some(PauseKind::Sentence) };
        assert_eq!(chunk.pause_ms(&cfg, 1.0), 320);
        assert_eq!(chunk.pause_ms(&cfg, 1.3), 416);
        assert_eq!(PlannedChunk { text: "x".into(), pause: None }.pause_ms(&cfg, 1.3), 0);
    }

    #[test]
    fn never_cuts_inside_words_or_numbers() {
        let t: Vec<char> = "食べる1,234円".chars().collect();
        assert!(!is_safe_break(&t, 1), "食|べる");
        assert!(!is_safe_break(&t, 5), "1,|234");
        assert!(!is_safe_break(&t, 7), "数と単位");
    }
}
