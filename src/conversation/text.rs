//! 返答の文を読み上げ向けに整える（koewa-suite の voice_suite/read/text_reading.py の clean_text_for_reading に合わせる）。
//! コード・URL・Markdown の記号・絵文字・かっこ書きの注釈（「（笑）」など）を除く。システムプロンプトで禁じていても出ることがある。

use regex::Regex;
use std::sync::LazyLock;

/// 読み上げる長さの上限（暴走したときの歯止め）
pub const MAX_REPLY_CHARS: usize = 2000;

static CODE_FENCE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"(?s)```.*?```").expect("regex"));
static INLINE_CODE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"`[^`]*`").expect("regex"));
static MD_LINK: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"\[([^\]]+)\]\([^)]*\)").expect("regex"));
static URL: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"https?://\S+").expect("regex"));
/// 絵文字と、その飾り（異体字セレクタ・ZWJ・肌の色）
static EMOJI: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"[\x{1F000}-\x{1FAFF}\x{2600}-\x{27BF}\x{2B00}-\x{2BFF}\x{FE0F}\x{200D}\x{1F3FB}-\x{1F3FF}]").expect("regex")
});
/// 丸かっこ（全角・半角）と中身。入れ子は内側から消していく
static PAREN: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"[（(][^（）()]*[）)]").expect("regex"));
static MD_MARKS: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"[*_#>`~]+").expect("regex"));
static BULLET: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"(?m)^\s*[-•・]\s*").expect("regex"));
/// 文末の書き言葉の笑い（「どうしたの？笑」「ずるいw」）。声に出して読んでしまう。「爆笑」「お笑い」や英単語の w は残す
static LAUGH_AFTER_END: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"(?m)(^|[。！？!?…])[ \t　]*(?:笑+|[wｗ]+)([。！？!?…]|[ \t　]|$)").expect("regex"));
static LAUGH_AT_END: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?m)([^一-鿿々おA-Za-zＡ-Ｚａ-ｚ0-9wｗ笑])[ \t　]*(?:笑+|[wｗ]+)([。！？!?…]+|[ \t　]*$)").expect("regex"));
static SPACES: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"[ \t]+").expect("regex"));
static NEWLINES: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"\n{2,}").expect("regex"));
/// 3 つ以上続く「…」（「…………」）
static LONG_ELLIPSIS: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"…{3,}").expect("regex"));
/// 句読点に接する「…」（「ん……。」「。……へぇ」「、……楽しみ」）。句読点の間と重なり、間が倍になる
static ELLIPSIS_BY_PUNCT: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"…+([。、！？!?])|([。、！？!?])…+").expect("regex"));

pub fn clean_reply(text: &str) -> String {
    let mut t = CODE_FENCE.replace_all(text, "（コードは省略）").into_owned();
    t = INLINE_CODE.replace_all(&t, "").into_owned();
    t = MD_LINK.replace_all(&t, "$1").into_owned();
    t = URL.replace_all(&t, "").into_owned();
    t = EMOJI.replace_all(&t, "").into_owned();
    loop {
        let next = PAREN.replace_all(&t, "").into_owned();
        if next == t {
            break;
        }
        t = next;
    }
    t = MD_MARKS.replace_all(&t, "").into_owned();
    t = BULLET.replace_all(&t, "").into_owned();
    let before = t.clone();
    t = LAUGH_AFTER_END.replace_all(&t, "$1$2").into_owned();
    t = LAUGH_AT_END.replace_all(&t, "$1$2").into_owned();
    // 笑いを除いて記号だけ残ったら、読むものは無い（「。」だけを合成に回さない）
    if t != before && !t.chars().any(char::is_alphanumeric) {
        t.clear();
    }
    t = thin_ellipses(&t);
    t = SPACES.replace_all(&t, " ").into_owned();
    t = NEWLINES.replace_all(&t, "\n").into_owned();
    t.trim().chars().take(MAX_REPLY_CHARS).collect()
}

/// 「…」を、句の中の間として要る所だけに減らす。眠いときに「……ん……。……へぇ……。……立ち絵……。」のように
/// 句ごとに前後を「……」で挟み、1 回の返事に 13 か所（間だけで 8 秒ほど）になった（2026-12-06 の会話）。
/// 句読点に接する「…」は句読点の間と重なるので外し、長い「…………」は「……」にする。書き出しの「……」と句の中の「……」は残す
pub fn thin_ellipses(text: &str) -> String {
    let mut t = LONG_ELLIPSIS.replace_all(text, "……").into_owned();
    loop {
        let next = ELLIPSIS_BY_PUNCT.replace_all(&t, "$1$2").into_owned();
        if next == t {
            return t;
        }
        t = next;
    }
}

/// 文の終わりの印
const SENTENCE_ENDS: &[char] = &['。', '！', '？', '!', '?', '\n'];
/// 開く・閉じるかっこ（中の句点では切らない）
const OPENERS: &[char] = &['（', '(', '「', '『'];
const CLOSERS: &[char] = &['）', ')', '」', '』'];
/// 最初の文として先に読む最短の文字数（記号を除く。一言だけ先に読むと、合成が短い言葉を間延びさせる）
const HEAD_MIN_CHARS: usize = 4;

/// 書きかけの返答の、最初の文の終わり（バイト位置）。終わりの印（続けて並んだ分も含む）の後ろに
/// 次の文字が届いていなければ None（「！？」の途中で切らない）。かっこの中では切らない
pub fn first_sentence_end(text: &str) -> Option<usize> {
    let (mut depth, mut letters) = (0i32, 0usize);
    let mut it = text.char_indices().peekable();
    while let Some((i, ch)) = it.next() {
        if OPENERS.contains(&ch) {
            depth += 1;
        } else if CLOSERS.contains(&ch) {
            depth = (depth - 1).max(0);
        } else if ch.is_alphanumeric() {
            letters += 1;
        }
        if !SENTENCE_ENDS.contains(&ch) || depth > 0 || letters < HEAD_MIN_CHARS {
            continue;
        }
        let mut end = i + ch.len_utf8();
        while let Some(&(j, c)) = it.peek() {
            if !SENTENCE_ENDS.contains(&c) {
                break;
            }
            end = j + c.len_utf8();
            it.next();
        }
        return text[end..].chars().any(|c| !c.is_whitespace()).then_some(end);
    }
    None
}

/// 一文だけの返答のうち、これ以下なら分けずに一括で読む（文字）
pub const UNSPLIT_MAX_CHARS: usize = 40;

/// 文が 1 つだけか（終わりの印で区切って、文字のある部分が 1 つ以下）
pub fn is_single_sentence(text: &str) -> bool {
    text.split(SENTENCE_ENDS).filter(|s| s.chars().any(char::is_alphanumeric)).count() <= 1
}

/// 読み上げで「！」を「。」にする（画面と履歴の文は変えない）
pub fn calm_exclamations(text: &str) -> String {
    let mut t = text.replace(['！', '!'], "。");
    while t.contains("。。") {
        t = t.replace("。。", "。");
    }
    t.replace("。？", "？").replace("？。", "？")
}

/// 決まり文句の書き出し（相手に合わせるだけのあいづち。長いものを先に）
const GENERIC_OPENERS: &[&str] = &[
    "なるほどね", "なるほど", "確かにね", "確かに", "たしかに", "そうだよね", "そうだね", "そうなんだ", "へぇ〜", "へぇー", "へぇ", "へえ", "うんうん", "わかるわかる", "わかる",
];
/// 書き出しのあとに続いてよい記号
const OPENER_TRAIL: &[char] = &['、', '。', '！', '!', '〜', '～', 'ー', '…', ' ', '　'];
/// 書き出しを除いたあと、これだけ残らなければ除かない（「なるほどね。」だけの返事は残す）
const OPENER_REST_MIN_CHARS: usize = 6;

/// 決まり文句の書き出しの長さ（バイト。後ろの記号も含む）。決まり文句で始まっていなければ None
fn generic_opener_len(text: &str) -> Option<usize> {
    let t = text.trim_start();
    let lead = text.len() - t.len();
    let word = GENERIC_OPENERS.iter().find(|w| t.starts_with(**w))?;
    let rest = &t[word.len()..];
    let trail = rest.len() - rest.trim_start_matches(OPENER_TRAIL).len();
    // 「確かめる」のように語が続くなら書き出しではない
    (trail > 0 || rest.is_empty()).then_some(lead + word.len() + trail)
}

/// 返事が決まり文句（「なるほどね、」「確かに！」）で始まっているか
pub fn starts_generic(text: &str) -> bool {
    generic_opener_len(text).is_some()
}

/// 決まり文句の書き出しを除いた残り。書き出しが決まり文句でない・残りが短ければ None
pub fn without_generic_opener(text: &str) -> Option<&str> {
    let rest = &text[generic_opener_len(text)?..];
    (rest.chars().filter(|c| c.is_alphanumeric()).count() >= OPENER_REST_MIN_CHARS).then_some(rest)
}

/// 割り込みの文字起こしのうち、これだけが読み上げていた返答と一致したら、AI の声の回り込みとみなす
const ECHO_MATCH_RATIO: f64 = 0.7;
const ECHO_MIN_CHARS: usize = 4;
/// 一致は 3 文字以上続く所だけ数える（1〜2 文字の偶然の一致で回り込みと誤判定した）
const ECHO_MIN_RUN: usize = 3;
static NON_WORD: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"[\s、。，．,.!！?？…‥・「」『』（）()ー〜~]+").expect("regex"));

/// 文字起こし heard が、読み上げていた返答 reply の一部をなぞっているか（koewa-suite の sounds_like_reply）
pub fn sounds_like_reply(heard: &str, reply: &str) -> bool {
    let a: Vec<char> = NON_WORD.replace_all(heard, "").chars().collect();
    let b: Vec<char> = NON_WORD.replace_all(reply, "").chars().collect();
    if a.len() < ECHO_MIN_CHARS || b.is_empty() {
        return false;
    }
    let matched: usize = matching_blocks(&a, &b).into_iter().filter(|&n| n >= ECHO_MIN_RUN).sum();
    matched as f64 / a.len() as f64 >= ECHO_MATCH_RATIO
}

/// Python の difflib.SequenceMatcher(autojunk=False).get_matching_blocks の長さ（一番長い共通部分で分け、左右を繰り返す）
fn matching_blocks(a: &[char], b: &[char]) -> Vec<usize> {
    let mut out = Vec::new();
    let mut stack = vec![(0, a.len(), 0, b.len())];
    while let Some((alo, ahi, blo, bhi)) = stack.pop() {
        let (i, j, k) = longest_match(a, b, alo, ahi, blo, bhi);
        if k == 0 {
            continue;
        }
        out.push(k);
        if alo < i && blo < j {
            stack.push((alo, i, blo, j));
        }
        if i + k < ahi && j + k < bhi {
            stack.push((i + k, ahi, j + k, bhi));
        }
    }
    out
}

/// a[alo..ahi] と b[blo..bhi] の一番長い共通部分（同じ長さなら a・b の前の方）
fn longest_match(a: &[char], b: &[char], alo: usize, ahi: usize, blo: usize, bhi: usize) -> (usize, usize, usize) {
    let (mut bi, mut bj, mut bk) = (alo, blo, 0);
    let mut prev = vec![0usize; bhi - blo + 1];
    for (i, &ac) in a.iter().enumerate().take(ahi).skip(alo) {
        let mut cur = vec![0usize; bhi - blo + 1];
        for (j, &bc) in b.iter().enumerate().take(bhi).skip(blo) {
            if ac == bc {
                let k = prev[j - blo] + 1;
                cur[j - blo + 1] = k;
                if k > bk {
                    (bi, bj, bk) = (i + 1 - k, j + 1 - k, k);
                }
            }
        }
        prev = cur;
    }
    (bi, bj, bk)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ellipses_stay_only_inside_phrases() {
        assert_eq!(
            thin_ellipses("……ん……。……へぇ……。……立ち絵……。……カンタが……動けるようになったら…………すごいね……。……私も……、……楽しみ……。"),
            "……ん。へぇ。立ち絵。カンタが……動けるようになったら……すごいね。私も、楽しみ。"
        );
        assert_eq!(thin_ellipses("……あ、こんばんは。……ふふ、まだ起きてるの？"), "……あ、こんばんは。ふふ、まだ起きてるの？");
        assert_eq!(thin_ellipses("えっと…それは…"), "えっと…それは…");
        assert_eq!(clean_reply("……ん……。……おやすみ……。"), "……ん。おやすみ。");
    }

    #[test]
    fn written_laughter_is_not_read() {
        assert_eq!(clean_reply("えーっ、急にどうしたの？笑"), "えーっ、急にどうしたの？");
        assert_eq!(clean_reply("それはずるい笑"), "それはずるい");
        assert_eq!(clean_reply("まじでwww"), "まじで");
        assert_eq!(clean_reply("すごいね笑。また話して。"), "すごいね。また話して。");
        assert_eq!(clean_reply("そうなの？笑 いいね"), "そうなの？ いいね");
        assert_eq!(clean_reply("笑"), "");
        assert_eq!(clean_reply("笑。"), "");
        for keep in ["それは爆笑", "お笑い", "お笑", "今日はshow", "笑ってしまった。", "思わず笑った！"] {
            assert_eq!(clean_reply(keep), keep);
        }
    }

    #[test]
    fn single_sentences_are_found_and_exclamations_calmed() {
        assert!(is_single_sentence("それはわかる！") && is_single_sentence("えー、本当にすごいね！？"));
        assert!(!is_single_sentence("テストしたくなっちゃうんだね。本当にすごいな！"));
        assert!(!is_single_sentence("確かに！アイスは最強だね。"));
        assert_eq!(calm_exclamations("えっ！？すごい！！やった。"), "えっ？すごい。やった。");
    }

    #[test]
    fn generic_openers_are_found_and_dropped() {
        assert_eq!(without_generic_opener("なるほどね、相手の気持ちのことかな。"), Some("相手の気持ちのことかな。"));
        assert_eq!(without_generic_opener("確かに！聞きながら作業できるのはすごい。"), Some("聞きながら作業できるのはすごい。"));
        assert_eq!(without_generic_opener("へぇ〜、それいいね。"), None, "残りが短い");
        assert_eq!(without_generic_opener("確かめてみるね、ちょっと待って。"), None, "語の途中");
        assert!(starts_generic("そうだね、もう深夜だよね。") && starts_generic("なるほど。") && !starts_generic("えー、ほんとに？"));
    }

    #[test]
    fn first_sentence_ends_after_the_marks_and_outside_brackets() {
        assert_eq!(first_sentence_end("そうなんだ。大変"), Some("そうなんだ。".len()));
        assert_eq!(first_sentence_end("そうなんだ。"), None, "次の文字が来るまで待つ");
        assert_eq!(first_sentence_end("ほんとに！？すごい"), Some("ほんとに！？".len()), "続く印も含める");
        assert_eq!(first_sentence_end("え！そうなの？ほんと"), Some("え！そうなの？".len()), "短すぎる一言では切らない");
        assert_eq!(first_sentence_end("「無理。」って言ってた。うん"), Some("「無理。」って言ってた。".len()));
        assert_eq!(first_sentence_end("えー、そっか。 "), None, "空白だけでは次の文字ではない");
        assert_eq!(first_sentence_end("1) それと（あれ。だ）ね。うん"), Some("1) それと（あれ。だ）ね。".len()), "余った閉じかっこで数がずれない");
    }

    #[test]
    fn echo_of_the_reply_is_recognised() {
        assert!(sounds_like_reply("お昼なんだ。", "お昼なんだね。何か美味しいもの食べた？"));
        assert!(sounds_like_reply("でも聞くよ", "何でも聞くよ。"));
        assert!(!sounds_like_reply("うん、今ちょっと話", "今日はちょっと雨だね"));
        assert!(!sounds_like_reply("はい", "はい、そうだね"), "短すぎる");
    }

    #[test]
    fn strips_markup_emoji_and_asides() {
        assert_eq!(clean_reply("**いいね**！😊 カレー（笑）食べよう"), "いいね！ カレー食べよう");
        assert_eq!(clean_reply("詳しくは[ここ](https://x.y)を見て https://a.b/c"), "詳しくはここを見て");
        assert_eq!(clean_reply("- ひとつ\n\n- ふたつ（（入れ子））"), "ひとつ\nふたつ");
    }
}
