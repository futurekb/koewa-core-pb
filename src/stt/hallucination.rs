//! 文字起こしの幻覚の判定（koewa-suite の irodori_tts/stt.py の classify_hallucination・_too_long_for_audio・_finalize）。
//! Whisper は無音や雑音の上でも「ご視聴ありがとうございました」「、、、、」のような文を出す。会話ではそれに返事をしてしまうので捨てる。
//! 返すのは捨てる理由（ログに出す）。None なら使ってよい。
//!
//! 移していないもの: 呼びかけの語（rescue_words）、
//! 低信頼のときだけの決まり文句（「おめでとうございます」など。koewa-suite でも既定は off）。

use regex::Regex;
use std::sync::LazyLock;

/// どこに出ても幻覚（動画の締めの決まり文句。会話で本当に言うことは無い）
const BLACKLIST: &[&str] = &["ご視聴ありがとうございました", "チャンネル登録", "最後までご視聴", "エンディング"];
/// 発話まるごとがこれなら幻覚（文の中にあるのは普通の会話）
const WHOLE_ONLY: &[&str] = &["ありがとうございました", "よろしくお願いします", "お疲れ様でした"];
/// 初期プロンプト（transcribe::DEFAULT_STYLE_PROMPT）を写したとみなす断片（句読点と空白を除いて比べる）。
/// 実機で「えーと、あのー、んー、といった言い淀みもそのまま書き起こします。」「これからは、んー、といった言い方です。」が出た
const PROMPT_ECHOES: &[&str] = &["以下は日本語の会話です", "といった言い淀み", "んーといった言い"];
/// 末尾の幻覚を削ったあと、これだけの内容の文字が残れば、残りを使う
const MIN_KEPT_CONTENT_CHARS: usize = 4;
/// 文の終わり
const SENTENCE_END: &[char] = &['。', '！', '？', '!', '?'];
/// 単語の繰り返しとみなす回数
const MIN_TOKEN_REPEATS: usize = 3;
/// 音声 1 秒あたりの文字の上限（速い日本語でも 8〜10 かな/秒。これを大きく超えるのは、音声が終わったあとも書き続けた）
const MAX_CONTENT_CHARS_PER_SEC: f64 = 15.0;
/// 短い音声でも、これだけの文字は許す
const MIN_CHARS_LIMIT: usize = 20;
/// 信頼度が低く、内容の文字がこれ以下なら捨てる（「T T T」0.38 など）
const POOR_CONTENT_CHARS: usize = 3;
/// 末尾のループとみなす単位の長さ
const LOOP_WIDTHS: [usize; 6] = [2, 3, 4, 6, 8, 12];

/// 意味を持つ文字（かな・漢字・半角カナ・英数字）。伸ばし棒は含めない
static CONTENT: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"[0-9A-Za-z０-９Ａ-Ｚａ-ｚぁ-ゖァ-ヺ一-鿿ｦ-ﾝ]").expect("regex"));
/// 句読点（全角・半角）と区切りの記号
static MARK: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r#"[、。，．,.…‥・!！?？;；:："'“”‘’「」『』()（）\[\]【】〈〉《》~〜\-—―]"#).expect("regex"));
static SPACE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"[\s　]").expect("regex"));
static TOKEN_SPLIT: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"[、。？！\s　]+").expect("regex"));

fn content_chars(text: &str) -> usize {
    CONTENT.find_iter(text).count()
}

/// 幻覚に見える理由。None なら幻覚ではない
pub fn classify_hallucination(text: &str) -> Option<String> {
    let chars: Vec<char> = text.chars().collect();
    if chars.len() < 2 {
        return Some("空/短すぎ".into());
    }
    if !CONTENT.is_match(text) {
        return Some("記号のみ".into());
    }
    let marks = MARK.find_iter(text).count();
    let body = SPACE.replace_all(text, "").chars().count().max(1);
    if marks >= 3 && marks as f64 / body as f64 >= 0.4 {
        return Some("記号だらけ".into());
    }
    let mut uniq = chars.clone();
    uniq.sort_unstable();
    uniq.dedup();
    if (uniq.len() as f64) < chars.len() as f64 * 0.1 {
        return Some("文字繰り返し".into());
    }
    let tokens: Vec<&str> = TOKEN_SPLIT.split(text).filter(|t| !t.is_empty()).collect();
    if tokens.len() >= 4 {
        let most = tokens.iter().map(|t| tokens.iter().filter(|u| *u == t).count()).max().unwrap_or(0);
        if most >= MIN_TOKEN_REPEATS && most as f64 / tokens.len() as f64 >= 0.5 {
            return Some("単語繰り返し".into());
        }
    }
    if tokens.len() >= 3 && tokens.iter().all(|t| t.chars().count() == 1) {
        return Some("単字の羅列".into());
    }
    for width in LOOP_WIDTHS {
        if chars.len() < width * 3 {
            continue;
        }
        let unit = &chars[chars.len() - width..];
        let mut repeats = 1;
        while chars.len() >= width * (repeats + 1) && chars[chars.len() - width * (repeats + 1)..].chunks(width).all(|c| c == unit) {
            repeats += 1;
        }
        if repeats >= 3 && width * repeats >= 9 {
            return Some("末尾ループ".into());
        }
    }
    if let Some(ng) = BLACKLIST.iter().find(|ng| text.contains(*ng)) {
        return Some(format!("定型幻覚({ng})"));
    }
    if prompt_echo(text) {
        return Some("初期プロンプトの写し".into());
    }
    whole_match(text, WHOLE_ONLY)
}

pub(super) fn bare(text: &str) -> String {
    MARK.replace_all(&SPACE.replace_all(text, ""), "").into_owned()
}

fn prompt_echo(text: &str) -> bool {
    let b = bare(text);
    PROMPT_ECHOES.iter().any(|p| b.contains(p))
}

/// 話した文の末尾に Whisper が付け足した幻覚（「…できるから。ご視聴ありがとうございました」・初期プロンプトの写し）を削る。
/// 削ったら残りを返す（削るものが無い・残りが短いときは None。そのまま classify_hallucination に任せる）。
/// 先頭や途中にあるもの（「ご視聴ありがとうございました。めっちゃ励みになります。」）は動画の締めの続きなので、削らずに捨てる
pub fn strip_trailing_junk(text: &str) -> Option<String> {
    let mut t = text.trim_end().to_string();
    let mut changed = false;
    loop {
        // 最後の文（末尾の句読点は除く）
        let body = t.trim_end_matches(|c: char| MARK.is_match(c.encode_utf8(&mut [0; 4])) || c.is_whitespace());
        let start = body.rfind(SENTENCE_END).map_or(0, |i| i + body[i..].chars().next().map_or(1, char::len_utf8));
        let last = &body[start..];
        // 文が決まり文句で終わるときだけ削る（「できるからご視聴…」は手前まで残す）。
        // 文の途中にあるもの（「このゲームのエンディングは泣ける」）は削らず、classify_hallucination に任せる
        let cut = if let Some(ng) = BLACKLIST.iter().find(|ng| last.ends_with(*ng)) {
            start + last.len() - ng.len()
        } else if prompt_echo(last) {
            start
        } else {
            break;
        };
        t = t[..cut].trim_end().to_string();
        changed = true;
    }
    (changed && content_chars(&t) >= MIN_KEPT_CONTENT_CHARS).then_some(t)
}

fn whole_match(text: &str, phrases: &[&str]) -> Option<String> {
    let bare = bare(text);
    phrases.iter().find(|ng| bare == MARK.replace_all(ng, "")).map(|ng| format!("定型幻覚({ng})"))
}

/// 語彙の書き写し（語彙の語だけの文）で、信頼度が低いなら捨てる理由（koewa-suite の _echoes_hotwords。
/// 語彙の語だけでできていて 2 つ以上のときだけ。名前を 1 つ呼んだだけは捨てない）。
/// 信頼度が高ければ、名前を呼んだ本当の発話として使う
pub fn hotword_echo_reason(text: &str, confidence: f64, confidence_min: f64, hotwords: &str) -> Option<String> {
    (confidence < confidence_min && super::hotwords::echoes_hotwords(text, hotwords)).then(|| "語彙の書き写し".into())
}

/// 音声の長さに対して文字が多すぎる
pub fn too_long_for_audio(text: &str, audio_sec: f64) -> bool {
    let limit = (MIN_CHARS_LIMIT as f64).max(audio_sec * MAX_CONTENT_CHARS_PER_SEC);
    content_chars(text) as f64 > limit
}

/// 文字起こしを使ってよいか（理由付きで捨てる）。confidence_min は koewa-suite の STT_CONFIDENCE_MIN（0.45）
pub fn reject_reason(text: &str, confidence: f64, audio_sec: f64, confidence_min: f64) -> Option<String> {
    if let Some(r) = classify_hallucination(text) {
        return Some(r);
    }
    if too_long_for_audio(text, audio_sec) {
        return Some("音声に対して文字数が多すぎる".into());
    }
    if confidence < confidence_min && content_chars(text) <= POOR_CONTENT_CHARS {
        return Some("低信頼かつ内容が乏しい".into());
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_stock_and_noise_outputs() {
        assert!(classify_hallucination("ご視聴ありがとうございました。めっちゃ励みになります。").is_some());
        assert!(classify_hallucination(",,,,,,,").is_some());
        assert!(classify_hallucination(",,,,,,シャッシャ").is_some());
        assert!(classify_hallucination("T T T").is_some());
        assert!(classify_hallucination("あなたはあなたはあなたはあなたは").is_some());
        assert!(classify_hallucination("ありがとうございました。").is_some());
        assert!(classify_hallucination("ん").is_some());
    }

    #[test]
    fn rejects_echoes_of_the_initial_prompt() {
        // 実機で出たもの
        assert!(classify_hallucination("えーと、あのー、んー、といった言い淀みもそのまま書き起こします。").is_some());
        assert!(classify_hallucination("これからは、んー、といった言い方です。").is_some());
        assert_eq!(classify_hallucination("んー、どうしようかな。"), None);
    }

    #[test]
    fn rejects_low_confidence_hotword_echoes_only() {
        let hot = "ひより、カンタ";
        assert!(hotword_echo_reason("ひより、カンタ。", 0.3, 0.45, hot).is_some());
        // 信頼度が高い（名前を呼んだだけ）
        assert_eq!(hotword_echo_reason("ひより、カンタ", 0.8, 0.45, hot), None);
        // 名前を呼んだだけは低信頼でも捨てない
        assert_eq!(hotword_echo_reason("ひより", 0.3, 0.45, hot), None);
        // 語彙以外が混じる
        assert_eq!(hotword_echo_reason("ひより、おはよう", 0.3, 0.45, hot), None);
        // 語彙が空
        assert_eq!(hotword_echo_reason("ひより", 0.3, 0.45, ""), None);
    }

    #[test]
    fn strips_junk_appended_to_real_speech() {
        let long = "本当に太鼓の達人の上手い人は、鬼レベルを普通にフルコンボとかできるから。";
        assert_eq!(strip_trailing_junk(&format!("{long}ご視聴ありがとうございました")).as_deref(), Some(long));
        assert_eq!(strip_trailing_junk(&format!("{long}ご視聴ありがとうございました。")).as_deref(), Some(long));
        assert_eq!(strip_trailing_junk("フルコンボとかできるからご視聴ありがとうございました").as_deref(), Some("フルコンボとかできるから"));
        assert_eq!(strip_trailing_junk(&format!("{long}これからは、んー、といった言い方です。")).as_deref(), Some(long));
        assert_eq!(classify_hallucination(long), None);
    }

    #[test]
    fn leaves_other_junk_to_the_classifier() {
        // 先頭にあるのは動画の締めの続き。丸ごと捨てる
        assert_eq!(strip_trailing_junk("ご視聴ありがとうございました。めっちゃ励みになります。"), None);
        // 削ると何も残らない
        assert_eq!(strip_trailing_junk("ご視聴ありがとうございました。"), None);
        assert_eq!(strip_trailing_junk("うん。ご視聴ありがとうございました"), None);
        // 削るものが無い
        assert_eq!(strip_trailing_junk("今日はありがとうございました。"), None);
        // 文の途中にあるものは削らない（後ろの本当の発話を切り落とさない）
        assert_eq!(strip_trailing_junk("このゲームのエンディングは泣ける。"), None);
        assert_eq!(strip_trailing_junk("YouTubeのチャンネル登録者が増えた"), None);
    }

    #[test]
    fn keeps_real_utterances() {
        for t in ["本日はご参加ありがとうございました", "え？", "はいはいはい", "いや、まだわからへん。いや、どんなふうにと言われたら…", "うーん、品質の問題か。"] {
            assert_eq!(classify_hallucination(t), None, "{t}");
        }
        assert!(reject_reason("うん", 0.3, 1.0, 0.45).is_some());
        assert_eq!(reject_reason("うん", 0.8, 1.0, 0.45), None);
        assert!(too_long_for_audio(&"あ".repeat(40), 1.5));
    }
}
