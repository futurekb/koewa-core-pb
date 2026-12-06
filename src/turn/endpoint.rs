//! 言い終わりの判定（koewa-suite の voice_suite/stt/endpointing.py の RuleBasedEndpointer と同じ規則）。
//! 途中の文字起こしの末尾を見て、言い切り（短い無音で確定してよい）・言いかけ（続きを待つ）・どちらとも言えない、に分ける。
//! - 言いよどみの「…」で終われば言いかけ、疑問符で終われば言い切り。
//! - 発話まるごとが受け答えの一言（「確かに」。前に「あー、」などが付いてもよい）なら言い切り。
//! - それ以外は、末尾の語の最長一致（「とかも」は「かも」より長いので言いかけ）。
//!
//! 語は koewa-suite の settings/ja_speech_lexicon.yaml の turn_end と standalone_*（共通と関西弁）を写したもの。

use regex::Regex;
use std::collections::HashMap;
use std::sync::LazyLock;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Completeness {
    Complete,
    Incomplete,
    Neutral,
    /// 判定に使える文字起こしがまだ無い
    Unknown,
}

impl Completeness {
    pub fn as_str(self) -> &'static str {
        match self {
            Completeness::Complete => "complete",
            Completeness::Incomplete => "incomplete",
            Completeness::Neutral => "neutral",
            Completeness::Unknown => "unknown",
        }
    }
}

/// 言いかけ（助詞・接続・言いよどみ）
const INCOMPLETE: &[&str] = &[
    "えっと", "えーと", "ええと", "あの", "その", "なんか", "なんというか", "なんていうか", "なんと言うか", "なんて言うか",
    "というか", "っていうか", "と言うか", "って言うか", "まあ", "うーん", "あのね", "あのさ", "てか", "なんだろう", "なんだろ",
    "なんだっけ", "でも", "だから", "それで", "で", "けど", "けれど", "けども", "のに", "ので", "から", "し", "たり", "とか",
    "ながら", "ば", "たら", "なら", "それから", "あと", "つまり", "じゃなくて", "ではなくて", "みたいな感じで", "の", "は", "が",
    "を", "に", "へ", "と", "も", "って", "より", "まで", "とかも", "とき",
    // 「帰ってきてからまた」が末尾の「た」で言い切りになり、0.35 秒で確定していた（koewa-core だけ。2026-12-05 の会話）
    "また",
    // 「それをただで」（無料で）は文末の「たで」ではない
    "ただで",
    "なんだろうな", "なんだろうね", "なんて言うの", "何ていうの", "何ていうか", "何て言うか", "何と言うか", "えーっと", "多分", "たぶん",
    // 関西弁
    "なんやろ", "なんやっけ", "なんちゅうか", "なんやろう", "なんやろうな", "なんやろうね", "なんやろな", "なんやろね",
    "なんていうんやろ", "なんて言うんやろ", "何ていうんやろ", "何て言うんやろ",
];
/// 考え中の口ぐせ・ぼかし。Whisper が末尾に「？」「！」を付けても言いかけのまま待つ（INCOMPLETE にも入れてある）。
/// 「何て言うか?」「なんやろうな。」が 0.4 秒の無音で確定し、続きを言うと追記・作り直しになっていた（koewa-core だけ）。
/// 「なんだろう?」「どうなんだろう?」「なんて言うの?」は本当の質問になりやすいので入れず、疑問符が付けば言い切りのまま（疑問符なしは INCOMPLETE の末尾一致で言いかけ）。
const FILLER_TAILS: &[&str] = &[
    "なんていうか", "なんて言うか", "なんと言うか", "何ていうか", "何て言うか", "何と言うか", "なんというか", "なんちゅうか",
    "えーと", "えっと", "ええと", "えーっと",
];
/// 言い切り・依頼
const COMPLETE: &[&str] = &[
    "教えて", "おしえて", "ください", "下さい", "ちょうだい", "お願い", "お願いします", "してみて", "聞かせて", "きかせて",
    "話して", "はなして", "読んで", "見せて", "決めて", "です", "ます", "でした", "ました", "ません", "でしょう", "だよ", "だね",
    "だよね", "よね", "かな", "かも", "ですか", "ますか", "だった", "じゃん", "だろう", "そうか", "よ", "ね", "わ", "ぞ", "ぜ",
    "か", "た", "だ", "ない", "たい", "な", "どうなんだろう", "どうなんだろ",
    // 関西弁
    "やで", "やん", "やんか", "やろ", "やろう", "やな", "やわ", "やねん", "ねん", "へん", "ひん", "ちゃう", "たな", "よな", "わな",
    "どうなんやろ",
    // 過去・進行の後ろの文末の「で」（「美味しかったで。」「忙しかったで。」「知ってるで」）。て形の「で」（読んで・泳いで）は
    // ん・い の後ろなので重ならない。言いかけの「で」に負けて 2.4 秒待ち、続きを促していた（koewa-core だけ。2026-12-05 の会話）
    "たで", "てるで", "とるで",
    // 末尾が助詞の「は」でも言い切りのあいさつ（koewa-core だけ。言いかけ扱いで 2.4 秒待ち、続きを促していた）
    "こんにちは", "こんばんは",
];
/// 句点まで付いた、言い終えた引用の「って」（「〜したらいいなって。」「〜やるって。」）。
/// 「って」は言いかけの語なので、2.4 秒待って続きを促していた（2026-12-06 の会話）。「それって。」のような名詞の後ろと、
/// 言いさしになりやすい「〜たって。」（「いくら言ったって。」）は除く。句点が付いたときだけなので、続く発話でも確定は 1 回ぶん早まるだけ
fn quotes_with_tte(head: &str) -> bool {
    let Some(before) = head.strip_suffix("って") else { return false };
    before.ends_with(['な', 'よ', 'ね', 'だ', 'る', 'い', 'う'])
}

/// 別れの「また」の前に来る言葉（読点を挟んでもよい）
/// 文の途中に置く副詞。読点のあとにこれだけで終わり、句読点が付いていなければ言いかけ
/// （「俺は晩ごはん食べたけど、今」が 0.6 秒で確定し、作りかけの返答を捨てた。2026-12-06 の会話）。
/// 言い終えた倒置（「お腹減ったわ、今。」）は Whisper が句点を付けるので言い切りの判定に任せる
const DANGLING_ADVERBS: &[&str] = &["今", "さっき", "もう", "ずっと", "めっちゃ", "すごく", "結構", "かなり", "とても"];
const FAREWELL_LEADS: &[&str] = &["じゃあ", "じゃ", "では", "ほな", "それじゃあ", "それじゃ", "ありがとう", "おやすみ", "バイバイ"];
/// どちらとも言えない（ぼかし）
const NEUTRAL: &[&str] = &["みたいな", "ような"];
/// 発話まるごとが受け答えの一言なら言い切り
const STANDALONE_REPLIES: &[&str] = &[
    "確かに", "たしかに", "本当に", "ほんとに", "ほんとうに", "マジで", "まじで", "なるほど", "そうそう", "それな", "そうなんだ",
    "ほんまに", "せやな", "せやね", "ほんまや", "そうなんや",
    // koewa-core だけ。文の途中の「予定は特には、…」は言いかけのままにするので、末尾の語ではなくここに置く
    "とくには", "特には",
    // 短い返事の「多分。」（前に言葉があれば末尾の「多分」は言いかけ）
    "多分", "たぶん",
];
/// その前に何個付いてもよい言葉
const STANDALONE_OPENERS: &[&str] = &["あー", "ああ", "あ", "うーん", "うん", "まあ", "いや"];

/// 末尾の飾り（句読点・空白・伸ばし棒の重ね）。疑問符は意味があるので別に見る
static TRAILING_NOISE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"[、。，．,.\s　…‥・~〜ー－-]+$").expect("regex"));
static QUESTION: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"[?？]$").expect("regex"));
/// 言いよどみの伸ばし（「その…」「えっとー..」）
static TRAILING_ELLIPSIS: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"(…|‥|・・|\.\.)$").expect("regex"));

/// 長い順に並べた語の選択肢（正規表現）
fn alternation(words: &[&str]) -> String {
    let mut w: Vec<&str> = words.iter().copied().filter(|w| !w.is_empty()).collect();
    w.sort_by_key(|w| std::cmp::Reverse(w.chars().count()));
    w.dedup();
    w.iter().map(|w| regex::escape(w)).collect::<Vec<_>>().join("|")
}

/// 用言（い・る・た・な・だ・ん で終わる）の後ろの「の」
fn explains_with_no(head: &str) -> bool {
    let Some(before) = head.strip_suffix('の') else { return false };
    before.ends_with(['い', 'る', 'た', 'な', 'だ', 'ん']) && !before.ends_with("くらい") && !before.ends_with("ぐらい")
}

/// 別れの「また」（「また。」「じゃあ、また」「ありがとう、また」）。読点が挟まると末尾の語の一致では拾えない
fn farewell_mata(body: &str) -> bool {
    let Some(before) = body.strip_suffix("また") else { return false };
    let before = before.trim_end_matches(['、', ',', ' ', '　']);
    before.is_empty() || FAREWELL_LEADS.iter().any(|w| before.ends_with(w))
}

/// 読点の前がこれより短ければ、受け答え（「うん、もう」「はい、さっき」）とみて副詞の規則を使わない
const DANGLING_MIN_LEAD_CHARS: usize = 4;

/// 読点のあとの副詞だけで終わっている（句読点なし）
fn dangling_adverb(raw: &str) -> bool {
    let Some((lead, last)) = raw.rsplit_once(['、', ',', '，']) else { return false };
    lead.trim().chars().count() >= DANGLING_MIN_LEAD_CHARS && DANGLING_ADVERBS.contains(&last.trim())
}

fn strip_noise(text: &str) -> String {
    TRAILING_NOISE.replace(text.trim(), "").into_owned()
}

pub struct Endpointer {
    /// 末尾の語 → 判定（後に書いた方が勝つ。Python の SuffixTable と同じ）
    endings: HashMap<String, Completeness>,
    max_len: usize,
    standalone: Regex,
}

impl Default for Endpointer {
    fn default() -> Self {
        Self::new()
    }
}

impl Endpointer {
    pub fn new() -> Self {
        let mut endings = HashMap::new();
        for (label, words) in [(Completeness::Incomplete, INCOMPLETE), (Completeness::Complete, COMPLETE), (Completeness::Neutral, NEUTRAL)] {
            for w in words {
                let k = strip_noise(w);
                if !k.is_empty() {
                    endings.insert(k, label);
                }
            }
        }
        let max_len = endings.keys().map(|k| k.chars().count()).max().unwrap_or(0);
        let standalone = Regex::new(&format!(
            r"^(?:(?:{})[、,\s　]*)*(?:{})$",
            alternation(STANDALONE_OPENERS),
            alternation(STANDALONE_REPLIES)
        ))
        .expect("regex");
        Self { endings, max_len, standalone }
    }

    pub fn judge(&self, text: &str) -> Completeness {
        let raw = text.trim();
        if raw.is_empty() {
            return Completeness::Unknown;
        }
        if TRAILING_ELLIPSIS.is_match(raw.trim_end_matches(['、', '。', ' ', '　'])) {
            return Completeness::Incomplete;
        }
        // 疑問符・感嘆符が付いても、考え中の口ぐせで終わっていれば言いかけ
        let without_marks = strip_noise(raw.trim_end_matches(['?', '？', '!', '！', '、', '。', ' ', '　']));
        if FILLER_TAILS.iter().any(|f| without_marks.ends_with(f)) {
            return Completeness::Incomplete;
        }
        if QUESTION.is_match(raw) {
            return Completeness::Complete;
        }
        if dangling_adverb(raw) {
            return Completeness::Incomplete;
        }
        // 句点まで付いた文末の「こと」と、説明の「の」は言い切り（「色っぽいこと。」「テンション高いの。」。koewa-core だけ）。
        // 「の」は用言の後ろに限る（「私の。」「例の。」「なんていうの。」「その。」は言いかけのまま）
        if let Some(head) = raw.strip_suffix('。')
            && (head.ends_with("こと") || explains_with_no(head) || quotes_with_tte(head))
        {
            return Completeness::Complete;
        }
        let body = strip_noise(raw);
        if body.is_empty() {
            return Completeness::Unknown;
        }
        if self.standalone.is_match(&body) || farewell_mata(&body) {
            return Completeness::Complete;
        }
        let chars: Vec<char> = body.chars().collect();
        for n in (1..=self.max_len.min(chars.len())).rev() {
            let tail: String = chars[chars.len() - n..].iter().collect();
            if let Some(&c) = self.endings.get(&tail) {
                return c;
            }
        }
        Completeness::Neutral
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use Completeness::*;

    #[test]
    fn judges_like_koewa_suite() {
        let e = Endpointer::new();
        for (text, want) in [
            ("今日の天気教えて", Complete),
            ("それって、", Incomplete),
            ("えっとー..", Incomplete),
            ("何時？", Complete),
            ("あー、確かに", Complete),
            ("メモリの状態、使用量とかも。", Incomplete),
            ("そうかも", Complete),
            ("りんごみたいな", Neutral),
            ("", Unknown),
            ("。。", Unknown),
            ("知りたいところやで", Complete),
            ("東京タワー", Neutral),
        ] {
            assert_eq!(e.judge(text), want, "{text}");
        }
    }

    #[test]
    fn trailing_fillers_are_incomplete_even_with_punctuation() {
        let e = Endpointer::new();
        for text in [
            "何て言うか?",
            "何て言うか？",
            "何ていうか。",
            "なんていうか",
            "なんていうか、",
            "まあまあ、確かに、そこをちょっとだけ笑うとか、そういうのって今は多分",
            "今は多分。",
            "…あとはなんやろうな。",
            "なんだろう。",
            "なんやろう、",
            "そういうのって多分。",
            "えーと、",
            "えっと?",
            "なんて言うの。",
            "寿司とか。",
        ] {
            assert_eq!(e.judge(text), Incomplete, "{text}");
        }
    }

    #[test]
    fn are_alone_is_not_incomplete() {
        let e = Endpointer::new();
        for text in ["あれ。", "ほら、あれ"] {
            assert_ne!(e.judge(text), Incomplete, "{text}");
        }
    }

    #[test]
    fn genuine_questions_and_finished_sentences_stay_complete() {
        let e = Endpointer::new();
        for text in [
            "何だろうね?",
            "なんやろうね?",
            "この音なんだろう?",
            "どういう意味なんだろう?",
            "どうなんやろ?",
            "何が原因なんだろうね?",
            "多分。",
            "多分",
            "たぶん?",
            "なんて言うの?", "それでいいと思います。", "明日の天気ってわかる?", "これは何ですか？", "多分そうです。",
        ] {
            assert_eq!(e.judge(text), Complete, "{text}");
        }
    }

    #[test]
    fn sentence_final_koto_and_no_are_complete() {
        let e = Endpointer::new();
        for text in ["違う違う、色っぽいこと。", "最後だけテンション高いの。", "そうするの。", "好きなの。"] {
            assert_eq!(e.judge(text), Complete, "{text}");
        }
        for text in ["相手の", "色っぽいこと", "えっと、その。", "あの。", "それと。", "私の。", "駅前の。", "ほら、例の。", "なんていうの。", "このくらいの。"] {
            assert_eq!(e.judge(text), Incomplete, "{text}");
        }
    }

    #[test]
    fn greetings_ending_in_wa_are_complete() {
        let e = Endpointer::new();
        for text in ["こんばんは。", "こんにちは", "いや、とくには。", "特には"] {
            assert_eq!(e.judge(text), Complete, "{text}");
        }
        for text in ["今日は", "それは、", "休みの予定は特には、"] {
            assert_eq!(e.judge(text), Incomplete, "{text}");
        }
    }

    /// 2026-12-05 の会話: 関西弁の文末の「で」が言いかけになり、「〜からまた」が言い切りになっていた
    #[test]
    fn kansai_final_de_and_trailing_mata() {
        let e = Endpointer::new();
        for text in ["鶏辛スープベースで結構美味しかったで。", "いやー、俺は朝から忙しかったで。", "それ知ってるで", "もう見とるで。", "じゃあまた。", "ほなまた", "またね。", "じゃあ、また。", "ありがとう、また", "また。"] {
            assert_eq!(e.judge(text), Complete, "{text}");
        }
        for text in ["そうそう、で、帰ってきてからまた", "電車で", "それで", "泳いで", "そうそう、で", "それをただで", "それはまた"] {
            assert_eq!(e.judge(text), Incomplete, "{text}");
        }
    }

    #[test]
    fn adverb_after_a_comma_waits_unless_the_sentence_is_closed() {
        let e = Endpointer::new();
        for text in ["俺は晩ごはん食べたけど、今", "疲れたわ、もう ", "美味しかったよ、すごく", "晩ご飯食べたけど，今"] {
            assert_eq!(e.judge(text), Incomplete, "{text}");
        }
        for text in ["ひよりが声を出しながら立ち絵を動かせるようになったらいいなって。", "明日は雨やって言うてるって。"] {
            assert_eq!(e.judge(text), Complete, "{text}");
        }
        for text in ["それって。", "いいなって", "いいなって、", "いくら言ったって。"] {
            assert_eq!(e.judge(text), Incomplete, "{text}");
        }
        for text in ["お腹減ったわ、今。", "今", "もう", "疲れたわ、もう！", "いつ食べたの、さっき?", "うん、もう", "はい、さっき", "いや、もう"] {
            assert_ne!(e.judge(text), Incomplete, "{text}");
        }
    }
}
