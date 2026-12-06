//! 記憶の整理（会話から覚える）。koewa-suite の voice_suite/remote/companion.py の _glean_batch・_apply_memory を移した。
//! 記録係（同じ LLM を JSON で答えさせる）に「いまの記録」と「新しい会話」を見せ、新しく分かったことと
//! 古くなった項目の番号だけを答えさせる。足し引きはここでする（一覧を丸ごと書き直させると、小さなモデルは古い記憶を落とした）。
//!
//! - 新しく覚えたことの先頭に、会話のあった日の印（「11/28（土）: 」）を付ける。数の上限は無い（消さずに薄れさせる。forgetting・#105 Stage 3）
//! - もう覚えていることを相手がまた話したら、その記憶を強める（reinforced）
//! - 相手の基本情報（どの声も知っていてよいこと）は user_facts へ
//! - AI の発言だけが根拠のこと（AI だけの言葉が、相手の言葉に比べて多い。基本情報は 1 語でもあれば）は覚えない（grounded_in_user）。秘密らしいものも覚えない
//! - 名前は、相手の発言に実際に出てきたものだけを採る
//!
//! 文言は koewa-suite と同じにする（tools/dump_memory_ref.py と examples/check_memory.rs で、依頼と結果を比べる）。
//! 移していないもの: 「覚えないで」の印（no_memory）、気持ちの振り返り（psyche）、日付の無い古い往復。

use super::chat::{Message, Role};
use super::prompt::{FACT_DATE_RE, WEEKDAYS, select_facts};
use super::timeline::{DAY_ROLLOVER_HOUR, lived_date, local_time};
use anyhow::{Result, anyhow, bail};
use regex::Regex;
use serde_json::{Map, Value};
use std::collections::HashSet;
use std::sync::LazyLock;

/// どの声も知っている基本情報を、依頼と記録係に見せる数（新しい方から。koewa-suite の USER_FACTS_MAX。保存の上限ではない）
pub const USER_FACTS_MAX: usize = 30;
/// 1 回の整理で扱う往復の数（MEMORY_BATCH_TURNS）
pub const BATCH_TURNS: usize = 8;
/// まだ整理していない往復がこれだけたまったら整理する（koewa-suite の DEFAULT_EXTRACT_EVERY）
pub const EXTRACT_EVERY: usize = 4;
/// 記録係に書かせるトークンの上限（MEMORY_MAX_TOKENS）
pub const MEMORY_MAX_TOKENS: u32 = 700;
/// JSON で答えさせるときの温度（koewa-suite の JSON_TEMPERATURE）
pub const JSON_TEMPERATURE: f64 = 0.2;
/// 記録係に番号付きで見せる覚えていることの数（MEMORY_RECORD_SHOW_MAX）。多ければ、この会話に関係するものと新しいもの
const RECORD_SHOW_MAX: usize = 30;
const FACT_TEXT_MAX: usize = 120;
/// いまのあらすじ（依頼に入れる分）の長さ。溢れた古い文も、月ごとの章（summary_entries）に残っている
const SUMMARY_TEXT_MAX: usize = 600;
const PROFILE_TEXT_MAX: usize = 400;
const USER_NAME_MAX: usize = 40;
/// AI の発言を文脈としてだけ見せるときの印（TALK_MEMORY_REMEMBER_AI が off のとき）
const AI_CONTEXT_LABEL: &str = "（参考。ここだけが根拠のことは記録しない）";
/// 根拠の照合で見ない言葉（誰の話かを言う言葉）
const GROUNDING_IGNORE: [&str; 2] = ["ユーザー", "話し相手"];
/// 普段の会話にいつも出る、話題ではない言葉（koewa-suite の topic_loop._COMMON）
const COMMON_WORDS: [&str; 21] = [
    "今日", "明日", "昨日", "今度", "最近", "本当", "一緒", "自分", "大丈夫", "時間", "気分", "楽しみ", "次回", "今回", "一番", "全然",
    "結構", "普通", "相手", "話題", "会話",
];

pub const MEMORY_INSTRUCTIONS: &str = r#"あなたは会話の記録係です。「いまの記録」と「新しい会話」を読み、話し相手（AI側）が今後の会話で覚えておくべきことを、次の形の JSON だけで出力してください。

{"user_name": ユーザーの名前（新しい会話で分かった場合だけ。なければ null）,
 "user_call": ユーザーが「こう呼んでほしい」と言った呼び方（なければ null）,
 "ai_name": ユーザーが話し相手に付けた新しい名前（なければ null）,
 "new_user_facts": 新しい会話でユーザー本人が話したことのうち、長く変わらないユーザーの基本情報の配列。仕事・家族やペット・住まい・好き嫌い・趣味・体質など、どの話し相手も知っていてよいこと。1項目1文。いまの記録にすでにあることは書かない,
 "new_facts": 新しい会話でユーザー本人が話したことのうち、基本情報以外で覚えておくことの配列。予定・出来事・その日の体調や気持ち・この話し相手との約束など。固有名詞や日付は省略せずに書く。1項目1文。いまの記録にすでにあることは書かない。話し相手（AI）の発言だけが根拠のことは書かない,
 "outdated": いまの記録の「覚えていること」のうち、新しい会話で古くなった・間違いだと分かった項目の番号の配列（なければ []）,
 "summary_addition": 新しい会話で起きたことだけを1〜2文で。いまのあらすじにあることは繰り返さない}

覚えていることは「ユーザーは〜」の形の短い文にまとめ、発言をそのまま写さないでください。
いまの記録の先頭の「10/8（木）:」は聞いた日の印で、プログラムが付けます。new_facts には付けないでください。
「今日」「明日」「土曜」のような日の言葉は、新しい会話の日付から見た日付（「10月11日（土）」など）に直して書いてください。
「名前を尋ねた」「挨拶した」のような、会話のやりとりそのものは覚えることに入れないでください。
会話に出てこなかったことは推測で書かないでください。"#;

pub const MEMORY_EXAMPLE_INPUT: &str = "# いまの記録
ユーザーの名前: （不明）
ユーザーの呼び方: （未定）
話し相手の名前: ひより
覚えていること:
1. ユーザーはラーメンが好き
あらすじ: 好きな食べ物の話をした。

# 新しい会話
ユーザー: 俺、健太っていうんだ。けんって呼んで。最近は辛いものにハマってて、ラーメンはもう飽きたかな
話し相手: けんちゃんね！辛いもの、私も大好きだよ。今度一緒に激辛カレー食べに行こうか？
ユーザー: いいね、土曜なら空いてる";

pub const MEMORY_EXAMPLE_OUTPUT: &str = r#"{"user_name": "健太", "user_call": "けん", "ai_name": null, "new_user_facts": ["ユーザーは最近辛いものにハマっている"], "new_facts": ["ユーザーは土曜に激辛カレーを一緒に食べに行く約束をした"], "outdated": [1], "summary_addition": "健太が「けん」と呼んでほしいと言い、辛いものの話から土曜に激辛カレーを食べに行く約束をした。"}"#;

static SUMMARY_SENTENCE_RE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"[^。！？!?]*[。！？!?]?").expect("regex"));
static WORD_RE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"[ァ-ヺー]{3,}|[一-鿿々]{2,}").expect("regex"));
static SECRET_WORDS: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(
        r"(?i)パスワード|ぱすわーど|パスコード|暗証|認証コード|ワンタイム|秘密の質問|クレジットカード|カード番号|セキュリティコード|api\s*キー|apiキー|api\s*key|access\s*key|secret|token|トークン|password|passwd",
    )
    .expect("regex")
});
static SECRET_SHAPES: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?:sk|gsk|ghp|xox[bp])[-_][A-Za-z0-9]{8,}|[A-Za-z0-9_\-]{24,}|(?:\d[ -]?){13,19}").expect("regex"));
static CODE_FENCE_RE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"^```(?:json)?\s*|\s*```$").expect("regex"));

/// 整理する記憶（声ごとの分と、どの声も知っている分）
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct MemoryState {
    pub user_name: String,
    pub user_call: String,
    pub ai_name: String,
    /// どの声も知っている相手の基本情報
    pub user_facts: Vec<String>,
    /// この声が覚えていること（古い順）
    pub facts: Vec<String>,
    pub summary: String,
}

/// 1 往復（at は 1970 年からの秒）
#[derive(Debug, Clone, PartialEq)]
pub struct Turn {
    pub user: String,
    pub reply: String,
    pub at: f64,
}

/// 記録係への依頼と、結果を当てはめるときに要るもの
#[derive(Debug, Clone)]
pub struct GleanRequest {
    pub messages: Vec<Message>,
    /// 番号付きで見せた記憶（基本情報 + 覚えていること。outdated の番号はこれを指す）
    pub shown: Vec<String>,
    pub user_said: String,
    /// 文字起こしがあいまいだった語と、訂正された聞き違い（名前にしない・また話したとして強めない。呼ぶ側が入れる）
    pub unsure: Vec<String>,
    pub ai_said: String,
    /// 会話のあった時刻（最後の往復）
    pub at: f64,
}

/// 当てはめた結果（画面に出す数）
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Applied {
    pub added: usize,
    pub user_added: usize,
    pub removed: usize,
    pub summary_changed: bool,
    pub names_changed: bool,
    /// もう覚えていて、相手がまた話したこと（facts の今の文。強める）
    pub reinforced: Vec<String>,
    /// あらすじに書き足した文（月ごとの章にも残す）
    pub summary_added: String,
}

/// 「11/28（土）」（現地時刻。夜中は前の日: timeline::lived_date）
pub fn fact_date(at: f64) -> String {
    use chrono::Datelike;
    match local_time(at).map(lived_date) {
        Some(d) => format!("{}/{}（{}）", d.month(), d.day(), WEEKDAYS[d.weekday().num_days_from_monday() as usize]),
        None => String::new(),
    }
}

/// 記録係に伝える、夜中の日付の読み方（昼間は空）
fn night_mark(at: f64) -> &'static str {
    use chrono::Timelike;
    match local_time(at) {
        Some(t) if t.hour() < DAY_ROLLOVER_HOUR => "（夜中。寝るまでは前の日の続きなので、この日付が「今日」）",
        _ => "",
    }
}

fn clock(at: f64) -> String {
    use chrono::TimeZone;
    chrono::Local.timestamp_opt(at as i64, 0).single().map(|t| t.format("%H:%M").to_string()).unwrap_or_default()
}

/// 日付の印を外したもの（別の日に聞いた同じことを比べる）
pub fn undated(fact: &str) -> String {
    FACT_DATE_RE.replace(fact, "").trim().to_string()
}

/// 前後の空白を落とし、空白を詰めて 1 行にし、limit 文字で切る（koewa-suite の _clean_text）
pub fn clean_text(value: &str, limit: usize) -> String {
    value.split_whitespace().collect::<Vec<_>>().join(" ").chars().take(limit).collect()
}

/// パスワード・キー・トークン・カード番号に見えるか（koewa-suite の memory_store.looks_secret）
pub fn looks_secret(text: &str) -> bool {
    SECRET_WORDS.is_match(text) || SECRET_SHAPES.is_match(text)
}

/// 話題になる言葉（3 文字以上のカタカナ・2 文字以上の漢字。普段の言葉を除く）
pub fn content_words(text: &str) -> HashSet<String> {
    WORD_RE.find_iter(text).map(|m| m.as_str().to_string()).filter(|w| !COMMON_WORDS.contains(&w.as_str())).collect()
}

/// 相手の言葉が、AI だけが言った言葉の何倍あれば覚えるか
const USER_WORDS_PER_AI_WORD: usize = 2;

/// 相手の発言が根拠か。AI だけが言った言葉が無いか、相手が言った言葉がその 2 倍以上あれば覚える。
/// koewa-suite は AI だけの言葉が 1 つでもあれば落とす。記録係が AI の言い換え（「家事」）を使うと、
/// 相手が話した事実まで落ちたので、koewa-core ではゆるめた
pub fn grounded_in_user(text: &str, user_said: &str, ai_said: &str) -> bool {
    let (from_user, ai_only) = word_sources(text, user_said, ai_said);
    ai_only == 0 || from_user >= USER_WORDS_PER_AI_WORD * ai_only
}

/// 長く残り、どの声も使う基本情報は厳しく見る: AI だけが言った言葉が 1 つでもあれば覚えない（koewa-suite と同じ）
fn grounded_strictly(text: &str, user_said: &str, ai_said: &str) -> bool {
    word_sources(text, user_said, ai_said).1 == 0
}

/// 話題の言葉のうち、相手が言った数と、AI だけが言った数
fn word_sources(text: &str, user_said: &str, ai_said: &str) -> (usize, usize) {
    if ai_said.is_empty() {
        return (0, 0);
    }
    let words = content_words(text);
    let words = words.iter().filter(|w| !GROUNDING_IGNORE.contains(&w.as_str()));
    let (mut from_user, mut ai_only) = (0, 0);
    for w in words {
        if user_said.contains(w.as_str()) {
            from_user += 1;
        } else if ai_said.contains(w.as_str()) {
            ai_only += 1;
        }
    }
    (from_user, ai_only)
}

fn sentences(text: &str) -> Vec<&str> {
    SUMMARY_SENTENCE_RE.find_iter(text).map(|m| m.as_str()).collect()
}

/// あらすじに書き足す。すでにある文は足さない。長くなったら古い文から落とす（koewa-suite の _append_summary）
pub fn append_summary(summary: &str, addition: &str) -> String {
    let fresh: String = sentences(addition).into_iter().filter(|s| !s.trim().is_empty() && !summary.contains(s)).collect();
    let mut text = if summary.is_empty() { fresh } else { format!("{summary}{fresh}") };
    while text.chars().count() > SUMMARY_TEXT_MAX {
        let first = SUMMARY_SENTENCE_RE.find(&text).map(|m| m.as_str().to_string()).unwrap_or_default();
        if first.is_empty() || first == text {
            let n = text.chars().count();
            return text.chars().skip(n - SUMMARY_TEXT_MAX).collect();
        }
        text = text[first.len()..].to_string();
    }
    text
}

/// JSON の答えを読む（コードブロックで包まれていたら外す。空なら {}）
pub fn parse_json_object(text: &str) -> Result<Map<String, Value>> {
    let text = CODE_FENCE_RE.replace_all(text.trim(), "");
    let text = if text.is_empty() { "{}" } else { text.as_ref() };
    let parsed = match serde_json::from_str::<Value>(text) {
        Ok(v) => v,
        // 続きから書かせた答えは、オブジェクトの後ろに余計な文が付くことがある。最初のオブジェクトだけを読む
        Err(e) => text
            .find('{')
            .and_then(|i| serde_json::Deserializer::from_str(&text[i..]).into_iter::<Value>().next())
            .and_then(Result::ok)
            .ok_or_else(|| anyhow!("記録係の答えを読めない: {e}"))?,
    };
    match parsed {
        Value::Object(m) => Ok(m),
        _ => bail!("記録係の答えが JSON のオブジェクトではない"),
    }
}

fn or_label(v: &str, label: &str) -> String {
    if v.is_empty() { label.to_string() } else { v.to_string() }
}

/// 次に整理する往復（まだ整理していないもののうち古い方から BATCH_TURNS まで）。日付が変わる所で切る
/// （1 回の整理には 1 つの日付を付ける。10/8 の「明日は面接」を 10/10 の日付にしないため。koewa-suite の _pending_batch）
pub fn batch(pending: &[Turn]) -> &[Turn] {
    let b = &pending[..pending.len().min(BATCH_TURNS)];
    let Some(first) = b.first().map(|t| fact_date(t.at)) else { return b };
    match b.iter().position(|t| fact_date(t.at) != first) {
        Some(i) => &b[..i],
        None => b,
    }
}

/// 記録係への依頼を作る。AI の発言は文脈としてだけ見せる（koewa-suite の音声会話の既定）
pub fn glean_request(state: &MemoryState, turns: &[Turn]) -> GleanRequest {
    let user_said_lines: Vec<&str> = turns.iter().map(|t| t.user.as_str()).collect();
    let mut remembered = state.facts.clone();
    if remembered.len() > RECORD_SHOW_MAX {
        remembered = select_facts(&remembered, &user_said_lines.join("\n"), RECORD_SHOW_MAX);
    }
    let basics_shown = &state.user_facts[state.user_facts.len().saturating_sub(USER_FACTS_MAX)..];
    let shown: Vec<String> = basics_shown.iter().cloned().chain(remembered).collect();
    let numbered: Vec<String> = shown.iter().enumerate().map(|(i, f)| format!("{}. {f}", i + 1)).collect();
    let basics = basics_shown.len();
    let mut record = vec![
        format!("ユーザーの名前: {}", or_label(&state.user_name, "（不明）")),
        format!("ユーザーの呼び方: {}", or_label(&state.user_call, "（未定）")),
        format!("話し相手の名前: {}", or_label(&state.ai_name, "（未定）")),
    ];
    if basics > 0 {
        record.push("ユーザーの基本情報:".into());
        record.extend(numbered[..basics].iter().cloned());
    }
    record.push("覚えていること:".into());
    if numbered.len() > basics {
        record.extend(numbered[basics..].iter().cloned());
    } else {
        record.push("（なし）".into());
    }
    record.push(format!("あらすじ: {}", or_label(&state.summary, "（なし）")));
    let conversation: Vec<String> =
        turns.iter().flat_map(|t| [format!("ユーザー: {}", t.user), format!("話し相手{AI_CONTEXT_LABEL}: {}", t.reply)]).collect();
    let at = turns.last().map_or(0.0, |t| t.at);
    let when = format!("{} {}{}", fact_date(at), clock(at), night_mark(at));
    let messages = vec![
        Message::new(Role::System, MEMORY_INSTRUCTIONS),
        Message::new(Role::User, MEMORY_EXAMPLE_INPUT),
        Message::new(Role::Assistant, MEMORY_EXAMPLE_OUTPUT),
        Message::new(Role::User, format!("# いまの記録\n{}\n\n# 新しい会話（{when}）\n{}", record.join("\n"), conversation.join("\n"))),
    ];
    GleanRequest {
        messages,
        shown,
        user_said: user_said_lines.join(" "),
        unsure: Vec::new(),
        ai_said: turns.iter().map(|t| t.reply.as_str()).collect::<Vec<_>>().join(" "),
        at,
    }
}

/// 文字の項目（文字でなければ空）
fn str_field<'a>(result: &'a Map<String, Value>, key: &str) -> Option<&'a str> {
    result.get(key).and_then(Value::as_str)
}

/// 文字の列（列でなければ None。文字でないものは除く）
fn str_list<'a>(result: &'a Map<String, Value>, key: &str) -> Option<Vec<&'a str>> {
    result.get(key).and_then(Value::as_array).map(|a| a.iter().filter_map(Value::as_str).collect())
}

/// 並びを保って重なりを除く
fn dedup(items: impl IntoIterator<Item = String>) -> Vec<String> {
    let mut seen = HashSet::new();
    items.into_iter().filter(|x| seen.insert(x.clone())).collect()
}

/// 確かめる候補の上限（1 回の整理の答えはこれより少ない）
const CHECK_CANDIDATES_MAX: usize = 12;
/// 確認の答えの上限（{"1": true, ...} だけ）
pub const CHECK_MAX_TOKENS: u32 = 200;

const CHECK_INSTRUCTIONS: &str = r#"あなたは記憶の確認係です。「会話」を読み、番号の付いた「覚える候補」の一つ一つが、ユーザー本人の話したことかを判定してください。
- true: ユーザーが自分の言葉で言った。または、話し相手の言ったことをユーザーがはっきり認めた（「そうそう」など）。言い換えやまとめはかまいません。
- false: 話し相手が言っただけ（話し相手自身のこと・推測・質問・提案）。ユーザーが言っていないことや、否定したこと。
次の形の JSON だけを出力してください: {"1": true か false, "2": ...}"#;

/// 言葉の数の判定で落ちる候補（基本情報・出来事・あらすじの文）。秘密らしいものは入れない。
/// 落とす前に check_messages で LLM に確かめる
pub fn doubtful(result: &Map<String, Value>, req: &GleanRequest) -> Vec<String> {
    let mut out = Vec::new();
    for f in str_list(result, "new_user_facts").unwrap_or_default() {
        if !f.trim().is_empty() && !looks_secret(f) && !grounded_strictly(f, &req.user_said, &req.ai_said) {
            out.push(f.to_string());
        }
    }
    for f in str_list(result, "new_facts").unwrap_or_default() {
        if !f.trim().is_empty() && !looks_secret(f) && !grounded_in_user(f, &req.user_said, &req.ai_said) {
            out.push(f.to_string());
        }
    }
    if let Some(addition) = str_field(result, "summary_addition") {
        let cleaned = clean_text(addition, SUMMARY_TEXT_MAX);
        if !looks_secret(&clean_text(addition, usize::MAX)) {
            out.extend(sentences(&cleaned).into_iter().filter(|s| !s.trim().is_empty() && !grounded_in_user(s, &req.user_said, &req.ai_said)).map(str::to_string));
        }
    }
    let mut out = dedup(out);
    out.truncate(CHECK_CANDIDATES_MAX);
    out
}

/// 候補が相手の話したことかを確かめる依頼
pub fn check_messages(turns: &[Turn], candidates: &[String]) -> Vec<Message> {
    let conversation: Vec<String> = turns.iter().flat_map(|t| [format!("ユーザー: {}", t.user), format!("話し相手: {}", t.reply)]).collect();
    let numbered: Vec<String> = candidates.iter().enumerate().map(|(i, c)| format!("{}. {c}", i + 1)).collect();
    vec![
        Message::new(Role::System, CHECK_INSTRUCTIONS),
        Message::new(Role::User, format!("# 会話\n{}\n\n# 覚える候補\n{}", conversation.join("\n"), numbered.join("\n"))),
    ]
}

/// 確認の答えのうち、true の候補（読めない番号は false）
pub fn approved_by_check(answer: &Map<String, Value>, candidates: &[String]) -> HashSet<String> {
    candidates.iter().enumerate().filter(|(i, _)| answer.get(&(i + 1).to_string()) == Some(&Value::Bool(true))).map(|(_, c)| c.clone()).collect()
}

/// 記録係の答えを記憶に当てはめる。壊れた値は無視して、使える所だけ取り込む（koewa-suite の _apply_memory）
pub fn apply_glean(state: &mut MemoryState, result: &Map<String, Value>, req: &GleanRequest) -> Applied {
    apply_checked_glean(state, result, req, &HashSet::new())
}

/// apply_glean に加えて、approved（LLM が相手の話だと確かめた候補）は言葉の数の判定で落ちても覚える
pub fn apply_checked_glean(state: &mut MemoryState, result: &Map<String, Value>, req: &GleanRequest, approved: &HashSet<String>) -> Applied {
    let mut out = Applied::default();
    // whole: 分割する前の全文。秘密の語と値が別の文に分かれても、ログに出さない
    let grounded = |text: &str, whole: &str, strict: bool| {
        let check = if strict { grounded_strictly } else { grounded_in_user };
        let ok = check(text, &req.user_said, &req.ai_said) || approved.contains(text);
        if !ok {
            // 判定が厳しすぎないか（聞き違いで落ちていないか）を後で見られるように、文も残す
            let shown = if looks_secret(whole) { "（秘密らしいので伏せる）" } else { text };
            tracing::info!("話し相手の発言だけが根拠なので覚えない: 「{shown}」");
        }
        ok
    };
    // 名前は、相手の発言に出てきたものだけ
    let said = |key: &str| -> String {
        let Some(v) = str_field(result, key) else { return String::new() };
        let v = clean_text(v, PROFILE_TEXT_MAX);
        // 聞き違いかもしれない語を名前にすると、文字起こしの語彙に入って同じ聞き違いを呼ぶ
        let unclear = req.unsure.iter().any(|w| crate::storage::hearing::overlaps(&v, w));
        if ["null", "none"].contains(&v.to_lowercase().as_str()) || !req.user_said.contains(&v) || looks_secret(&v) || unclear { String::new() } else { v }
    };
    let ai_name = said("ai_name");
    if !ai_name.is_empty() && ai_name != state.ai_name {
        state.ai_name = ai_name;
        out.names_changed = true;
    }
    for key in ["user_name", "user_call"] {
        let v = said(key);
        if v.is_empty() || v == state.ai_name {
            continue;
        }
        let slot = if key == "user_name" { &mut state.user_name } else { &mut state.user_call };
        let v = if key == "user_name" { clean_text(&v, USER_NAME_MAX) } else { v };
        if *slot != v {
            *slot = v;
            out.names_changed = true;
        }
    }
    if let Some(outdated) = result.get("outdated").and_then(Value::as_array) {
        // Python の isinstance(n, int) は True も 1 とみなす
        let drop: HashSet<&String> = outdated
            .iter()
            .filter_map(|n| n.as_i64().or_else(|| n.as_bool().map(i64::from)))
            .filter(|&n| n >= 1 && n as usize <= req.shown.len())
            .map(|n| &req.shown[n as usize - 1])
            .collect();
        let before = state.facts.len() + state.user_facts.len();
        state.facts.retain(|f| !drop.contains(f));
        state.user_facts.retain(|f| !drop.contains(f));
        out.removed = before - state.facts.len() - state.user_facts.len();
    }
    if let Some(list) = str_list(result, "new_user_facts") {
        let basics: Vec<String> = list
            .into_iter()
            .filter(|f| !f.trim().is_empty() && !looks_secret(f) && grounded(f, f, true))
            .map(|f| undated(&clean_text(f, FACT_TEXT_MAX)))
            .collect();
        let added: Vec<String> = dedup(basics.into_iter().map(|f| clean_text(&f, FACT_TEXT_MAX))).into_iter().filter(|f| !f.is_empty() && !state.user_facts.contains(f)).collect();
        if !added.is_empty() {
            out.user_added = added.len();
            state.user_facts.extend(added);
        }
    }
    if let Some(list) = str_list(result, "new_facts") {
        let known: HashSet<String> = state.facts.iter().chain(&state.user_facts).map(|f| undated(f)).collect();
        let mark = format!("{}: ", fact_date(req.at));
        let bodies = dedup(
            list.into_iter().filter(|f| !f.trim().is_empty() && !looks_secret(f) && grounded(f, f, false)).map(|f| undated(&clean_text(f, FACT_TEXT_MAX))),
        );
        let heard_again: HashSet<&String> = bodies.iter().filter(|b| known.contains(*b)).collect();
        out.reinforced = state
            .facts
            .iter()
            .filter(|f| heard_again.contains(&undated(f)) && !crate::storage::hearing::mentions_unclear(f, &req.unsure))
            .cloned()
            .collect();
        let added: Vec<String> = bodies.iter().filter(|b| !b.is_empty() && !known.contains(*b)).map(|b| format!("{mark}{b}")).collect();
        let before: HashSet<String> = state.facts.iter().cloned().collect();
        state.facts = dedup(state.facts.drain(..).chain(added));
        out.added = state.facts.iter().filter(|f| !before.contains(*f)).count();
    }
    if let Some(addition) = str_field(result, "summary_addition").filter(|a| !a.trim().is_empty()) {
        let cleaned = clean_text(addition, SUMMARY_TEXT_MAX);
        // Check the whole addition: the secret word and its value may be split across sentences
        let kept: String = if looks_secret(&clean_text(addition, usize::MAX)) {
            tracing::info!("秘密らしいので、あらすじに書き足さない");
            String::new()
        } else {
            sentences(&cleaned).into_iter().filter(|s| !s.trim().is_empty() && grounded(s, &cleaned, false)).collect()
        };
        if !kept.is_empty() {
            out.summary_added = sentences(&kept).into_iter().filter(|x| !state.summary.contains(x)).collect();
            let next = append_summary(&state.summary, &kept);
            out.summary_changed = next != state.summary;
            state.summary = next;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn rejected_candidates_can_be_approved_by_the_check() {
        let turns = [Turn { user: "この時間は頭が冴えるわ".into(), reply: "夜中ってはっきりするよね".into(), at: 1_800_000_000.0 }];
        let state = MemoryState::default();
        let req = glean_request(&state, &turns);
        let result = json!({"new_facts": ["ユーザーは夜中に冴える"], "new_user_facts": []});
        let result = result.as_object().expect("object");
        let candidates = doubtful(result, &req);
        assert_eq!(candidates, ["ユーザーは夜中に冴える"]);
        assert!(check_messages(&turns, &candidates)[1].content.contains("1. ユーザーは夜中に冴える"));

        let answer = json!({"1": true, "2": true});
        let approved = approved_by_check(answer.as_object().expect("object"), &candidates);
        let mut with = state.clone();
        assert_eq!(apply_checked_glean(&mut with, result, &req, &approved).added, 1);
        let no = json!({"1": "true"});
        assert!(approved_by_check(no.as_object().expect("object"), &candidates).is_empty(), "true 以外は認めない");
        let mut without = state.clone();
        assert_eq!(apply_glean(&mut without, result, &req).added, 0);
    }

    #[test]
    fn basic_facts_stay_strict() {
        let (user, ai) = ("今の会社の仕事は楽しいよ", "転職は考えてないの？");
        assert!(!grounded_strictly("ユーザーは会社の仕事を辞めて転職する", user, ai));
        assert!(grounded_strictly("ユーザーは会社の仕事が楽しい", user, ai));
    }

    #[test]
    fn a_paraphrase_by_the_ai_does_not_drop_the_users_facts() {
        let user = "さっきまで食器洗いしてたんやで。あとは炊飯器の準備と水筒洗うぐらい。お風呂上がりはやっぱりアイスやろ";
        let ai = "じゃあ、お仕事じゃなくて家事のほうだったんだね。私はテレビで激辛特集を見たよ";
        // 実機で落ちた 2 件（「家事」は AI だけが言った）
        assert!(grounded_in_user("ユーザーは夜に食器洗いや炊飯器の準備、水筒洗いなどの家事をしていた", user, ai));
        assert!(grounded_in_user("ユーザーは家事の合間に、お風呂上がりのアイスを食べていた", user, ai));
        // AI の話が主な根拠のものは、今までどおり覚えない
        assert!(!grounded_in_user("ユーザーはテレビで激辛特集を見た", user, ai));
        assert!(!grounded_in_user("ユーザーはアイスの特集が好き", user, ai));
    }

    fn state() -> MemoryState {
        MemoryState {
            ai_name: "ひより".into(),
            user_facts: vec!["ユーザーは東京に住んでいる".into()],
            facts: vec!["11/1（土）: ユーザーは猫を飼っている".into(), "ユーザーは辛いものが好き".into()],
            summary: "猫の話をした。".into(),
            ..MemoryState::default()
        }
    }

    fn turns() -> Vec<Turn> {
        // 2026-11-28 23:45（日本時間）
        vec![Turn { user: "俺、健太っていうんだ。最近はラーメンに飽きて、カレーばっかり".into(), reply: "へえ、私はテレビで激辛特集を見てたよ".into(), at: 1_795_877_100.0 }]
    }

    fn obj(v: Value) -> Map<String, Value> {
        v.as_object().cloned().expect("object")
    }

    #[test]
    fn request_numbers_basics_then_facts() {
        let r = glean_request(&state(), &turns());
        assert_eq!(r.shown.len(), 3);
        let last = &r.messages[3].content;
        assert!(last.contains("ユーザーの基本情報:\n1. ユーザーは東京に住んでいる\n覚えていること:\n2. 11/1（土）: ユーザーは猫を飼っている"), "{last}");
        assert!(last.contains("話し相手（参考。ここだけが根拠のことは記録しない）: へえ"));
        assert_eq!(r.messages.len(), 4);
    }

    #[test]
    fn applies_names_facts_outdated_and_summary() {
        let mut s = state();
        let r = glean_request(&s, &turns());
        let res = obj(json!({
            "user_name": "健太", "user_call": "ひより", "ai_name": null,
            "new_user_facts": ["ユーザーはカレーが好き"],
            "new_facts": ["ユーザーは最近ラーメンに飽きた", "ユーザーは激辛特集を見た", "ユーザーのパスワードは1234"],
            "outdated": [3, 99, "x"],
            "summary_addition": "健太がカレーの話をした。激辛特集の話もした。"
        }));
        let a = apply_glean(&mut s, &res, &r);
        assert_eq!(s.user_name, "健太");
        assert_eq!(s.user_call, "", "AI の名前と同じ呼び方は採らない");
        assert_eq!(s.user_facts, ["ユーザーは東京に住んでいる", "ユーザーはカレーが好き"]);
        let mark = fact_date(r.at);
        assert_eq!(s.facts, ["11/1（土）: ユーザーは猫を飼っている".to_string(), format!("{mark}: ユーザーは最近ラーメンに飽きた")]);
        assert_eq!(s.summary, "猫の話をした。健太がカレーの話をした。", "AI だけが言った「激辛」「特集」は覚えない");
        assert_eq!((a.added, a.user_added, a.removed, a.names_changed, a.summary_changed), (1, 1, 1, true, true));
    }

    #[test]
    fn a_secret_drops_the_whole_summary_addition() {
        let turns = [Turn { user: "銀行のパスワードを変えた。新しいのは hanako2024 だよ".into(), reply: "わかった".into(), at: 1_795_877_100.0 }];
        let mut s = state();
        let r = glean_request(&s, &turns);
        // The secret word and its value may land in different sentences
        let res = obj(json!({"summary_addition": "銀行のパスワードを変えた話をした。新しいのは hanako2024。"}));
        let a = apply_glean(&mut s, &res, &r);
        assert_eq!(s.summary, "猫の話をした。");
        assert!(!a.summary_changed);
        assert!(doubtful(&res, &r).is_empty(), "never sent to the check either");

        // The secret word is past the length limit, the value is before it
        let long = format!("新しいのは hanako2024。{}。パスワードの話。", "あ".repeat(SUMMARY_TEXT_MAX));
        apply_glean(&mut s, &obj(json!({"summary_addition": long})), &r);
        assert_eq!(s.summary, "猫の話をした。");
    }

    #[test]
    fn names_that_look_secret_are_not_stored() {
        let key = "sk-abcdefgh123";
        let turns = [Turn { user: format!("{key} って呼んで"), reply: "うん".into(), at: 1_795_877_100.0 }];
        let mut s = state();
        let r = glean_request(&s, &turns);
        apply_glean(&mut s, &obj(json!({"user_name": key, "user_call": key, "ai_name": key})), &r);
        assert_eq!((s.user_name.as_str(), s.user_call.as_str(), s.ai_name.as_str()), ("", "", "ひより"));
        assert!(looks_secret("パスコードを変えた") && looks_secret("暗証を忘れた"));
    }

    #[test]
    fn keeps_every_fact_and_reinforces_known_ones() {
        let n = 50;
        let mut s = MemoryState {
            facts: (0..n).map(|i| format!("11/1（土）: こと{i}")).collect(),
            user_facts: (0..USER_FACTS_MAX + 5).map(|i| format!("基本{i}")).collect(),
            ..MemoryState::default()
        };
        let r = glean_request(&s, &turns());
        assert_eq!(r.shown.len(), USER_FACTS_MAX + RECORD_SHOW_MAX, "見せるのは新しい基本情報と、関係する覚えていることだけ");
        assert_eq!(r.shown[0], "基本5");
        let a = apply_glean(&mut s, &obj(json!({"new_facts": ["こと5", "新しいこと"], "new_user_facts": ["新しい基本"]})), &r);
        assert_eq!(s.facts.len(), n + 1, "上限で忘れない");
        assert_eq!(s.user_facts.len(), USER_FACTS_MAX + 6);
        assert!(s.facts.last().is_some_and(|f| f.ends_with(": 新しいこと")));
        assert_eq!(a.reinforced, ["11/1（土）: こと5"], "また話したことは強める");
        let mut unclear = r.clone();
        unclear.unsure = vec!["こと5".into()];
        let mut s2 = s.clone();
        assert!(apply_glean(&mut s2, &obj(json!({"new_facts": ["こと5"]})), &unclear).reinforced.is_empty(), "聞き違いかもしれない語では強めない");
    }

    #[test]
    fn summary_keeps_the_newest_sentences() {
        let long = "あ".repeat(590) + "。";
        let s = append_summary(&long, "いいい。ううう。");
        assert!(s.chars().count() <= SUMMARY_TEXT_MAX && s.ends_with("ううう。"));
        assert_eq!(append_summary("猫の話。", "猫の話。犬の話。"), "猫の話。犬の話。");
    }

    #[test]
    fn facts_heard_before_five_are_dated_the_previous_day() {
        use chrono::TimeZone;
        let at = |d: u32, h: u32| chrono::Local.with_ymd_and_hms(2026, 11, d, h, 0, 0).single().expect("local time").timestamp() as f64;
        assert_eq!(fact_date(at(30, 1)), "11/29（日）");
        assert_eq!(fact_date(at(30, 5)), "11/30（月）");
        let turn = |at: f64| Turn { user: "a".into(), reply: "b".into(), at };
        // Midnight does not split a batch, five o'clock does
        assert_eq!(batch(&[turn(at(29, 23)), turn(at(30, 1))]).len(), 2);
        assert_eq!(batch(&[turn(at(30, 1)), turn(at(30, 6))]).len(), 1);
        let night = glean_request(&MemoryState::default(), &[turn(at(30, 1))]);
        assert!(night.messages[3].content.contains("11/29（日） 01:00（夜中。"), "{}", night.messages[3].content);
    }

    #[test]
    fn batch_stops_at_the_day_change() {
        let t = |at: f64| Turn { user: "a".into(), reply: "b".into(), at };
        let day = 86_400.0;
        let same: Vec<Turn> = (0..10).map(|i| t(1_795_800_000.0 + i as f64)).collect();
        assert_eq!(batch(&same).len(), BATCH_TURNS);
        let split = vec![t(1_795_800_000.0), t(1_795_800_000.0 + day), t(1_795_800_000.0 + day)];
        assert_eq!(batch(&split).len(), 1);
        assert!(batch(&[]).is_empty());
    }

    #[test]
    fn json_and_helpers() -> Result<()> {
        assert_eq!(parse_json_object("```json\n{\"a\": 1}\n```")?["a"], 1);
        assert!(parse_json_object("")?.is_empty());
        assert!(parse_json_object("[1]").is_err());
        assert_eq!(parse_json_object("前置き {\"a\": [1]} うしろの文")?["a"][0], 1);
        assert!(looks_secret("API キーは sk-abcdefgh123") && !looks_secret("猫が好き"));
        assert_eq!(undated("10/8（木）: 猫"), "猫");
        assert_eq!(clean_text("  a \n b  ", 10), "a b");
        assert_eq!(content_words("今日はカレーライスを東京駅で"), HashSet::from(["カレーライス".to_string(), "東京駅".to_string()]));
        Ok(())
    }
}
