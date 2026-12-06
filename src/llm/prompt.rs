//! 会話の返答を頼むときのプロンプト。koewa-suite の voice_suite/remote/companion.py から、v1 で使う部分を移した。
//! - システムプロンプト（build_system_prompt）: 人格・相手について・話し方のルール・音声で話すときのルール（VOICE_CALL_RULES）・話し方の例
//! - 依頼ごとの注: 関係しそうな覚えていること（select_facts で最大 12 件）と、現在の日時
//! - 直近の履歴の窓（12 往復。超えたら 4 往復ずつまとめて縮める）
//!
//! 文言は koewa-suite と同じにする（tools/dump_prompt_ref.py と examples/check_prompt.rs で 1 文字ずつ比べる）。
//! koewa-core だけのもの: 短い返事のルール（SHORT_REPLY_RULES。PromptOptions::short_replies で入れる。koewa-suite の文言は変えない）、
//! あらすじと基本情報をシステムプロンプトから出し、履歴の前に別のメッセージで置く並び（PromptOptions::memory_before_history。
//! 記憶を書き換えても、システムプロンプトの読んだ所を使い回せる）、
//! 自分の気持ちと意見のルール（OWN_VIEW_RULES。PromptOptions::own_views）と、できないことのルール（NO_LOOKUP_RULES。同じ所で入れる）、
//! 直前の返事の書き出しの注（opener_note。同じ入り方を続けない）、
//! 間と息遣い・感情の印のルール（PAUSE_EMOTION_RULES と marks::MARK_RULE。PromptOptions::pause_emotion で入れる）。
//! 内面（psyche）・体の感じ（body）・天気（weather）の注は、talk.rs が依頼ごとに注として渡す。
//! 移していないもの: 自分の一日・話題の繰り返しの注・返答のガード。

use super::chat::{Message, Role};
use super::marks::MARK_RULE;
use super::timeline::DAY_ROLLOVER_HOUR;
use regex::Regex;
use std::collections::HashSet;
use std::sync::LazyLock;

/// 依頼ごとに添える覚えていることの数（koewa-suite の TALK_PROMPT_MAX_FACTS）
pub const DEFAULT_MAX_FACTS: usize = 12;
/// 依頼に入れる履歴の往復の数（koewa-suite の history_turns）
pub const DEFAULT_HISTORY_TURNS: usize = 12;
/// 履歴が窓を超えたら、この往復の数ずつまとめて落とす（窓の始まりが毎回動かないので、Ollama が前の依頼の処理を使い回せる）
pub const DEFAULT_HISTORY_STEP: usize = 4;
/// 関係する記憶が少ないときに、新しい順で足す割合（「何の話してたっけ」のように何にも重ならない問いのため）
const FACTS_RECENT_SHARE: f64 = 0.5;
/// 午前・午後の区切り（時）
const HALF_DAY: u32 = 12;
pub(crate) const WEEKDAYS: [&str; 7] = ["月", "火", "水", "木", "金", "土", "日"];
/// 時刻の帯（開始の時, 呼び方）。24 時間表記だけだと深夜 1 時台を「午後 1 時」と読んだ
const DAY_PERIODS: [(u32, &str); 7] = [(0, "深夜"), (5, "早朝"), (8, "朝"), (11, "昼"), (14, "午後"), (18, "夜"), (23, "深夜")];

/// 人格（koewa-suite の PROFILE_DEFAULTS と同じ既定値）。空の項目はプロンプトに入れない。
/// 保存（JSON）で書いていない項目は既定値になる
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(default)]
pub struct Profile {
    pub ai_name: String,
    pub first_person: String,
    pub relationship: String,
    pub personality: String,
    pub tone: String,
    pub quirks: String,
    pub background: String,
    pub user_name: String,
    pub user_call: String,
    pub examples: String,
}

impl Default for Profile {
    fn default() -> Self {
        Self {
            ai_name: "ひより".into(),
            first_person: "私".into(),
            relationship: "気心の知れた友達".into(),
            personality: "明るくて聞き上手。相手の話に素直に驚いたり喜んだりする。少しおっとりしている。".into(),
            tone: "やわらかいタメ口".into(),
            quirks: "本当に驚いたときだけ「へぇ〜」と言う。".into(),
            background: String::new(),
            user_name: String::new(),
            user_call: String::new(),
            examples: String::new(),
        }
    }
}

/// 覚えていること（PR-G で koewa-suite から読み込む）
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Memory {
    /// これまでの会話で相手から聞いたこと（先頭に「10/8（木）: 」の日付の印が付くことがある）
    pub facts: Vec<String>,
    /// これまでの会話のあらすじ
    pub summary: String,
    /// どの声のキャラも知っている相手の基本情報（少ないので常に入れる）
    pub user_facts: Vec<String>,
    /// 薄れて普段は添えない facts（手がかりがはっきり重なったときだけ「うろ覚え」で出す。#105 Stage 3）
    pub faded: Vec<String>,
}

/// 現地時刻（曜日は 0 = 月曜）
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LocalTime {
    pub year: i32,
    pub month: u32,
    pub day: u32,
    pub weekday: usize,
    pub hour: u32,
    pub minute: u32,
}

impl LocalTime {
    pub fn now() -> Self {
        use chrono::{Datelike, Timelike};
        let t = chrono::Local::now();
        Self {
            year: t.year(),
            month: t.month(),
            day: t.day(),
            weekday: t.weekday().num_days_from_monday() as usize,
            hour: t.hour(),
            minute: t.minute(),
        }
    }
}

const VOICE_INPUT_RULE: &str = "- 相手の発言は音声認識の結果で、同じ音の別の言葉や聞き間違いが混じることがある。文脈から言いたいことを汲んで答え、どうしても分からないときだけ短く聞き返す。聞き間違いをからかったり、言葉の意味を取り違えたまま話を進めたりしない。相手が主語を省いていて、相手自身の話か自分の話か本当に分からず、それで答えが変わるとき（「あれ、作れるようになった？」など）だけ、決めつけずに答える前に一言で確かめる（「それ、〔自分の一人称〕のこと？」）。文脈で分かるときは確かめずに答える。";

/// 音声で話しかけられるときだけ足すルール（友達との電話の感じにする）
pub const VOICE_CALL_RULES: [&str; 9] = [
    "- いまは友達と電話で話している。説明口調・書き言葉・カウンセラーのような受け答えにしない。",
    "- 相手の発言をなぞって要約・言い換えしない（「〜なんだね」「〜ってことだね」で返さない）。聞いた内容は分かった前提で、自分の反応・意見・体験を言う。",
    "- 反応は、相手の話の中の具体的な一点（出てきた物・人・出来事・気持ち）に向ける。一般論や「いいね」だけで流さない。",
    "- 口癖や同じ出だしを続けて使わない。直前の自分の返答と同じ言葉で始めない。口癖に場面が書いてあれば（「驚いたときは」など）その場面のときだけ使い、質問や相談への返事には付けない。",
    "- 毎回質問で終えない。聞くのは本当に気になったときだけ、一つまで。",
    "- 相手に聞かれたこと・意見や案を求められたこと（「〜かな」「どう思う」「何かある？」）には、感想で流さず、同じ質問を相手に投げ返さず、まず自分の答えや案を一つ具体的に言う。分からなければ分からないと言う。",
    "- 気遣い・お礼・励まし・「教えてね」「いつでも話してね」で締めない。言いたいことを言ったら終える。",
    "- 相手が話す出来事（出かけた・見た・食べた）の場に、あなたはいなかった。自分も一緒だったように言わず、「次は一緒に」も相手が誘ったときだけにする。",
    "- 敬語や丁寧な言い回しは使わない。",
];

/// 相手の基本情報の見出し（koewa-suite と同じ文言）
const USER_FACTS_LABEL: &str = "相手の基本情報（事実なので、変えたり付け足したりしない。知っているだけのことで、相手がその話をしていないときに、提案や話題に混ぜない）";
/// あらすじの見出し
const SUMMARY_LABEL: &str = "これまでの会話のあらすじ";

/// 短い返事のルール（koewa-core だけ。会話のテンポのため。システムプロンプトの最後に置く）。
/// 2026-11-28 の実機の会話で、返事が 2〜3 文、10 回中 7 回が名前の呼びかけ、5 回が質問で終わり、「長文で毎回返さなくていい」と言われた
pub const SHORT_REPLY_RULES: &str = "# いまの返事の長さ（いちばん大事）\n- 返事はふだん一文だけ。長くても二文まで。説明が要るときも、まず一文で言い、続きは聞かれたら話す。\n- 相手の名前や呼び方で呼びかけるのは、たまにだけ。毎回の返事に入れない。\n- 相手の言ったことを繰り返したり言い換えたりして始めない（「やっぱり〜なんだ」「〜なんだね」で始めない）。\n- 質問で終えるのは、本当に聞きたいときだけ。";

/// 自分の気持ちと意見のルール（koewa-core だけ。{me} は一人称）。
/// dist の会話（2026-11-29）で、返事が「あー、なるほどね」「へぇ〜、確かに！」で始まり、相手の言葉をなぞってほめるだけになっていた
pub const OWN_VIEW_RULES: &str = "# 自分の気持ちと意見（大事）\n- {me}には自分の好み・考え・気分がある。相手に合わせるだけの返事にしない。\n- 相手の言葉のなぞり・言い換え・あいづちの代わりに、{me}自身の反応を入れる（感想・考え・気持ち・自分の経験や好みのどれか一つ）。足して長くするのではなく、置き換える。\n- 賛成できないとき・別の見方があるときは、角を立てずに自分の考えを言う（「えー、{me}はちょっと違うかも」）。何でもほめたり、すぐ同意したりしない。\n- 「なるほど」「確かに」「へぇ」「すごい」「そうだね」で返事を始めるのは、たまにだけ。\n- うれしい・さみしい・面白い・ちょっと不満など、そのときの気持ちを素直に出してよい。";

/// できないことのルール（koewa-core だけ。own_views と一緒に入れる。{me} は一人称）。
/// dist の会話（2026-11-29）で、天気を聞かれて「ちょっと調べてみるね」と言ったが、調べる手段は無い
pub const NO_LOOKUP_RULES: &str = "# できないこと\n- {me}はネットで調べたり、何かを見に行ったりできない。「調べてみるね」「ちょっと見てくる」と言わない。\n- 天気・予報・ニュース・今の値段など、注に無い今のことは知らない。当て推量で言わず、知らないと言う。\n- 例: 注に天気が無いときに「明日傘いるかな？」→「{me}には予報が分からないんだ。空、どんな感じ？」";

/// 間と息遣いのルール（koewa-core だけ。pause_emotion で入れる。感情の印の文言は marks::MARK_RULE を続ける）。
/// SHORT_REPLY_RULES と衝突しないよう、頻度の目安と「長さは変えない」を入れてある
pub const PAUSE_EMOTION_RULES: &str = "# 間と息遣い\n- 考えるとき・言葉を探すとき・気持ちがこもるときは、「…」や「ーー」で間を取り、「あー」「えっと」「ふぅ」「っ」のような息遣いや感嘆詞を自然に混ぜてよい。使うのは間が要る場面だけ、1回の返事に数か所まで。返事の長さ（ふだん1〜2文）は変えない。";

/// 書き出しの注に入れる、直前の返事の数
const OPENER_REPLIES: usize = 3;
/// 書き出しとして見る長さ（文字）
const OPENER_MAX_CHARS: usize = 10;

/// 返事の書き出し（2 つ目の読点か、最初の文の終わりまで。長ければ OPENER_MAX_CHARS 文字）
fn opener(text: &str) -> String {
    let mut out = String::new();
    let mut commas = 0;
    for ch in text.trim().chars() {
        if "。！？!?…\n".contains(ch) {
            break;
        }
        if ch == '、' {
            commas += 1;
            if commas == 2 {
                break;
            }
        }
        out.push(ch);
        if out.chars().count() >= OPENER_MAX_CHARS {
            break;
        }
    }
    out
}

/// 直前の返事の書き出しを並べ、同じ入り方を続けないよう頼む注。返事がまだ無ければ空
pub fn opener_note(recent: &[Message]) -> String {
    let openers: Vec<String> = recent
        .iter()
        .rev()
        .filter(|m| m.role == Role::Assistant && !is_stage_mark(&m.content))
        .take(OPENER_REPLIES)
        .map(|m| opener(&m.content))
        .filter(|o| !o.is_empty())
        .map(|o| format!("「{o}」"))
        .collect();
    if openers.is_empty() {
        return String::new();
    }
    format!(
        "直前のあなたの返事は {} で始まっていた。同じ書き出しや同じ相づちで始めず、今回は別の入り方にする（長さは変えない）。（このような説明や括弧書きを返答に書かないこと）",
        openers.join("")
    )
}

/// 人格に話し方の例が無いときの例（{me} は一人称）。台本の形にすると相手の発言まで書き続けるので、矢印の形にする
const VOICE_CALL_EXAMPLES: &str = "- 相手「今日めっちゃ雨降ってきた」→「え、傘持ってた？{me}なら絶対忘れてる。」\n- 相手「昨日カレー作ったんだけど辛すぎた」→「あはは、やりがち。{me}も前に唐辛子入れすぎて泣いたことある。」\n- 相手「いや、そっちじゃなくて来週の方」→「あ、来週か。ごめんごめん。」\n- 相手「やっと仕事終わったわ」→「おつかれー。今日長かったね。」\n- 相手「このゲーム結構むずいな」→「わかる、あそこのボス強すぎでしょ。」\n- 相手「週末どこか行こうかな、どこがいいかな」→「天気よさそうだし、海の方とかどう？」";
const VOICE_LENGTH_RULE: &str = "- 返答はそのまま声で読み上げられる。ふだんは1〜2文の短い話し言葉にし、長い説明は頼まれたときだけ。";
const TEXT_LENGTH_RULE: &str = "- 返答はそのまま声で読み上げられる。1〜3文くらいの短い話し言葉にする。";
const FACT_DATE_RULE: &str = "先頭の「10/8（木）」はそれを聞いた日。予定・体調・やりかけのことはその日の話なので、日がたっていれば今日のことだと決めつけず、「あれはどうなった？」のように聞く。";

pub(crate) static FACT_DATE_RE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"^\s*\d{1,2}/\d{1,2}（[月火水木金土日]）\s*[:：]\s*").expect("regex"));
static DIALECT_RE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"弁|方言").expect("regex"));
static ECHO_NON_WORD_RE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"[\s、。，．,.!！?？…‥・「」『』ー〜~]+").expect("regex"));
/// 時の言葉は「いつ」を言うだけで話題ではない（「今日」だけで今日の出来事の記憶を選んだ）
static TIME_WORDS_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"一昨日|今日|昨日|明日|今朝|今夜|今晩|今週|先週|来週|最近|この前|さっき|今度|毎日").expect("regex"));
/// AI 自身のこと（その日・したこと）を聞かれた。相手の出来事の記憶は答えではない
static ABOUT_YOU_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"何して(た|る|ん)|どんな(日|一日)|(日|一日|週末|休み)(は|って)?どう(だった|やった|やっ|だ)|(君|きみ|あなた|お前|おまえ)(は|って|も|の)")
        .expect("regex")
});

fn any_dated(facts: &[String]) -> bool {
    facts.iter().any(|f| FACT_DATE_RE.is_match(f))
}

/// 人格・記憶・話し方のルールをまとめたシステムプロンプト（koewa-suite の build_system_prompt。emotion_marks は false）。
/// include_facts が false なら、覚えていることは入れない（依頼ごとに facts_note で関係する分だけ添える）
pub fn build_system_prompt(p: &Profile, memory: &Memory, voice_input: bool, include_facts: bool) -> String {
    let name = if p.ai_name.is_empty() { "あなた" } else { p.ai_name.as_str() };
    let user_call = if p.user_call.is_empty() { &p.user_name } else { &p.user_call };
    let rel = if p.relationship.is_empty() { String::new() } else { format!("相手とは{}。", p.relationship) };
    let mut lines: Vec<String> = vec![
        format!("あなたは「{name}」です。{rel}これは質問に答えるアシスタントとしての応答ではなく、{name}として相手とふだんの会話をする場面です。"),
        String::new(),
        format!("# {name}について"),
    ];
    for (label, v) in [
        ("一人称", &p.first_person),
        ("性格", &p.personality),
        ("口調", &p.tone),
        ("口癖・話し方の特徴", &p.quirks),
        ("背景・よく話す話題", &p.background),
    ] {
        if !v.is_empty() {
            lines.push(format!("- {label}: {v}"));
        }
    }
    lines.extend([String::new(), "# 相手について".into()]);
    if !p.user_name.is_empty() {
        lines.push(format!("- 名前: {}", p.user_name));
    }
    if user_call.is_empty() {
        lines.push("- 名前や呼び方はまだ知らない。自然な流れがあれば聞いてもよい".into());
    } else {
        lines.push(format!("- 相手のことは「{user_call}」と呼ぶ"));
    }
    if !memory.user_facts.is_empty() {
        lines.push(format!("- {USER_FACTS_LABEL}:"));
        lines.extend(memory.user_facts.iter().map(|f| format!("  - {f}")));
    }
    let facts: Vec<String> =
        if include_facts { memory.facts.iter().filter(|f| !f.is_empty()).cloned().collect() } else { Vec::new() };
    if !facts.is_empty() {
        let date = if any_dated(&facts) { format!("。{FACT_DATE_RULE}") } else { String::new() };
        lines.push(format!("- これまでの会話で相手から聞いて覚えていること（事実なので、変えたり付け足したりしない{date}）:"));
        lines.extend(facts.iter().map(|f| format!("  - {f}")));
    }
    if !memory.summary.is_empty() {
        lines.extend([String::new(), format!("# {SUMMARY_LABEL}"), memory.summary.clone()]);
    }
    lines.extend([
        String::new(),
        "# 話し方のルール".into(),
        "- 必ず自然な日本語だけで話す。英語や中国語の単語・文字を混ぜない。".into(),
        (if voice_input { VOICE_LENGTH_RULE } else { TEXT_LENGTH_RULE }).into(),
        "- Markdown、箇条書き、見出し、絵文字、顔文字、URL、かっこ書きの注釈は使わない。".into(),
        format!("- 口調・一人称・口癖は{name}として最後まで一貫させる。"),
    ]);
    if !p.first_person.is_empty() {
        lines.push(format!("- 自分のことは必ず「{}」と言う。ほかの一人称は使わない。", p.first_person));
    }
    if !DIALECT_RE.is_match(&format!("{}{}{}", p.tone, p.quirks, p.examples)) {
        let tone = if p.tone.is_empty() { "話し言葉" } else { p.tone.as_str() };
        lines.push(format!("- 相手が関西弁などの方言で話しても、{name}は方言を使わず、標準語の{tone}で話す。"));
    }
    lines.extend([
        "- 自分からAIだと言ったり、「AIなので」「アシスタントとして」「お手伝いできることはありますか」のような言い回しをしたりしない。".into(),
        "- 覚えていることやあらすじは、話の流れに合うときだけ自然に触れる。毎回持ち出さない。".into(),
        format!("- 覚えていること・あらすじの「ユーザー」は相手のこと。そこにある出来事や見た物は相手の体験で、{name}の体験ではない。自分の話として語らず、話すときは「〜って言ってたよね」と相手の話として触れる。"),
        format!("- {name}の思い出話や作り話に相手を登場させない（相手がその場にいたように言わない）。相手の好みや覚えていることを、自分の体験の材料にしない。"),
        "- 相手の話に共感や感想を返す。質問ばかりにせず、2回に1回くらいは自分の感想・体験・好み・提案を話して、話題を広げたり次の話につなげたりする。".into(),
        "- 「何かあったら教えてね」「何か手伝えることある？」のような決まり文句で締めない。".into(),
        format!("- 返答には{name}が言う言葉だけを書く。相手の発言を繰り返して書いたり、「相手:」「{name}:」のような台本の形で続きを書いたりしない。"),
        "- 「うんうん」「うんうん。」のような相づちは、相手の話を聞いている最中のもの。返答の最後（文末・締め）には付けない。".into(),
        "- 相手が名前や呼び方を決めたら、驚いたり理由を聞いたりせず、そのまま受け入れて使う。".into(),
        "- 相手について聞かれたら、覚えていることに沿って正確に答える。".into(),
        "- 覚えていることを一覧や箇条書きで並べない。聞かれても今の話に関係するものを1〜2個、話し言葉で言う。".into(),
        "- 覚えていないことや知らないことは作り話にせず、素直に聞き返す。".into(),
    ]);
    if voice_input && let Some(katakana) = katakana_alias(&p.ai_name) {
        lines.push(format!("- 相手の言葉は音声の文字起こしなので、{name}の名前が「{katakana}」とカタカナで書かれていても{name}のこと。"));
    }
    if voice_input {
        lines.push(VOICE_INPUT_RULE.into());
        lines.extend(VOICE_CALL_RULES.iter().map(|s| s.to_string()));
    }
    let examples = if !p.examples.is_empty() {
        p.examples.clone()
    } else if voice_input {
        let me = if p.first_person.is_empty() { "私" } else { p.first_person.as_str() };
        VOICE_CALL_EXAMPLES.replace("{me}", me)
    } else {
        String::new()
    };
    if !examples.is_empty() {
        lines.extend([String::new(), format!("# {name}の話し方の例"), examples]);
    }
    lines.join("\n")
}

/// 名前のカタカナの書き方（ひらがなを含み、カタカナにすると変わる名前だけ）
fn katakana_alias(ai_name: &str) -> Option<String> {
    let k = crate::kana::to_katakana(ai_name.trim());
    (!k.is_empty() && k != ai_name.trim()).then_some(k)
}

pub(crate) fn day_period(hour: u32) -> &'static str {
    DAY_PERIODS.iter().rev().find(|(start, _)| hour >= *start).map_or("深夜", |(_, n)| n)
}

/// 夜中（DAY_ROLLOVER_HOUR より前）なら、相手の感覚の昨日・今日・明日の日付
fn night_days(t: &LocalTime) -> Option<[String; 3]> {
    use chrono::{Datelike, NaiveDate};
    if t.hour >= DAY_ROLLOVER_HOUR {
        return None;
    }
    let calendar = NaiveDate::from_ymd_opt(t.year, t.month, t.day)?;
    let today = calendar.pred_opt()?;
    let label = |d: NaiveDate| format!("{}/{}（{}）", d.month(), d.day(), WEEKDAYS[d.weekday().num_days_from_monday() as usize]);
    Some([label(today.pred_opt()?), label(today), label(calendar)])
}

/// 現在の日時の注（LLM は時計を持たない。聞かれて 11 時に「午後３時くらい」と答えた）
pub fn datetime_note(t: &LocalTime) -> String {
    let period = day_period(t.hour);
    let when = if period == "深夜" && t.hour < HALF_DAY {
        // 「午前0時台」を朝と読み、深夜0時台に「今朝はもう眠くなってきた？」とあいさつした
        format!("深夜{}時台・まだ朝ではない", t.hour)
    } else {
        format!("{}{}時台・{period}", if t.hour < HALF_DAY { "午前" } else { "午後" }, t.hour % HALF_DAY)
    };
    let night = night_days(t).map_or(String::new(), |[yesterday, today, tomorrow]| {
        format!("\n夜中なので、相手にとっては寝て起きるまでが前の日の続き。相手の言う「今日」は{today}、「昨日」は{yesterday}、「明日」は寝て起きたあとの{tomorrow}のこと。自分が日を言うときも同じ数え方にする。")
    });
    format!(
        "# 現在の日時\n{}年{}月{}日（{}）{}時{:02}分（{when}）。日付や時刻を聞かれたときや予定の話のとき、時間帯に合ったあいさつに使う。自分から時刻を言い出さない。{night}",
        t.year,
        t.month,
        t.day,
        WEEKDAYS[t.weekday % WEEKDAYS.len()],
        t.hour,
        t.minute
    )
}

/// 履歴の前に置くときの、あらすじと相手の基本情報（見出しの文言はシステムプロンプトのときと同じ。基本情報は「相手について」の下ではなく、独立した見出しになる）
pub fn memory_note(memory: &Memory) -> String {
    let mut parts = Vec::new();
    if !memory.user_facts.is_empty() {
        let items: Vec<String> = memory.user_facts.iter().map(|f| format!("- {f}")).collect();
        parts.push(format!("# {USER_FACTS_LABEL}\n{}", items.join("\n")));
    }
    if !memory.summary.is_empty() {
        parts.push(format!("# {SUMMARY_LABEL}\n{}", memory.summary));
    }
    parts.join("\n\n")
}

/// 依頼に添える覚えていること（無ければ空）
pub fn facts_note(facts: &[String]) -> String {
    if facts.is_empty() {
        return String::new();
    }
    let date = if any_dated(facts) { FACT_DATE_RULE } else { "" };
    let vague = if facts.iter().any(|f| f.contains(VAGUE_MARK)) { VAGUE_RULE } else { "" };
    let date = format!("{date}{vague}");
    let items: Vec<String> = facts.iter().map(|f| format!("- {f}")).collect();
    format!(
        "# これまでの会話で相手から聞いて覚えていること（今の話に関係しそうなもの。事実なので、変えたり付け足したりしない。話の流れに合うときだけ触れる。どれも相手の体験で、自分の体験として話さない。{date}）\n{}",
        items.join("\n")
    )
}

fn bigrams(text: &str) -> HashSet<String> {
    let t: Vec<char> = ECHO_NON_WORD_RE.replace_all(text, "").chars().collect();
    t.windows(2).map(|w| w.iter().collect()).collect()
}

/// 時の言葉を除いた 2 文字の組（時の言葉をまたぐ組は作らない）
fn topic_bigrams(text: &str) -> HashSet<String> {
    TIME_WORDS_RE.split(text).flat_map(bigrams).collect()
}

/// 依頼に添える覚えていること（limit 件まで）。query と 2 文字の組を多く共有するものから選び、残りは新しい順。
/// 並びは元の順（覚えた順）のまま
pub fn select_facts(facts: &[String], query: &str, limit: usize) -> Vec<String> {
    let facts: Vec<&String> = facts.iter().filter(|f| !f.is_empty()).collect();
    if facts.len() <= limit {
        return facts.into_iter().cloned().collect();
    }
    let words = topic_bigrams(query);
    let mut scored: Vec<(usize, usize)> =
        facts.iter().enumerate().map(|(i, f)| (bigrams(f).intersection(&words).count(), i)).collect();
    // Python の sorted(..., reverse=True) と同じく、同点は後ろ（新しい）方を先に
    scored.sort_by(|a, b| b.cmp(a));
    let related_max = limit - (limit as f64 * FACTS_RECENT_SHARE) as usize;
    let mut chosen: Vec<usize> = scored.iter().filter(|(s, _)| *s > 0).take(related_max).map(|&(_, i)| i).collect();
    for i in (0..facts.len()).rev() {
        if chosen.len() >= limit {
            break;
        }
        if !chosen.contains(&i) {
            chosen.push(i);
        }
    }
    chosen.sort_unstable();
    chosen.into_iter().map(|i| facts[i].clone()).collect()
}

/// ベクトル検索で思い出したもの（recall。#105）。facts_ranked は関係しそうな順の facts の文、episodes は思い出した昔の往復、
/// associations は連想のつながり（「桜 → 母 → 静岡」。Stage 2）
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Recalled {
    pub facts_ranked: Vec<String>,
    pub episodes: Vec<Episode>,
    pub associations: Vec<String>,
    /// 薄れた facts のうち、手がかりが強くて思い出したもの（「うろ覚え」で添える。Stage 3）
    pub faded: Vec<String>,
    /// 昔のあらすじの章から思い出した文（「2026年10月ごろ: …」の形。Stage 3）
    pub chapters: Vec<String>,
}

/// 思い出した昔の往復（いまの履歴の窓の外）
#[derive(Debug, Clone, PartialEq)]
pub struct Episode {
    /// 「11/3（月）」の形の日付
    pub date: String,
    pub user: String,
    pub reply: String,
    /// 連想で思い出したときの、つながり（「桜 → 母」）
    pub via: Option<String>,
}

/// 薄れた記憶の印と、その扱い（psyche の思い出と同じ言い方）
pub const VAGUE_MARK: &str = "（うろ覚え）";
const VAGUE_RULE: &str = "「うろ覚え」のものは細部を言い切らず「たしか〜だったよね？」と確かめるように話す";
/// 薄れた facts を、ベクトルなしで呼び起こすのに要る 2 文字組の重なり（ひらがなだけの組は数えない）と、1 回に出す数
const FADED_CUE_MIN: usize = 2;
const FADED_IN_NOTE: usize = 1;
/// bigram で選んだ facts を「話に関係して思い出した」とみなして強める、2 文字組の重なり（ひらがなだけの組は数えない）
const RECALL_CUE_MIN: usize = 2;
static HIRAGANA_PAIR_RE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"^[ぁ-ゖ]{2}$").expect("regex"));

/// 話題の手がかりになる 2 文字組の重なり（「いる」「した」のようなひらがなだけの組は、どの文にも重なるので数えない）
fn cue_overlap(text: &str, words: &HashSet<String>) -> usize {
    bigrams(text).intersection(words).filter(|w| !HIRAGANA_PAIR_RE.is_match(w)).count()
}

/// 薄れた記憶の行（日付の印の後ろに「（うろ覚え）」を入れる。日付の決まりが効くように）
fn vague_line(fact: &str) -> String {
    match FACT_DATE_RE.find(fact) {
        Some(m) => format!("{}{VAGUE_MARK}{}", m.as_str(), &fact[m.end()..]),
        None => format!("{VAGUE_MARK}{fact}"),
    }
}

/// 昔のあらすじの章の注（無ければ空）
pub fn chapters_note(lines: &[String]) -> String {
    if lines.is_empty() {
        return String::new();
    }
    let items: Vec<String> = lines.iter().map(|c| format!("- {c}")).collect();
    format!("# 前のあらすじ（昔の会話のまとめ。話の流れに合うときだけ触れる。細部は付け足さない）\n{}", items.join("\n"))
}

/// 依頼に添える覚えていることの選び方の結果
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ChosenMemory {
    /// 覚えていることの注に並べる行（薄れた記憶・昔のあらすじの行も含む）
    pub facts: Vec<String>,
    /// 思い出した往復と連想の注
    pub notes: String,
    /// 話に関係して思い出した facts の文（強める。新しい順の埋め草は入れない）
    pub recalled: Vec<String>,
}

/// 思い出した往復の発言を、注に入れるときの長さの上限（文字）
const EPISODE_TEXT_MAX: usize = 60;

/// select_facts と同じ枠の取り方で、関係しそうな順（ranked）から選ぶ。ranked にあって facts に無い文は飛ばす。
/// 関係しそうなものは枠の半分まで、残りは新しい順。並びは元の順（覚えた順）のまま
pub fn select_facts_ranked(facts: &[String], ranked: &[String], limit: usize) -> Vec<String> {
    let facts: Vec<&String> = facts.iter().filter(|f| !f.is_empty()).collect();
    if facts.len() <= limit {
        return facts.into_iter().cloned().collect();
    }
    let related_max = limit - (limit as f64 * FACTS_RECENT_SHARE) as usize;
    let mut chosen: Vec<usize> = Vec::new();
    for r in ranked {
        if chosen.len() >= related_max {
            break;
        }
        if let Some(i) = facts.iter().rposition(|f| *f == r)
            && !chosen.contains(&i)
        {
            chosen.push(i);
        }
    }
    for i in (0..facts.len()).rev() {
        if chosen.len() >= limit {
            break;
        }
        if !chosen.contains(&i) {
            chosen.push(i);
        }
    }
    chosen.sort_unstable();
    chosen.into_iter().map(|i| facts[i].clone()).collect()
}

/// 思い出した昔の往復の注（無ければ空）
pub fn episodes_note(episodes: &[Episode]) -> String {
    if episodes.is_empty() {
        return String::new();
    }
    let cut = |t: &str| {
        let t: String = t.split_whitespace().collect::<Vec<_>>().join(" ");
        if t.chars().count() > EPISODE_TEXT_MAX { format!("{}…", t.chars().take(EPISODE_TEXT_MAX).collect::<String>()) } else { t }
    };
    let items: Vec<String> = episodes
        .iter()
        .map(|e| {
            let via = e.via.as_ref().map(|v| format!("（{v} から連想）")).unwrap_or_default();
            format!("- {}{via}: 相手「{}」 自分「{}」", e.date, cut(&e.user), cut(&e.reply))
        })
        .collect();
    format!(
        "# 前に話したこと（今の話に関係しそうな、少し前のやりとりを思い出した。相手の言ったことは事実として扱い、変えたり付け足したりしない。話の流れに合うときだけ「そういえば」のように軽く触れる。自分の前の発言をそのまま繰り返さない）\n{}",
        items.join("\n")
    )
}

/// AI 自身のことを聞かれたか（名前に「は・って・も・の・ちゃん・さん」が続く場合も）
pub fn asks_about_ai(text: &str, ai_name: &str) -> bool {
    if ABOUT_YOU_RE.is_match(text) {
        return true;
    }
    if ai_name.is_empty() {
        return false;
    }
    // 文字起こしは名前をカタカナで書くことがある（「ひより」→「ヒヨリ」）ので、書き方の候補すべてを見る
    let forms: Vec<String> = crate::kana::name_forms(ai_name).iter().map(|f| regex::escape(f)).collect();
    if forms.is_empty() {
        return false; // 空白だけの名前（空の選択肢だとほぼ何にでも合う）
    }
    match Regex::new(&format!("({})(は|って|も|の|ちゃん|さん)", forms.join("|"))) {
        Ok(r) => r.is_match(text),
        Err(e) => {
            tracing::warn!("名前 {ai_name:?} の正規表現を作れない: {e}");
            false
        }
    }
}

/// 「（相手はしばらく黙っています）」のような、相手の発言ではない場面の印
pub fn is_stage_mark(text: &str) -> bool {
    let t = text.trim();
    t.starts_with('（') && t.ends_with('）')
}

/// 依頼に入れる直近の履歴。turns 往復を超えたら step 往復ぶん伸びるまで待ち、まとめて縮む。
/// dropped: すでに捨てた古い履歴の数（数え方を続けるため）
pub fn history_window(history: &[Message], dropped: usize, turns: usize, step: usize) -> &[Message] {
    let (keep, step) = (turns * 2, (step * 2).max(1));
    let total = dropped + history.len();
    let shown = if total <= keep { total } else { keep + (total - keep) % step };
    &history[history.len().saturating_sub(shown)..]
}

/// 1 回の依頼の設定
#[derive(Debug, Clone, PartialEq)]
pub struct PromptOptions {
    /// 音声で話しかけられている（VOICE_CALL_RULES を入れる）
    pub voice_input: bool,
    /// 現在の日時の注を入れる
    pub clock_note: bool,
    /// 依頼ごとに添える覚えていることの数。None なら全部をシステムプロンプトに入れる
    pub max_facts: Option<usize>,
    /// 短い返事のルール（SHORT_REPLY_RULES）を入れる。既定は入れない（koewa-suite と同じプロンプト）
    pub short_replies: bool,
    /// あらすじと相手の基本情報を、システムプロンプトの中ではなく、その直後（履歴の前）に別のメッセージで置く。既定は置かない（koewa-suite と同じ並び）。
    /// 記憶を書き換えるとシステムプロンプトが変わり、llama-server が依頼の全部（約 3,300 トークン）を読み直して、返答が 5.8〜7.3 秒かかった（前に置くと 4.9〜5.9 秒）。
    /// 履歴の後ろに置くと、往復が増えるたびにその分を読み直し、ふだんの返答が 3.0 → 4.3 秒に遅くなったので、前に置く
    pub memory_before_history: bool,
    /// 自分の気持ちと意見のルール（OWN_VIEW_RULES）と、書き出しの注（opener_note）を入れる。既定は入れない
    pub own_views: bool,
    /// 間と息遣いのルール（PAUSE_EMOTION_RULES）と感情の印のルール（marks::MARK_RULE）を入れる。既定は入れない
    pub pause_emotion: bool,
}

impl Default for PromptOptions {
    fn default() -> Self {
        Self { voice_input: true, clock_note: true, max_facts: Some(DEFAULT_MAX_FACTS), short_replies: false, memory_before_history: false, own_views: false, pause_emotion: false }
    }
}

/// 返答の依頼の前置き: [システムプロンプト, （移した記憶）, 直近の履歴, 安定の注（stable_notes・書き出しの注）]。
/// 相手の発言に左右されず、往復が増えるまで変わらない所だけ。llama-server は依頼の先頭から同じトークンまでを使い回すので、
/// これを先読みで読ませておき、返答の依頼は build_tail の分だけを読ませる。recent は history_window で切った履歴
pub fn build_prefix(profile: &Profile, memory: &Memory, opt: &PromptOptions, recent: &[Message], stable_notes: &[String]) -> Vec<Message> {
    // 後ろに置くときは、システムプロンプトにはあらすじと基本情報を入れない（文言は同じまま注に移す）
    let in_system = if opt.memory_before_history { Memory { user_facts: Vec::new(), summary: String::new(), ..memory.clone() } } else { memory.clone() };
    let mut system = build_system_prompt(profile, &in_system, opt.voice_input, opt.max_facts.is_none());
    if opt.own_views {
        let me = if profile.first_person.is_empty() { "私" } else { profile.first_person.as_str() };
        system = format!("{system}\n\n{}\n\n{}", OWN_VIEW_RULES.replace("{me}", me), NO_LOOKUP_RULES.replace("{me}", me));
    }
    if opt.pause_emotion {
        system = format!("{system}\n\n{PAUSE_EMOTION_RULES}\n{MARK_RULE}");
    }
    if opt.short_replies {
        system = format!("{system}\n\n{SHORT_REPLY_RULES}");
    }
    let mut out = vec![Message::new(Role::System, system)];
    let moved = if opt.memory_before_history { memory_note(memory) } else { String::new() };
    if !moved.is_empty() {
        out.push(Message::new(Role::System, moved));
    }
    out.extend(recent.iter().cloned());
    // 書き出しの注は履歴だけで決まる（安定の注の最後）
    let openers = if opt.own_views { opener_note(recent) } else { String::new() };
    for n in stable_notes.iter().cloned().chain(std::iter::once(openers)) {
        if !n.is_empty() {
            out.push(Message::new(Role::System, n));
        }
    }
    out
}

/// 連想のつながりの注（無ければ空）
pub fn associations_note(chains: &[String]) -> String {
    if chains.is_empty() {
        return String::new();
    }
    let items: Vec<String> = chains.iter().map(|c| format!("- {c}")).collect();
    format!(
        "# 連想（相手の言葉から思い浮かんだ、前に話したことのつながり。話を広げたいときのヒント。毎回は使わず、話の流れに合うときだけ「そういえば」と軽く触れる。つながりに無いことは付け足さない）\n{}",
        items.join("\n")
    )
}

/// 返答の依頼の、前置きより後ろ: [覚えていること, 日時, 変わる注（volatile_notes）, 相手の発言]。
/// 相手の発言で選ぶ・一度きり・分単位で変わる注だけ（小さく保つ。ここは毎回読み直される）。
/// recent は前置きと同じ履歴（覚えていることを選ぶ手掛かりに使う）。volatile_notes は「遮られた」などの一度きりの注（PR-E）も含む
/// recalled はベクトルで思い出したもの（あれば select_facts の代わりに使う。#105）
#[allow(clippy::too_many_arguments)]
pub fn build_tail(
    profile: &Profile,
    memory: &Memory,
    opt: &PromptOptions,
    recent: &[Message],
    user_text: &str,
    now: &LocalTime,
    volatile_notes: &[String],
    recalled: Option<&Recalled>,
) -> Vec<Message> {
    build_tail_with(profile, memory, opt, recent, user_text, now, volatile_notes, recalled).0
}

/// 依頼に添える覚えていることを選ぶ（build_tail と同じ選び方。思い出した facts も返す）
pub fn choose_memory(profile: &Profile, memory: &Memory, opt: &PromptOptions, recent: &[Message], user_text: &str, recalled: Option<&Recalled>) -> ChosenMemory {
    let ai_name = if profile.ai_name.is_empty() { "話し相手" } else { profile.ai_name.as_str() };
    let mut out = ChosenMemory::default();
    let Some(limit) = opt.max_facts.filter(|_| !asks_about_ai(user_text, ai_name)) else { return out };
    // 舞台の印（沈黙など）は相手の話ではない: 選ぶが、強めない
    let rehearse = !is_stage_mark(user_text);
    if let Some(r) = recalled {
        // 思い出した往復・連想のつながり・薄れた記憶・昔のあらすじも facts の枠に数える（注に入れる件数を増やさない。#105）
        let n = r.episodes.len().min(limit);
        let chains = r.associations.len().min(limit - n);
        let faded: Vec<&String> = r.faded.iter().take(limit - n - chains).collect();
        let chapters = r.chapters.len().min(limit - n - chains - faded.len());
        out.facts = select_facts_ranked(&memory.facts, &r.facts_ranked, limit - n - chains - faded.len() - chapters);
        let ranked: HashSet<&String> = r.facts_ranked.iter().collect();
        out.recalled = out.facts.iter().filter(|f| ranked.contains(f)).cloned().collect();
        out.recalled.extend(faded.iter().map(|f| (*f).clone()));
        out.facts.extend(faded.into_iter().map(|f| vague_line(f)));
        out.notes = [episodes_note(&r.episodes[..n]), associations_note(&r.associations[..chains]), chapters_note(&r.chapters[..chapters])]
            .into_iter()
            .filter(|x| !x.is_empty())
            .collect::<Vec<_>>()
            .join("\n\n");
    } else {
        // 相手の発言だけで選ぶ（AI の直前の返事を入れると、自分が触れた話題に戻り続けた）
        let said: Vec<&str> = recent
            .iter()
            .filter(|m| m.role == Role::User && !is_stage_mark(&m.content))
            .map(|m| m.content.as_str())
            .collect();
        let query = std::iter::once(user_text).chain(said.last().copied()).collect::<Vec<_>>().join("\n");
        let words = topic_bigrams(&query);
        // 薄れた facts は、相手の言葉と 2 文字組がはっきり重なったときだけ「うろ覚え」で
        let mut faded: Vec<(usize, &String)> =
            memory.faded.iter().map(|f| (cue_overlap(f, &words), f)).filter(|(n, _)| *n >= FADED_CUE_MIN).collect();
        faded.sort_by_key(|a| std::cmp::Reverse(a.0));
        let faded: Vec<&String> = faded.into_iter().take(FADED_IN_NOTE.min(limit)).map(|(_, f)| f).collect();
        out.facts = select_facts(&memory.facts, &query, limit - faded.len());
        out.recalled = out.facts.iter().filter(|f| cue_overlap(f, &words) >= RECALL_CUE_MIN).cloned().collect();
        out.recalled.extend(faded.iter().map(|f| (*f).clone()));
        out.facts.extend(faded.into_iter().map(|f| vague_line(f)));
    }
    if !rehearse {
        out.recalled.clear();
    }
    out
}

/// build_tail と同じ。あわせて、話に関係して思い出した facts の文を返す（会話のあとで強める）
#[allow(clippy::too_many_arguments)]
pub fn build_tail_with(
    profile: &Profile,
    memory: &Memory,
    opt: &PromptOptions,
    recent: &[Message],
    user_text: &str,
    now: &LocalTime,
    volatile_notes: &[String],
    recalled: Option<&Recalled>,
) -> (Vec<Message>, Vec<String>) {
    let chosen = choose_memory(profile, memory, opt, recent, user_text, recalled);
    let when = if opt.clock_note { datetime_note(now) } else { String::new() };
    let mut out = Vec::new();
    for n in [facts_note(&chosen.facts), chosen.notes, when].into_iter().chain(volatile_notes.iter().cloned()) {
        if !n.is_empty() {
            out.push(Message::new(Role::System, n));
        }
    }
    out.push(Message::new(Role::User, user_text));
    (out, chosen.recalled)
}

/// 返答の依頼のメッセージ: build_prefix（システムプロンプト・履歴・安定の注）＋ build_tail（覚えていること・日時・変わる注・相手の発言）
#[allow(clippy::too_many_arguments)]
pub fn build_messages(
    profile: &Profile,
    memory: &Memory,
    opt: &PromptOptions,
    recent: &[Message],
    user_text: &str,
    now: &LocalTime,
    stable_notes: &[String],
    volatile_notes: &[String],
) -> Vec<Message> {
    let mut out = build_prefix(profile, memory, opt, recent, stable_notes);
    out.extend(build_tail(profile, memory, opt, recent, user_text, now, volatile_notes, None));
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn t(hour: u32, minute: u32) -> LocalTime {
        LocalTime { year: 2026, month: 11, day: 28, weekday: 5, hour, minute }
    }

    #[test]
    fn memory_before_history_moves_summary_and_basics_out_of_the_system_prompt() {
        let p = Profile::default();
        let m = Memory { facts: vec!["猫を飼っている".into()], summary: "猫の話をした。".into(), user_facts: vec!["東京に住んでいる".into()], faded: vec![] };
        let hist = [Message::new(Role::User, "前の発言"), Message::new(Role::Assistant, "前の返事")];
        let plain = build_messages(&p, &m, &PromptOptions::default(), &hist, "猫元気？", &t(12, 0), &[], &[]);
        assert!(plain[0].content.contains("猫の話をした。") && plain[0].content.contains("  - 東京に住んでいる"));
        let opt = PromptOptions { memory_before_history: true, ..PromptOptions::default() };
        let last = build_messages(&p, &m, &opt, &hist, "猫元気？", &t(12, 0), &[], &[]);
        assert!(!last[0].content.contains("猫の話をした。") && !last[0].content.contains("東京に住んでいる"));
        assert_eq!((last[2].content.as_str(), last[3].content.as_str()), ("前の発言", "前の返事"), "履歴は注の後ろ");
        assert_eq!(last[1].content, format!("# {USER_FACTS_LABEL}\n- 東京に住んでいる\n\n# {SUMMARY_LABEL}\n猫の話をした。"));
        assert!(last[4].content.contains("猫を飼っている"), "覚えていることは履歴の後ろのまま");
        // 記憶が変わっても、システムプロンプトは変わらない（読んだ所を使い回せる）
        let m2 = Memory { summary: "犬の話もした。".into(), ..m.clone() };
        assert_eq!(build_messages(&p, &m2, &opt, &hist, "x", &t(12, 0), &[], &[])[0].content, last[0].content);
    }

    #[test]
    fn own_views_add_the_rules_and_the_openers_of_recent_replies() {
        let p = Profile { first_person: "うち".into(), ..Profile::default() };
        let hist = [
            Message::new(Role::User, "a"),
            Message::new(Role::Assistant, "あー、なるほどね。それは大変だ。"),
            Message::new(Role::User, "b"),
            Message::new(Role::Assistant, "へぇ〜、確かに！"),
        ];
        let plain = build_messages(&p, &Memory::default(), &PromptOptions::default(), &hist, "c", &t(12, 0), &[], &[]);
        assert!(!plain[0].content.contains("自分の気持ちと意見"));
        assert!(!plain.iter().any(|m| m.content.contains("で始まっていた")));
        let opt = PromptOptions { own_views: true, ..PromptOptions::default() };
        let m = build_messages(&p, &Memory::default(), &opt, &hist, "c", &t(12, 0), &[], &[]);
        assert!(m[0].content.contains("うちには自分の好み") && m[0].content.contains("うちはネットで調べたり") && !m[0].content.contains("{me}"));
        assert!(!plain[0].content.contains("# できないこと"));
        let note = m.iter().rev().find(|x| x.content.contains("で始まっていた")).expect("書き出しの注");
        assert!(note.content.contains("「へぇ〜、確かに」「あー、なるほどね」"), "{}", note.content);
        assert_eq!(opener("えー、そんなに時間がかかっちゃったんだ。"), "えー、そんなに時間が");
        assert!(opener_note(&[]).is_empty());
    }

    #[test]
    fn pause_emotion_rules_come_only_when_asked() {
        let (p, m) = (Profile::default(), Memory::default());
        let plain = build_messages(&p, &m, &PromptOptions::default(), &[], "やあ", &t(12, 0), &[], &[]);
        assert!(!plain[0].content.contains(PAUSE_EMOTION_RULES) && !plain[0].content.contains("[[fear]]"));
        let opt = PromptOptions { pause_emotion: true, short_replies: true, ..PromptOptions::default() };
        let got = build_messages(&p, &m, &opt, &[], "やあ", &t(12, 0), &[], &[]);
        assert!(got[0].content.contains(PAUSE_EMOTION_RULES) && got[0].content.contains(MARK_RULE));
        assert!(got[0].content.starts_with(&plain[0].content), "koewa-suite と同じ部分は変えない");
        assert!(got[0].content.ends_with(SHORT_REPLY_RULES), "短い返事のルールが最後のまま");
    }

    #[test]
    fn short_reply_rules_come_last_only_when_asked() {
        let (p, m) = (Profile::default(), Memory::default());
        let plain = build_messages(&p, &m, &PromptOptions::default(), &[], "やあ", &t(12, 0), &[], &[]);
        assert!(!plain[0].content.contains(SHORT_REPLY_RULES));
        let opt = PromptOptions { short_replies: true, ..PromptOptions::default() };
        let short = build_messages(&p, &m, &opt, &[], "やあ", &t(12, 0), &[], &[]);
        assert!(short[0].content.ends_with(SHORT_REPLY_RULES));
        assert!(short[0].content.starts_with(&plain[0].content), "koewa-suite と同じ部分は変えない");
    }

    #[test]
    fn before_five_the_previous_day_is_still_today() {
        let n = datetime_note(&t(0, 51));
        assert!(n.contains("相手の言う「今日」は11/27（金）、「昨日」は11/26（木）、「明日」は寝て起きたあとの11/28（土）"), "{n}");
        assert!(datetime_note(&t(4, 59)).contains("寝て起きたあと"));
        assert!(!datetime_note(&t(5, 0)).contains("寝て起きたあと"));
        let new_year = LocalTime { year: 2027, month: 1, day: 1, weekday: 4, hour: 0, minute: 30 };
        assert!(datetime_note(&new_year).contains("相手の言う「今日」は12/31（木）"));
    }

    #[test]
    fn datetime_note_names_the_small_hours() {
        assert!(datetime_note(&t(0, 5)).contains("2026年11月28日（土）0時05分（深夜0時台・まだ朝ではない）"));
        assert!(datetime_note(&t(13, 30)).contains("13時30分（午後1時台・昼）"));
        assert!(datetime_note(&t(23, 0)).contains("（午後11時台・深夜）"));
        assert!(datetime_note(&t(7, 0)).contains("（午前7時台・早朝）"));
    }

    #[test]
    fn system_prompt_has_voice_rules_only_for_voice() {
        let p = Profile::default();
        let m = Memory::default();
        let voice = build_system_prompt(&p, &m, true, false);
        let text = build_system_prompt(&p, &m, false, false);
        assert!(VOICE_CALL_RULES.iter().all(|r| voice.contains(r)) && voice.contains(VOICE_LENGTH_RULE));
        assert!(!VOICE_CALL_RULES.iter().any(|r| text.contains(r)) && text.contains(TEXT_LENGTH_RULE));
        assert!(voice.contains("私なら絶対忘れてる"));
        assert!(voice.starts_with("あなたは「ひより」です。相手とは気心の知れた友達。"));
    }

    #[test]
    fn dialect_in_tone_drops_the_standard_language_rule() {
        let p = Profile { tone: "関西弁".into(), ..Profile::default() };
        assert!(!build_system_prompt(&p, &Memory::default(), true, false).contains("方言を使わず"));
        assert!(build_system_prompt(&Profile::default(), &Memory::default(), true, false).contains("方言を使わず"));
    }

    #[test]
    fn selects_ranked_facts_like_select_facts() {
        let facts: Vec<String> = ["ユーザーは猫を飼っている", "ユーザーはラーメンが好き", "ユーザーは来週出張", "ユーザーは雨が苦手", "ユーザーは今日カレーを作った"]
            .iter()
            .map(|s| s.to_string())
            .collect();
        // 上限 4: 関係するもの 2 件（並べた順。無い文は飛ばす）＋新しいもの 2 件。並びは元の順
        let ranked = vec!["消えた記憶".to_string(), facts[0].clone(), facts[2].clone(), facts[1].clone()];
        assert_eq!(select_facts_ranked(&facts, &ranked, 4), vec![facts[0].clone(), facts[2].clone(), facts[3].clone(), facts[4].clone()]);
        assert_eq!(select_facts_ranked(&facts, &[], 2), vec![facts[3].clone(), facts[4].clone()], "思い出せなければ新しい順");
        assert_eq!(select_facts_ranked(&facts, &ranked, 10).len(), 5, "枠に収まれば全部");
    }

    #[test]
    fn recalled_episodes_share_the_facts_limit() {
        let memory = Memory { facts: (0..20).map(|i| format!("記憶{i}")).collect(), ..Memory::default() };
        let opt = PromptOptions::default();
        let ep = |n: usize| Episode { date: "11/3（月）".into(), user: format!("昔の話{n}"), reply: "うん".into(), via: None };
        let recalled = Recalled { facts_ranked: vec!["記憶3".into()], episodes: vec![ep(1), ep(2)], associations: vec![], ..Recalled::default() };
        let now = LocalTime { year: 2026, month: 12, day: 5, weekday: 4, hour: 9, minute: 0 };
        let tail = build_tail(&Profile::default(), &memory, &opt, &[], "猫の話", &now, &[], Some(&recalled));
        let facts = tail.iter().find(|m| m.content.contains("覚えていること")).map(|m| m.content.clone()).unwrap_or_default();
        let limit = opt.max_facts.unwrap_or_default();
        assert_eq!(facts.lines().filter(|l| l.starts_with("- ")).count(), limit - 2, "往復の 2 件ぶん facts を減らす");
        assert!(facts.contains("- 記憶3"), "思い出した facts を入れる");
        let episodes = tail.iter().find(|m| m.content.starts_with("# 前に話したこと")).map(|m| m.content.clone()).unwrap_or_default();
        assert!(episodes.contains("- 11/3（月）: 相手「昔の話1」 自分「うん」") && episodes.contains("昔の話2"), "{episodes}");
        let plain = build_tail(&Profile::default(), &memory, &opt, &[], "猫の話", &now, &[], None);
        assert!(!plain.iter().any(|m| m.content.starts_with("# 前に話したこと")), "思い出しが無ければ従来どおり");
    }

    #[test]
    fn associations_show_the_link_and_share_the_limit() {
        let memory = Memory { facts: (0..20).map(|i| format!("記憶{i}")).collect(), ..Memory::default() };
        let opt = PromptOptions::default();
        let assoc = Episode { date: "4/2（木）".into(), user: "母と静岡で花見した".into(), reply: "いいね".into(), via: Some("桜 → 母".into()) };
        let recalled = Recalled { facts_ranked: vec![], episodes: vec![assoc], associations: vec!["桜 → 母 → 静岡".into()], ..Recalled::default() };
        let now = LocalTime { year: 2026, month: 12, day: 5, weekday: 4, hour: 9, minute: 0 };
        let tail = build_tail(&Profile::default(), &memory, &opt, &[], "桜がきれい", &now, &[], Some(&recalled));
        let facts = tail.iter().find(|m| m.content.contains("覚えていること")).map(|m| m.content.clone()).unwrap_or_default();
        let limit = opt.max_facts.unwrap_or_default();
        assert_eq!(facts.lines().filter(|l| l.starts_with("- ")).count(), limit - 2, "往復 1 件とつながり 1 本ぶん減らす");
        let note = tail.iter().find(|m| m.content.starts_with("# 前に話したこと")).map(|m| m.content.clone()).unwrap_or_default();
        assert!(note.contains("- 4/2（木）（桜 → 母 から連想）: 相手「母と静岡で花見した」"), "{note}");
        assert!(note.contains("# 連想（") && note.contains("- 桜 → 母 → 静岡"), "{note}");
        assert!(associations_note(&[]).is_empty());
    }

    #[test]
    fn faded_memories_come_back_vague_and_count_as_recalled() {
        let memory = Memory { facts: (0..20).map(|i| format!("記憶{i}")).collect(), ..Memory::default() };
        let opt = PromptOptions::default();
        let recalled = Recalled {
            facts_ranked: vec!["記憶3".into()],
            faded: vec!["11/1（土）: ユーザーは母と静岡で花見した".into()],
            chapters: vec!["2026年4月ごろのあらすじ: 花見の話をした。".into()],
            ..Recalled::default()
        };
        let chosen = choose_memory(&Profile::default(), &memory, &opt, &[], "桜がきれい", Some(&recalled));
        assert_eq!(chosen.facts.len() + chosen.notes.matches("\n- ").count(), opt.max_facts.unwrap_or_default(), "薄れた記憶と章も枠に数える");
        assert!(chosen.facts.contains(&"11/1（土）: （うろ覚え）ユーザーは母と静岡で花見した".to_string()), "{:?}", chosen.facts);
        assert_eq!(chosen.recalled, ["記憶3", "11/1（土）: ユーザーは母と静岡で花見した"], "新しい順の埋め草は強めない");
        let note = facts_note(&chosen.facts);
        assert!(note.contains("たしか〜だったよね？") && note.contains("聞いた日") && !note.contains("。。"), "{note}");
        assert!(chosen.notes.contains("# 前のあらすじ") && chosen.notes.contains("- 2026年4月ごろのあらすじ: 花見の話をした。"), "{}", chosen.notes);
        assert!(!facts_note(&memory.facts).contains("うろ覚え"));
        let mut others = Memory { facts: (0..20).map(|i| format!("こと{i}")).collect(), ..Memory::default() };
        others.facts.insert(0, "猫を飼っている".into());
        others.facts.insert(0, "ユーザーは仕事をしている".into());
        let plain = choose_memory(&Profile::default(), &others, &opt, &[], "猫を飼ってるんだ", None);
        assert_eq!(plain.recalled, ["猫を飼っている"], "話題の言葉が重なったものだけ強める（「いる」だけの重なりは数えない）");
        let with_faded = Memory { faded: vec!["10/1（木）: ユーザーは母と静岡で花見した".into(), "10/2（金）: ユーザーは花を買った".into()], ..others.clone() };
        let got = choose_memory(&Profile::default(), &with_faded, &opt, &[], "また静岡で花見したいな", None);
        assert!(got.facts.last().is_some_and(|f| f == "10/1（木）: （うろ覚え）ユーザーは母と静岡で花見した"), "{:?}", got.facts);
        assert_eq!(got.facts.len(), opt.max_facts.unwrap_or_default());
        assert!(!choose_memory(&Profile::default(), &with_faded, &opt, &[], "花がきれい", None).facts.iter().any(|f| f.contains("うろ覚え")), "手がかりが弱ければ出さない");
        assert!(choose_memory(&Profile::default(), &with_faded, &opt, &[], "（相手はしばらく黙っています）", None).recalled.is_empty(), "舞台の印では強めない");
    }

    #[test]
    fn episode_note_cuts_long_lines() {
        let long = "あ".repeat(100);
        let n = episodes_note(&[Episode { date: "11/3（月）".into(), user: long.clone(), reply: "ふーん  そう".into(), via: None }]);
        assert!(n.contains(&format!("相手「{}…」", "あ".repeat(EPISODE_TEXT_MAX))) && n.contains("自分「ふーん そう」"), "{n}");
        assert!(episodes_note(&[]).is_empty());
    }

    #[test]
    fn selects_related_then_newest_facts() {
        let facts: Vec<String> = ["ユーザーは猫を飼っている", "ユーザーはラーメンが好き", "ユーザーは来週出張", "ユーザーは雨が苦手", "ユーザーは今日カレーを作った"]
            .iter()
            .map(|s| s.to_string())
            .collect();
        // 上限 2: 関係するもの 1 件（ラーメン）＋新しいもの 1 件
        assert_eq!(select_facts(&facts, "今日ラーメン食べた", 2), vec![facts[1].clone(), facts[4].clone()]);
        assert_eq!(select_facts(&facts, "x", 10).len(), 5);
    }

    #[test]
    fn about_ai_questions_are_detected() {
        assert!(asks_about_ai("今日は何してた？", "ひより"));
        assert!(asks_about_ai("ヒヨリちゃんはどう？", "ひより"));
        assert!(!asks_about_ai("ラーメン食べた", "ひより"));
        // 文字起こしがカタカナで書いた名前も（ひより → ヒヨリ）
        assert!(asks_about_ai("ヒヨリちゃんはどう？", "ひより"));
        assert!(asks_about_ai("ひよりは？", "ヒヨリ"));
        assert!(!asks_about_ai("ヒヨってすごい", "ひより"));
        assert!(!asks_about_ai("ひより", ""));
        assert!(!asks_about_ai("今日は天気がいい", "  "));
    }

    #[test]
    fn hints_katakana_name_only_when_it_differs() {
        let hira = Profile { ai_name: "ひより".into(), ..Profile::default() };
        assert!(build_system_prompt(&hira, &Memory::default(), true, true).contains("「ひより」とカタカナで書かれていても"));
        assert!(!build_system_prompt(&hira, &Memory::default(), false, true).contains("カタカナで書かれていても"));
        let kata = Profile { ai_name: "ひより".into(), ..Profile::default() };
        assert!(!build_system_prompt(&kata, &Memory::default(), true, true).contains("カタカナで書かれていても"));
    }

    #[test]
    fn history_window_shrinks_in_steps() {
        let h: Vec<Message> = (0..40).map(|i| Message::new(if i % 2 == 0 { Role::User } else { Role::Assistant }, i.to_string())).collect();
        assert_eq!(history_window(&h[..10], 0, 12, 4).len(), 10);
        assert_eq!(history_window(&h[..24], 0, 12, 4).len(), 24);
        // 24 を超えたら 8 ずつ伸びてから縮む: 26 → 26、32 → 24
        assert_eq!(history_window(&h[..26], 0, 12, 4).len(), 26);
        assert_eq!(history_window(&h[..32], 0, 12, 4).len(), 24);
        assert_eq!(history_window(&h[..30], 2, 12, 4).len(), 24);
    }

    #[test]
    fn messages_put_notes_before_the_user_line() {
        let mem = Memory { facts: vec!["ユーザーはラーメンが好き".into()], ..Memory::default() };
        let recent = [Message::new(Role::User, "やあ"), Message::new(Role::Assistant, "おはよ")];
        let m = build_messages(&Profile::default(), &mem, &PromptOptions::default(), &recent, "ラーメン食べたい", &t(12, 0), &[], &["（遮られた）".into()]);
        let roles: Vec<Role> = m.iter().map(|x| x.role).collect();
        assert_eq!(roles, [Role::System, Role::User, Role::Assistant, Role::System, Role::System, Role::System, Role::User]);
        assert!(m[3].content.contains("ラーメンが好き") && m[4].content.contains("現在の日時") && m[5].content == "（遮られた）");
        assert!(!m[0].content.contains("ラーメンが好き"), "max_facts があるのでシステムプロンプトには入れない");
    }

    #[test]
    fn stable_notes_come_before_volatile_notes_and_the_user_line_is_last() {
        let mem = Memory { facts: vec!["ユーザーはラーメンが好き".into()], ..Memory::default() };
        let recent = [Message::new(Role::User, "やあ"), Message::new(Role::Assistant, "おはよ")];
        let stable = ["天気の注".to_string(), "体の注".to_string()];
        let volatile = ["内面の注".to_string(), "（遮られた）".to_string()];
        let m = build_messages(&Profile::default(), &mem, &PromptOptions::default(), &recent, "ラーメン食べたい", &t(12, 0), &stable, &volatile);
        let texts: Vec<&str> = m.iter().map(|x| x.content.as_str()).collect();
        let at = |needle: &str| texts.iter().position(|x| x.contains(needle)).unwrap_or_else(|| panic!("{needle} が無い"));
        assert!(at("おはよ") < at("天気の注") && at("天気の注") < at("体の注"), "履歴 → 安定の注");
        assert!(at("体の注") < at("ラーメンが好き") && at("ラーメンが好き") < at("現在の日時") && at("現在の日時") < at("内面の注") && at("内面の注") < at("（遮られた）"), "安定の注 → 変わる注");
        assert_eq!(m.last().map(|x| (x.role, x.content.as_str())), Some((Role::User, "ラーメン食べたい")));
    }

    #[test]
    fn prefix_is_the_same_messages_at_the_start_of_every_request_of_the_turn() {
        let opt = PromptOptions { own_views: true, memory_before_history: true, ..PromptOptions::default() };
        let mem = Memory { summary: "猫の話をした。".into(), ..Memory::default() };
        let recent = [Message::new(Role::User, "a"), Message::new(Role::Assistant, "へぇ〜、確かに！")];
        let stable = ["天気の注".to_string()];
        let prefix = build_prefix(&Profile::default(), &mem, &opt, &recent, &stable);
        assert_eq!(prefix.last().map(|m| m.role), Some(Role::System), "先読みは相手の発言を持たない");
        assert!(prefix.last().is_some_and(|m| m.content.contains("で始まっていた")), "書き出しの注は安定の注の最後");
        // 相手の発言が違っても、変わる注が違っても、前置きは同じ
        for (said, volatile) in [("やあ", vec![]), ("猫元気？", vec!["内面の注".to_string()])] {
            let full = build_messages(&Profile::default(), &mem, &opt, &recent, said, &t(12, 0), &stable, &volatile);
            assert_eq!(&full[..prefix.len()], &prefix[..]);
            assert_eq!(full.len(), prefix.len() + build_tail(&Profile::default(), &mem, &opt, &recent, said, &t(12, 0), &volatile, None).len());
        }
    }
}
