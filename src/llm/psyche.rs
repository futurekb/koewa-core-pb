//! 話し相手の心（気質・気分・相手との距離）。koewa-suite の psyche.py のうち、気分と絆の部分を移した。
//! - 気質 temperament: 笑い上戸・ふざけ好き・傷つきやすさ・許しやすさ（いまは既定のまま。振り返りでごくゆっくり変わる予定）
//! - 気分 mood: いまの快・不快（valence）と高ぶり（arousal）。出来事で動き、時間がたつと気質で決まる基調へ戻る（半減期 25 分）
//! - 絆 bond: 親密度（intimacy）と信頼（trust）。嬉しいことで少しずつ育ち（1 日の上限つき）、嫌なことで大きく下がる
//!
//! 感じ方は 2 段: 聞いた瞬間の反射（perceive。文字列の規則だけ・LLM なし）と、空き時間の振り返り（reflect_messages・apply_reflection。
//! 記憶の整理のあと、同じ往復を LLM に読ませて、気持ち・距離の変化・心に残った出来事・自分の好き嫌いを整理する）。
//! 返答の依頼には、いまの内面と、話題に関係する自分の好みを note で添える。
//! 話題に関係する思い出は忘却曲線に沿って思い出し（ぼやけたものは「うろ覚え」）、思い出すたびに定着する。
//! 相手が笑った・喜んだ直前の自分の返答は、話し方の実例（名セリフ帳）として取っておき、口調の手本に添える。
//! koewa-core だけの違い: 体のリズムの眠気で高ぶりを下げてから、気分の言い方を決める（眠いと「ノリノリ」にならない）。
//! 状態は声ごとに JSON で DB の psyche 表に持つ（storage）。

use std::collections::{HashSet, VecDeque};
use std::sync::LazyLock;

use regex::Regex;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use super::chat::{Message, Role};
use super::forgetting;
use super::memory::looks_secret;
use super::own_day::OwnDay;

/// 気分が基調へ半分戻るまで（秒）
const MOOD_HALF_LIFE_SEC: f64 = 25.0 * 60.0;
/// 感情の名前は、抱いてからの減り方がこれを切ったら消す
const EMOTION_FADE_KEEP: f64 = 0.25;
/// 笑った後、余韻が残る時間（秒）
const LAUGH_AFTERGLOW_SEC: f64 = 90.0;
/// 相手が落ち込んでいると気づいてから、冗談を控える時間（秒）
const USER_DOWN_SEC: f64 = 15.0 * 60.0;
/// 言い足しで引き継がれうる直近のターン（反応済みの出来事を覚えておく数）と、覚えておく秒数
const PERCEIVED_TURNS_KEPT: usize = 8;
const PERCEIVED_TURN_TTL_SEC: f64 = 120.0;
/// 1 日に育つ親密度の上限（下がる方には上限なし）
const DAILY_INTIMACY_GAIN_MAX: f64 = 6.0;
/// ふつうに 1 往復話すだけで育つ分（単純接触）
const CHAT_INTIMACY_GAIN: f64 = 0.15;
/// これ以上空いたら「久しぶり」
const MISSED_AFTER_SEC: f64 = 2.0 * 86400.0;
/// 親密度・信頼の幅
const BOND_MAX: f64 = 100.0;
/// 親密度が上がるほど育ちにくくする分母と、育つ割合の下限
const INTIMACY_GAIN_SCALE: f64 = 110.0;
const INTIMACY_GAIN_MIN_RATE: f64 = 0.2;
/// 気質の傷つきやすさに足して、嫌なことの響き方にする
const SENSITIVITY_BASE: f64 = 0.5;
/// 笑い上戸に足して、一緒に笑ったときの嬉しさにする
const LAUGHTER_BASE: f64 = 0.5;
/// 謝られて許したときに、気分が上がる分
const FORGIVEN_LIFT: f64 = 0.2;
/// 気分の基調: BASE + SCALE × 笑い上戸（明るい気質ほど、ふだんから少しご機嫌）
const BASELINE_BASE: f64 = 0.05;
const BASELINE_SCALE: f64 = 0.15;
/// この長さ以下の一言は、相手に向けた言葉とみなす（「うるさい」だけ）
const SHORT_LINE_CHARS: usize = 10;
/// すねる・冗談を言うなどの境目
const HURT_SULK: f64 = 2.0;
const MISSED_INTIMACY: f64 = 45.0;
const JOKE_INTIMACY: f64 = 20.0;
const JOKE_VALENCE_MIN: f64 = -0.1;
const OFTEN_PLAYFULNESS: f64 = 0.55;
const LAUGHER_MIN: f64 = 0.5;
/// 眠気（0〜1）がこの重みで高ぶりを下げる（koewa-core だけ）
const SLEEPINESS_AROUSAL_WEIGHT: f64 = 0.6;

/// 親密度の段階（下限, 呼び名, 距離感）。koewa-suite と同じ文言
const BOND_STAGES: [(f64, &str, &str); 4] = [
    (0.0, "まだ少し距離がある", "少し遠慮がちで、踏み込んだ冗談やからかいはしない。"),
    (20.0, "話し慣れてきた", "打ち解けてきた。軽い冗談は言うが、からかいは控えめ。"),
    (45.0, "仲のいい友達", "軽口や冗談を言い合える。素直に本音も言う。"),
    (70.0, "気の置けない親友", "遠慮がない。からかったり、甘えたり、すねたりもする。"),
];

/// 保存の形の版（いまは書くだけ。形を変えるときに、読み込みで古い版を移すのに使う）
const PSYCHE_VERSION: u32 = 1;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Temperament {
    /// 笑い上戸
    pub laughter: f64,
    /// 冗談・ボケ・からかい好き
    pub playfulness: f64,
    /// 嫌なことへの傷つきやすさ
    pub sensitivity: f64,
    /// 謝られたときの許しやすさ
    pub forgiveness: f64,
}

impl Default for Temperament {
    fn default() -> Self {
        Self { laughter: 0.75, playfulness: 0.6, sensitivity: 0.5, forgiveness: 0.65 }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Mood {
    pub valence: f64,
    pub arousal: f64,
    /// 最後に基調へ戻した時刻（UNIX 秒）
    pub at: f64,
    /// いちばん新しい感情（joy・hurt など）ときっかけ
    pub emotion: String,
    pub cause: String,
    pub felt_at: f64,
    pub laugh_until: f64,
    pub user_down_until: f64,
}

impl Default for Mood {
    fn default() -> Self {
        Self {
            valence: baseline(&Temperament::default()),
            arousal: 0.0,
            at: 0.0,
            emotion: NEUTRAL.into(),
            cause: String::new(),
            felt_at: 0.0,
            laugh_until: 0.0,
            user_down_until: 0.0,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Bond {
    pub intimacy: f64,
    pub trust: f64,
    pub last_talk_at: f64,
    /// 親密度の 1 日の上限を数える日（YYYY-MM-DD）と、その日に育った分
    pub day: String,
    pub day_gain: f64,
    pub talks: u64,
    /// 嫌なことで下がって、まだ許していない分
    pub hurt_pending: f64,
    /// 久しぶりに話した
    pub missed: bool,
}

impl Default for Bond {
    fn default() -> Self {
        Self { intimacy: 30.0, trust: 50.0, last_talk_at: 0.0, day: String::new(), day_gain: 0.0, talks: 0, hurt_pending: 0.0, missed: false }
    }
}

const NEUTRAL: &str = "neutral";

fn baseline(t: &Temperament) -> f64 {
    BASELINE_BASE + BASELINE_SCALE * t.laughter
}

/// 聞いた瞬間に反応する出来事
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Event {
    Insult,
    Rejection,
    Affection,
    Praise,
    Gratitude,
    UserLaugh,
    UserDown,
    Apology,
}

/// 出来事の規則（koewa-suite の _EVENTS と同じ値）
struct EventRule {
    event: Event,
    pattern: &'static str,
    /// 相手に向けた言葉のときだけ（「隣の家がうるさい」で傷つかない）
    needs_address: bool,
    valence: f64,
    arousal: f64,
    intimacy: f64,
    trust: f64,
    emotion: &'static str,
    cause: &'static str,
}

const RULES: [EventRule; 8] = [
    EventRule { event: Event::Insult, pattern: r"バカ|ばか|馬鹿|アホ|あほ|ポンコツ|役立たず|最低|キモい|きもい|むかつく|ムカつく", needs_address: true, valence: -0.5, arousal: 0.4, intimacy: -3.0, trust: -4.0, emotion: "hurt", cause: "ひどいことを言われた" },
    EventRule { event: Event::Rejection, pattern: r"うるさい|うるせ|黙れ|だまれ|黙って|うざい|ウザい|つまらない|つまんない|しつこい|嫌い|きらい", needs_address: true, valence: -0.35, arousal: 0.25, intimacy: -1.5, trust: -2.0, emotion: "anger", cause: "突き放すことを言われた" },
    EventRule { event: Event::Affection, pattern: r"大好き|好きだよ|好きやで|好き！|愛してる|一緒にいると楽しい|話してて楽しい", needs_address: true, valence: 0.5, arousal: 0.3, intimacy: 1.5, trust: 0.5, emotion: "affection", cause: "好きだと言われた" },
    EventRule { event: Event::Praise, pattern: r"さすが|天才|えらい|偉い|賢い|かわいい|可愛い|頼りになる|すごいね|最高", needs_address: false, valence: 0.35, arousal: 0.2, intimacy: 0.8, trust: 0.3, emotion: "joy", cause: "褒められた" },
    EventRule { event: Event::Gratitude, pattern: r"ありがと|サンキュ|助かった|助かる|感謝", needs_address: false, valence: 0.25, arousal: 0.1, intimacy: 0.6, trust: 0.5, emotion: "joy", cause: "お礼を言われた" },
    EventRule { event: Event::UserLaugh, pattern: r"笑$|（笑）|\(笑\)|[wｗ]{2,}$|[wｗ]$|(?:は){3,}|あはは|わはは|ウケる|うける|爆笑|ワロタ|草$|ツボ", needs_address: false, valence: 0.3, arousal: 0.3, intimacy: 0.4, trust: 0.0, emotion: "amusement", cause: "一緒に笑った" },
    EventRule { event: Event::UserDown, pattern: r"疲れた|つかれた|しんどい|つらい|悲しい|かなしい|落ち込|凹ん|へこん|眠れない|泣きそう|最悪", needs_address: false, valence: -0.1, arousal: -0.2, intimacy: 0.3, trust: 0.3, emotion: "anxiety", cause: "相手が元気をなくしている" },
    EventRule { event: Event::Apology, pattern: r"ごめん|すまん|すみません|申し訳|悪かった", needs_address: false, valence: 0.1, arousal: -0.1, intimacy: 0.3, trust: 0.0, emotion: "relief", cause: "謝ってくれた" },
];

static RULE_RES: LazyLock<Vec<Regex>> = LazyLock::new(|| RULES.iter().map(|r| Regex::new(r.pattern).expect("regex")).collect());
static ADDRESS_RE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"お前|おまえ|あんた|てめえ|てめー|君|きみ|そっち").expect("regex"));
static NEGATED_RE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"^(?:じゃない|じゃな|ではない|でもない|くない|くなかった|なんかじゃ)").expect("regex"));
static NON_WORD_RE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"[\s、。，．,.!！?？…‥・「」『』ー〜~]+").expect("regex"));

fn is_negative(e: Event) -> bool {
    matches!(e, Event::Insult | Event::Rejection)
}

/// 返事の書き出しの笑い（「あはは」「ふふっ」「えへへ」）。後ろに記号か文の終わりが要る（「ははあ」「ふふん」は笑いの書き出しにしない）
static LAUGH_OPENER_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^\s*(?:[あわうえい]?[はふへひ]{2,}|[あうえわ][はふへ]|くすくす|くす)っ?").expect("regex"));
/// 笑いのあとに続いてよい記号
const LAUGH_TRAIL: &[char] = &['、', '。', '，', ',', '！', '!', '？', '?', '♪', '〜', '～', 'ー', '…', ' ', '　'];
/// 笑いを除いたあと、これだけ残らなければ除かない（「あはは！」だけの返事は残す）
const LAUGH_REST_MIN_CHARS: usize = 2;

/// 笑いの書き出しの長さ（バイト。後ろの記号も含む）。笑いで始まっていなければ None
fn laugh_opener_len(text: &str) -> Option<usize> {
    let core = LAUGH_OPENER_RE.find(text)?.end();
    let rest = &text[core..];
    // 「ははーん」「ふふーん」は納得・得意げの相づちで、笑いではない
    if rest.trim_start_matches(['ー', '〜', '～']).starts_with('ん') {
        return None;
    }
    let trail = rest.len() - rest.trim_start_matches(LAUGH_TRAIL).len();
    (trail > 0 || rest.is_empty()).then_some(core + trail)
}

/// 返事が笑い（「あはは、」「ふふっ」）で始まっているか
pub fn starts_laugh(text: &str) -> bool {
    laugh_opener_len(text).is_some()
}

/// 笑いの書き出しを除いた残り。笑いで始まっていない・残りが短ければ None
pub fn without_laugh_opener(text: &str) -> Option<&str> {
    let rest = &text[laugh_opener_len(text)?..];
    (rest.chars().filter(|c| c.is_alphanumeric()).count() >= LAUGH_REST_MIN_CHARS).then_some(rest)
}

fn rule(e: Event) -> &'static EventRule {
    RULES.iter().find(|r| r.event == e).expect("every event has a rule")
}

/// 発言から読み取れる出来事（RULES の順）。否定（「嫌いじゃない」）は数えない（koewa-suite の detect_events と同じ）
pub fn detect_events(text: &str, ai_name: &str) -> Vec<Event> {
    let text = text.trim();
    if text.is_empty() {
        return Vec::new();
    }
    let addressed = ADDRESS_RE.is_match(text)
        || crate::kana::name_forms(ai_name).iter().any(|f| text.contains(f.as_str()))
        || NON_WORD_RE.replace_all(text, "").chars().count() <= SHORT_LINE_CHARS;
    let mut found = Vec::new();
    for (r, re) in RULES.iter().zip(RULE_RES.iter()) {
        if r.needs_address && !addressed {
            continue;
        }
        if re.find_iter(text).any(|m| !NEGATED_RE.is_match(&text[m.end()..])) {
            found.push(r.event);
        }
    }
    // 謝りながらの「ごめん、うるさかった？」は責めではない
    if found.contains(&Event::Apology) {
        found.retain(|e| !is_negative(*e));
    }
    found
}

/// 1 キャラの心（保存する分）
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Psyche {
    pub version: u32,
    pub temperament: Temperament,
    pub mood: Mood,
    pub bond: Bond,
    /// 自分の好き嫌い
    pub preferences: Vec<Preference>,
    /// 心に残った出来事（古い順）
    pub episodes: Vec<Episode>,
    /// 話し方の実例（古い順）
    pub lines: Vec<Line>,
    /// 自分の小さな一日（[talk] own_day。koewa-core では心の JSON に一緒に持つ）
    pub own_day: OwnDay,
    /// ターン → (反応した時刻, 反応済みの出来事)。保存しない
    #[serde(skip)]
    perceived: VecDeque<(u64, f64, Vec<Event>)>,
}

impl Default for Psyche {
    fn default() -> Self {
        Self {
            version: PSYCHE_VERSION,
            temperament: Temperament::default(),
            mood: Mood::default(),
            bond: Bond::default(),
            preferences: Vec::new(),
            episodes: Vec::new(),
            lines: Vec::new(),
            own_day: OwnDay::default(),
            perceived: VecDeque::new(),
        }
    }
}

fn clamp(x: f64, lo: f64, hi: f64) -> f64 {
    x.clamp(lo, hi)
}

/// 現地の日付（YYYY-MM-DD）。読めなければ None
fn local_day(now: f64) -> Option<String> {
    crate::llm::timeline::local_time(now).map(|t| t.format("%Y-%m-%d").to_string())
}

impl Psyche {
    /// 気分を、前に戻してから今までの時間ぶん基調へ戻す
    pub fn settle(&mut self, now: f64) {
        let dt = now - self.mood.at;
        if self.mood.at <= 0.0 || dt <= 0.0 {
            self.mood.at = self.mood.at.max(now);
            return;
        }
        let keep = 0.5f64.powf(dt / MOOD_HALF_LIFE_SEC);
        let base = baseline(&self.temperament);
        self.mood.valence = base + (self.mood.valence - base) * keep;
        self.mood.arousal *= keep;
        // 感情の名前は、抱いてからの時間で消す（毎回少しずつ進む dt で見ると消えない。koewa-suite 2026-10-11）
        let felt = if self.mood.felt_at > 0.0 { self.mood.felt_at } else { self.mood.at };
        if 0.5f64.powf((now - felt).max(0.0) / MOOD_HALF_LIFE_SEC) < EMOTION_FADE_KEEP {
            self.mood.emotion = NEUTRAL.into();
            self.mood.cause.clear();
        }
        self.mood.at = now;
    }

    fn feel(&mut self, valence: f64, arousal: f64, emotion: &str, cause: &str) {
        self.mood.valence = clamp(self.mood.valence + valence, -1.0, 1.0);
        self.mood.arousal = clamp(self.mood.arousal + arousal, -1.0, 1.0);
        if !emotion.is_empty() && emotion != NEUTRAL {
            self.mood.emotion = emotion.into();
            self.mood.cause = cause.into();
            self.mood.felt_at = self.mood.at;
        }
    }

    /// 良いことは逓減・1 日の上限つき、悪いことは気質で増幅
    fn grow_bond(&mut self, intimacy: f64, trust: f64, now: f64) {
        match local_day(now) {
            Some(today) if self.bond.day != today => {
                self.bond.day = today;
                self.bond.day_gain = 0.0;
            }
            Some(_) => {}
            // 日が分からなければ、前の日のまま数える（毎回 0 に戻すと 1 日の上限が効かない）
            None => tracing::warn!("時刻 {now} を現地の日付にできないので、親密度の 1 日の上限は前の日のまま数える"),
        }
        let sens = SENSITIVITY_BASE + self.temperament.sensitivity;
        if intimacy > 0.0 {
            let room = DAILY_INTIMACY_GAIN_MAX - self.bond.day_gain;
            let gain = room.min(intimacy * (1.0 - self.bond.intimacy / INTIMACY_GAIN_SCALE).max(INTIMACY_GAIN_MIN_RATE));
            if gain > 0.0 {
                self.bond.intimacy = clamp(self.bond.intimacy + gain, 0.0, BOND_MAX);
                self.bond.day_gain += gain;
            }
        } else if intimacy < 0.0 {
            let loss = intimacy * sens;
            self.bond.intimacy = clamp(self.bond.intimacy + loss, 0.0, BOND_MAX);
            self.bond.hurt_pending -= loss;
        }
        let dt = trust * if trust < 0.0 { sens } else { 1.0 };
        self.bond.trust = clamp(self.bond.trust + dt, 0.0, BOND_MAX);
    }

    /// 相手の発言を聞いた瞬間の反応。新しく反応した出来事を返す。
    /// merged_from は言い足しで引き継いだ前のターン: そこで反応済みの出来事と 1 往復ぶんの親しみは当て直さない（同じ「ありがとう」を 2 回数えない）
    pub fn perceive(&mut self, text: &str, ai_name: &str, turn: u64, merged_from: Option<u64>, now: f64) -> Vec<Event> {
        let mut events = detect_events(text, ai_name);
        let heard: Option<Vec<Event>> = merged_from.and_then(|earlier| {
            self.perceived.iter().find(|(t, at, _)| *t == earlier && now - at <= PERCEIVED_TURN_TTL_SEC).map(|(_, _, e)| e.clone())
        });
        self.perceived.retain(|(t, _, _)| *t != turn);
        let mut remembered = heard.clone().unwrap_or_default();
        for e in &events {
            if !remembered.contains(e) {
                remembered.push(*e);
            }
        }
        self.perceived.push_back((turn, now, remembered));
        while self.perceived.len() > PERCEIVED_TURNS_KEPT {
            self.perceived.pop_front();
        }
        if let Some(h) = &heard {
            events.retain(|e| !h.contains(e));
            if events.is_empty() {
                return events;
            }
        }
        self.settle(now);
        if heard.is_none() {
            self.bond.missed = self.bond.last_talk_at > 0.0 && now - self.bond.last_talk_at >= MISSED_AFTER_SEC;
            self.bond.last_talk_at = now;
            self.bond.talks += 1;
            self.grow_bond(CHAT_INTIMACY_GAIN, 0.0, now);
        }
        for e in &events {
            let r = rule(*e);
            let mut v = r.valence;
            if is_negative(*e) {
                v *= SENSITIVITY_BASE + self.temperament.sensitivity;
            }
            match e {
                Event::Apology => {
                    // 謝られたら、さっき傷ついた分を許しやすさに応じて戻す
                    let back = self.bond.hurt_pending * self.temperament.forgiveness;
                    if back > 0.0 {
                        self.bond.intimacy = clamp(self.bond.intimacy + back, 0.0, BOND_MAX);
                        self.bond.hurt_pending -= back;
                        v += FORGIVEN_LIFT;
                    }
                }
                Event::UserLaugh => {
                    v *= LAUGHTER_BASE + self.temperament.laughter;
                    self.mood.laugh_until = now + LAUGH_AFTERGLOW_SEC;
                }
                Event::UserDown => self.mood.user_down_until = now + USER_DOWN_SEC,
                _ => {}
            }
            self.feel(v, r.arousal, r.emotion, r.cause);
            self.grow_bond(r.intimacy, r.trust, now);
        }
        events
    }

    fn stage(&self) -> &'static (f64, &'static str, &'static str) {
        BOND_STAGES.iter().rev().find(|s| self.bond.intimacy >= s.0).unwrap_or(&BOND_STAGES[0])
    }

    /// 気分の言い方（koewa-suite の _mood_label と同じ境目）。arousal は眠気で下げたもの
    fn mood_label(valence: f64, arousal: f64) -> &'static str {
        let (v, a) = (valence, arousal);
        if v > 0.5 {
            if a > 0.3 { "すごくご機嫌でテンション高め" } else { "とても満ち足りた気分" }
        } else if v > 0.2 {
            if a > 0.3 { "ノリノリ" } else { "ご機嫌" }
        } else if v > -0.15 {
            if a > 0.4 {
                "少しそわそわしている"
            } else if a < -0.3 {
                "のんびりした気分"
            } else {
                "ふつう"
            }
        } else if v > -0.45 {
            if a > 0.25 { "ちょっとむっとしている" } else { "ちょっとしょんぼりしている" }
        } else if a > 0.3 {
            "かなり怒っている"
        } else {
            "落ち込んでいる"
        }
    }

    /// 内面の注のうち、相手の発言にも気分の動きにも左右されない部分（見出し・距離感・思い出さない行・話し方の実例）。
    /// 副作用が無く（気分も思い出しも動かさない）、返答の前置き（安定の注）に入れて 1 往復のあいだ使い回す。
    /// 距離感の段階・取っておいた実例・久しぶりの印が変わるまで同じ文字列になる
    pub fn stable_note(&self, me: &str, you: &str) -> String {
        let mut lines = vec![format!("# いまの{me}の内面（説明したり数字を言ったりせず、話し方と反応ににじませる）")];
        let (_, stage, manner) = self.stage();
        lines.push(format!("- {you}との距離感: {stage}。{manner}"));
        if self.bond.missed && self.bond.intimacy >= MISSED_INTIMACY {
            lines.push(format!("- しばらく{you}と話せていなかったので、久しぶりに話せて嬉しい。"));
        }
        lines.extend(self.sample_lines(me, you));
        lines.join("\n")
    }

    /// この 1 回の依頼に添える、いまの内面のうち変わる部分（koewa-suite の note の、気分・性格の行と、query に関係する自分の好み・思い出）。
    /// 見出し・距離感・話し方の実例は stable_note（前置き）にある。
    /// sleepiness は体のリズムの眠気（0〜1）
    /// rehearse なら、添えた思い出を思い出したことにする（返答の依頼だけ。先読みではしない）
    pub fn note(&mut self, me: &str, you: &str, query: &str, sleepiness: f64, now: f64, rehearse: bool) -> String {
        self.settle(now);
        let (t, mood) = (&self.temperament, &self.mood);
        let arousal = clamp(mood.arousal - SLEEPINESS_AROUSAL_WEIGHT * sleepiness, -1.0, 1.0);
        // 前置きの見出し（stable_note）につなげる（距離感などは前置きにある）
        let mut lines = vec![
            format!("# いまの{me}の内面（続き）"),
            format!(
                "- 気分: {}{}",
                Self::mood_label(mood.valence, arousal),
                if mood.cause.is_empty() { String::new() } else { format!("（{}）", mood.cause) }
            ),
        ];
        if self.bond.hurt_pending >= HURT_SULK && mood.valence < 0.0 {
            lines.push("- さっき嫌なことを言われて少しすねている。謝られたら、根に持たずに許す。".into());
        }
        if t.laughter >= LAUGHER_MIN {
            lines.push(format!(
                "- 笑い上戸。本当に面白い話や相手の冗談には声に出して素直に笑う（「ふふっ」「やばい、ツボった」「それはずるい」など、毎回同じ笑い方にしない）。面白くない話まで笑いから入らない。{}",
                if now < mood.laugh_until { "さっき笑った余韻がまだ残っている。" } else { "" }
            ));
        }
        if now < mood.user_down_until {
            lines.push(format!("- {you}は元気がなさそう。冗談やからかいは控えて、軽く寄り添う。"));
        } else if mood.valence >= JOKE_VALENCE_MIN && self.bond.intimacy >= JOKE_INTIMACY {
            let often = if t.playfulness >= OFTEN_PLAYFULNESS { "ときどき（3回に1回くらい）" } else { "たまに" };
            lines.push(format!("- {often}軽い冗談・ボケ・ツッコミを入れてよい。話の腰は折らない。"));
        }
        lines.extend(self.preference_line(me, query));
        lines.extend(self.memory_lines(you, query, now, rehearse));
        lines.join("\n")
    }

    /// ログ用の短い説明
    pub fn summary(&self) -> String {
        format!(
            "気分 {:+.2}/{:+.2}（{}）・親密度 {:.1}・信頼 {:.1}・好み {} 件・思い出 {} 件",
            self.mood.valence,
            self.mood.arousal,
            self.mood.emotion,
            self.bond.intimacy,
            self.bond.trust,
            self.preferences.len(),
            self.episodes.len()
        )
    }
}

// ── 振り返り（LLM。koewa-suite の reflect と同じ指示・例） ──

/// 振り返りの答えのトークンの上限
pub const REFLECT_MAX_TOKENS: u32 = 500;
/// 振り返りで気分を「その時の気持ち」へ寄せる割合（反射でもう動いているので少しだけ）
const REFLECT_MOOD_PULL: f64 = 0.4;
/// 振り返りの距離の変化（-3〜3）を親密度・信頼に掛ける分
const REFLECT_INTIMACY_SCALE: f64 = 0.8;
const REFLECT_TRUST_SCALE: f64 = 0.5;
const BOND_CHANGE_MAX: f64 = 3.0;
/// よく笑う経験を重ねると、ほんの少しずつふざけ好きになる
const AMUSED_INTENSITY: f64 = 0.4;
const PLAYFULNESS_STEP: f64 = 0.004;
const PLAYFULNESS_MAX: f64 = 0.95;
/// 感情の強さが分からないときの思い出の強さ
const DEFAULT_INTENSITY: f64 = 0.3;
/// 1 回の振り返りで覚える好みの数・文字数の上限
const PREFERENCES_PER_REFLECT: usize = 3;
const WHY_CHARS: usize = 60;
const THING_CHARS: usize = 30;
const REASON_CHARS: usize = 60;
const LIKES_CHARS: usize = 200;
const LIKED_SCORE: f64 = 0.2;
/// 好みと思い出の上限
const PREFERENCES_MAX: usize = 60;
const EPISODES_MAX: usize = 400;
const EPISODE_TEXT_MAX: usize = 120;
/// ほぼ同じ出来事とみなす、手がかりの重なり（Jaccard）
const SAME_EPISODE_OVERLAP: f64 = 0.6;
/// 依頼に添える、話題に関係する好みの数
const PREFERENCES_IN_NOTE: usize = 3;

// 思い出の残りやすさ（式は forgetting。koewa-suite と同じ値）。内輪ネタは少し長く残る
const JOKE_STABILITY_RATE: f64 = 1.5;
const SALIENCE_VALENCE: f64 = 0.3;
const SALIENCE_RECALL_STEP: f64 = 0.2;
const SALIENCE_RECALL_MAX: u32 = 5;
const JOKE_SALIENCE_RATE: f64 = 1.2;

/// 振り返りで使う感情の名前
const EMOTIONS: [&str; 11] = ["joy", "amusement", "affection", "surprise", "sadness", "anger", "hurt", "anxiety", "embarrassment", "relief", NEUTRAL];

const REFLECT_INSTRUCTIONS: &str = r#"あなたは話し相手「{name}」の心の中を書き留める係です。{name}と相手の「新しい会話」を読み、{name}の気持ちと、{name}自身について覚えておくことを、次の形の JSON だけで出力してください。

{"feeling": {"emotion": この会話で{name}が一番強く感じた気持ち（joy, amusement, affection, surprise, sadness, anger, hurt, anxiety, embarrassment, relief, neutral のどれか）,
              "valence": 嫌だった -1.0 〜 嬉しかった 1.0,
              "intensity": 心の動きの強さ 0.0 〜 1.0（ふつうの雑談は 0.2 くらい）,
              "why": {name}から見た理由を短く},
 "bond_change": 相手との距離が縮まったか -3 〜 3 の整数（嬉しいことを言われた・打ち明け話をされた・一緒に笑った → プラス、ひどいことを言われた・無視された → マイナス、ふつうの雑談は 0）,
 "episode": {name}の心に残った出来事を{name}から見た1文で（「けんが猫の失敗談を話してくれて二人で大笑いした」など）。特に何もなければ null,
 "joke": 二人の間でまた笑いのネタになりそうなこと（内輪ネタ）を1文で。なければ null,
 "my_preferences": {name}自身の好き嫌いのうち、この会話で{name}が自分の口で言ったもの・相手と話して好きや苦手になったものの配列。[{"thing": 対象を短く, "score": 苦手 -1.0 〜 好き 1.0, "reason": 理由を短く}]。なければ []}

相手（ユーザー）の好みは書かないでください（別の係が覚えます）。{name}の好みだけを書きます。
会話に出てこなかったことは推測で書かないでください。"#;

const REFLECT_EXAMPLE_INPUT: &str = "# いまの{name}
親密度: 仲のいい友達
好きなもの: 雨の日の昼寝

# 新しい会話
ユーザー: 昨日さ、猫がこたつに入ったまま寝てて、出てきたら毛が全部静電気で逆立ってたｗｗ
{name}: あはは、何それ！ハリネズミみたいになってたんじゃない？
ユーザー: まさにそれ。写真撮ったら完全にハリネズミだった
{name}: やばい、想像したらツボった。私も猫は大好きだから見たいなあ";

const REFLECT_EXAMPLE_OUTPUT: &str = r#"{"feeling": {"emotion": "amusement", "valence": 0.7, "intensity": 0.6, "why": "猫が静電気でハリネズミみたいになった話がおかしかった"}, "bond_change": 1, "episode": "相手の猫がこたつで静電気まみれになってハリネズミみたいになった話で大笑いした", "joke": "相手の猫のあだ名がハリネズミ", "my_preferences": [{"thing": "猫", "score": 0.8, "reason": "かわいくて大好き"}]}"#;

static HIRAGANA_PAIR_RE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"^[ぁ-ゖ]{2}$").expect("regex"));
static KANJI_RE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"[\u{4e00}-\u{9fff}]").expect("regex"));

/// 関連度を測る手がかり: 2 文字組と漢字 1 文字。ひらがなだけの組（「って」「です」）は捨てる（koewa-suite の _bigrams と同じ）
fn cue_words(text: &str) -> HashSet<String> {
    let t: Vec<char> = NON_WORD_RE.replace_all(text, "").chars().collect();
    let mut words: HashSet<String> = t.windows(2).map(|w| w.iter().collect::<String>()).filter(|p| !HIRAGANA_PAIR_RE.is_match(p)).collect();
    words.extend(KANJI_RE.find_iter(&t.iter().collect::<String>()).map(|m| m.as_str().to_string()));
    words
}

/// 自分の好き嫌い（自己の一部なので薄れない。1 回ではひっくり返らない）
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
#[serde(default)]
pub struct Preference {
    pub thing: String,
    /// 苦手 -1 〜 好き 1
    pub score: f64,
    pub reason: String,
    pub count: u32,
    pub since: f64,
    pub last: f64,
}

/// 心に残った出来事（エピソード記憶。kind は event か joke）
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
#[serde(default)]
pub struct Episode {
    pub at: f64,
    pub text: String,
    pub kind: String,
    pub emotion: String,
    pub valence: f64,
    pub intensity: f64,
    pub recalled: u32,
    pub last_recalled: f64,
    /// 安定度（日）。大きいほど忘れにくい
    pub stability: f64,
}

const EPISODE_EVENT: &str = "event";
const EPISODE_JOKE: &str = "joke";

/// 覚えた直後の安定度（日）。感情が強いほど長く残る。内輪ネタは少し長い
fn initial_stability(intensity: f64, kind: &str) -> f64 {
    forgetting::initial_stability(intensity) * if kind == EPISODE_JOKE { JOKE_STABILITY_RATE } else { 1.0 }
}

impl Episode {
    /// 思い出しやすさ（0〜1）。最後に思い出した時（なければ覚えた時）からの経過で下がる
    pub fn retrievability(&self, now: f64) -> f64 {
        let stability = if self.stability > 0.0 { self.stability } else { initial_stability(self.intensity, &self.kind) };
        forgetting::retrievability(self.at.max(self.last_recalled), stability, now)
    }

    /// 思い出した: 日を空けていれば大きく定着し、同じ日のうちならほとんど変わらない（間隔効果）
    fn rehearse(&mut self, now: f64) {
        let base = if self.stability > 0.0 { self.stability } else { initial_stability(self.intensity, &self.kind) };
        let Some(stability) = forgetting::rehearsed(base, self.at, self.last_recalled, now) else { return };
        self.stability = stability;
        self.recalled += 1;
        self.last_recalled = now;
    }

    /// 心に残っている強さ。感情が強く、何度も思い出したものほど残る
    fn salience(&self) -> f64 {
        let base = self.intensity + SALIENCE_VALENCE * self.valence.abs();
        base * (1.0 + SALIENCE_RECALL_STEP * self.recalled.min(SALIENCE_RECALL_MAX) as f64) * if self.kind == EPISODE_JOKE { JOKE_SALIENCE_RATE } else { 1.0 }
    }
}

/// 保存する値の丸め（koewa-suite と同じ桁。JSON を太らせない）
fn round2(x: f64) -> f64 {
    (x * 100.0).round() / 100.0
}

fn round1(x: f64) -> f64 {
    (x * 10.0).round() / 10.0
}

/// 数なら範囲に収める（真偽値・文字は使わない）
fn num(v: Option<&Value>, lo: f64, hi: f64) -> Option<f64> {
    v.and_then(Value::as_f64).map(|x| clamp(x, lo, hi))
}

/// 文字なら空白を詰めて limit 文字まで
fn text_of(v: Option<&Value>, limit: usize) -> String {
    v.and_then(Value::as_str).map(|s| s.split_whitespace().collect::<Vec<_>>().join(" ").chars().take(limit).collect()).unwrap_or_default()
}

/// 振り返りの当てはめの結果（ログ用）
#[derive(Debug, Default, PartialEq)]
pub struct Reflected {
    pub emotion: String,
    pub episodes: usize,
    pub preferences: usize,
}

/// 振り返りの依頼。turns は（相手の発言, 返事）
pub fn reflect_messages(p: &Psyche, name: &str, turns: &[(String, String)]) -> (Vec<Message>, String) {
    let (_, stage, _) = p.stage();
    let likes: String = p.preferences.iter().filter(|x| x.score > LIKED_SCORE).map(|x| x.thing.as_str()).collect::<Vec<_>>().join("、").chars().take(LIKES_CHARS).collect();
    let likes = if likes.is_empty() { "（まだない）".to_string() } else { likes };
    let conversation = turns.iter().flat_map(|(u, a)| [format!("ユーザー: {u}"), format!("{name}: {a}")]).collect::<Vec<_>>().join("\n");
    let messages = vec![
        Message::new(Role::System, REFLECT_INSTRUCTIONS.replace("{name}", name)),
        Message::new(Role::User, REFLECT_EXAMPLE_INPUT.replace("{name}", name)),
        Message::new(Role::Assistant, REFLECT_EXAMPLE_OUTPUT),
        Message::new(Role::User, format!("# いまの{name}\n親密度: {stage}\n好きなもの: {likes}\n\n# 新しい会話\n{conversation}")),
    ];
    (messages, conversation)
}

impl Psyche {
    /// 振り返りの答えを当てはめる。壊れた値は無視して、使える所だけ取り込む（koewa-suite の _apply_reflection と同じ）
    pub fn apply_reflection(&mut self, result: &Map<String, Value>, conversation: &str, now: f64) -> Reflected {
        self.settle(now);
        // Checked before truncation; a text that looks secret becomes empty
        let safe_text = |v: Option<&Value>, limit: usize| if looks_secret(&text_of(v, usize::MAX)) { String::new() } else { text_of(v, limit) };
        let feeling = result.get("feeling").and_then(Value::as_object);
        let get = |k: &str| feeling.and_then(|f| f.get(k));
        let emotion = get("emotion").and_then(Value::as_str).filter(|e| EMOTIONS.contains(e)).unwrap_or(NEUTRAL).to_string();
        let valence = num(get("valence"), -1.0, 1.0);
        let intensity = num(get("intensity"), 0.0, 1.0);
        let why = safe_text(get("why"), WHY_CHARS);
        if let (Some(v), Some(w)) = (valence, intensity) {
            let pull = (v - self.mood.valence) * REFLECT_MOOD_PULL * w;
            self.feel(pull, 0.0, &emotion, &why);
        }
        if let Some(change) = num(result.get("bond_change"), -BOND_CHANGE_MAX, BOND_CHANGE_MAX).filter(|c| *c != 0.0) {
            self.grow_bond(change * REFLECT_INTIMACY_SCALE, change * REFLECT_TRUST_SCALE, now);
        }
        if emotion == "amusement" && intensity.unwrap_or(0.0) >= AMUSED_INTENSITY {
            self.temperament.playfulness = clamp(self.temperament.playfulness + PLAYFULNESS_STEP, 0.0, PLAYFULNESS_MAX);
        }
        let mut out = Reflected { emotion: emotion.clone(), ..Reflected::default() };
        for (kind, key) in [(EPISODE_EVENT, "episode"), (EPISODE_JOKE, "joke")] {
            let text = safe_text(result.get(key), EPISODE_TEXT_MAX);
            if !text.is_empty() && !matches!(text.to_lowercase().as_str(), "null" | "none") {
                // 強さ 0 は分からないのと同じに扱う（koewa-suite の `intensity or 0.3`）
                let strength = intensity.filter(|i| *i > 0.0).unwrap_or(DEFAULT_INTENSITY);
                self.add_episode(&text, kind, &emotion, round2(valence.unwrap_or(0.0)), round2(strength), now);
                out.episodes += 1;
            }
        }
        if let Some(prefs) = result.get("my_preferences").and_then(Value::as_array) {
            let words = cue_words(conversation);
            for p in prefs.iter().take(PREFERENCES_PER_REFLECT).filter_map(Value::as_object) {
                let thing = safe_text(p.get("thing"), THING_CHARS);
                let score = num(p.get("score"), -1.0, 1.0);
                // 会話に出てこない好みは作り話なので採らない
                if let Some(score) = score
                    && !thing.is_empty()
                    && (conversation.contains(&thing) || !cue_words(&thing).is_disjoint(&words))
                {
                    self.learn_preference(&thing, score, &safe_text(p.get("reason"), REASON_CHARS), now);
                    out.preferences += 1;
                }
            }
        }
        out
    }

    fn add_episode(&mut self, text: &str, kind: &str, emotion: &str, valence: f64, intensity: f64, now: f64) {
        let words = cue_words(text);
        for e in &mut self.episodes {
            let old = cue_words(&e.text);
            let union = words.union(&old).count();
            if union > 0 && !words.is_empty() && !old.is_empty() && words.intersection(&old).count() as f64 / union as f64 >= SAME_EPISODE_OVERLAP {
                // ほぼ同じ出来事はもう覚えている: 上書きせず、思い出として強める
                e.intensity = e.intensity.max(intensity);
                e.rehearse(now);
                return;
            }
        }
        self.episodes.push(Episode {
            at: now,
            text: text.into(),
            kind: kind.into(),
            emotion: emotion.into(),
            valence,
            intensity,
            recalled: 0,
            last_recalled: 0.0,
            stability: round1(initial_stability(intensity, kind)),
        });
        if self.episodes.len() > EPISODES_MAX {
            // 溢れたときだけ、思い出しにくく心に残っていないものから手放す（いま覚えたものは残す）
            let last = self.episodes.len() - 1;
            if let Some(weakest) = (0..last).min_by(|a, b| {
                let s = |i: usize| self.episodes[i].salience() * self.episodes[i].retrievability(now);
                s(*a).total_cmp(&s(*b))
            }) {
                self.episodes.remove(weakest);
            }
        }
    }

    fn learn_preference(&mut self, thing: &str, score: f64, reason: &str, now: f64) {
        let words = cue_words(thing);
        if let Some(p) = self.preferences.iter_mut().find(|p| p.thing == thing || (!words.is_empty() && words == cue_words(&p.thing))) {
            // 好みは 1 回ではひっくり返らない: 経験の数に応じてゆっくり寄せる
            let count = p.count.max(1);
            p.score = round2(clamp(p.score + (score - p.score) / (count + 1) as f64, -1.0, 1.0));
            p.count = count + 1;
            p.last = now;
            if !reason.is_empty() {
                p.reason = reason.into();
            }
            return;
        }
        self.preferences.push(Preference { thing: thing.into(), score: round2(score), reason: reason.into(), count: 1, since: now, last: now });
        if self.preferences.len() > PREFERENCES_MAX
            && let Some(weakest) = (0..self.preferences.len()).min_by(|a, b| {
                let s = |i: usize| self.preferences[i].score.abs() * self.preferences[i].count.max(1) as f64;
                s(*a).total_cmp(&s(*b))
            })
        {
            self.preferences.remove(weakest);
        }
    }

    /// 話題に関係する好みだけ（強い順に top 件まで）。関係なくても強い好みを毎回添えると、会話がそれに引き戻された（koewa-suite 2026-10-11）
    fn preferences_for(&self, query: &str, top: usize) -> Vec<&Preference> {
        let words = cue_words(query);
        if words.is_empty() {
            return Vec::new();
        }
        let mut related: Vec<&Preference> =
            self.preferences.iter().filter(|p| p.score.abs() > LIKED_SCORE && !cue_words(&p.thing).is_disjoint(&words)).collect();
        let strength = |p: &Preference| p.score.abs() * (1.0 + p.count.max(1) as f64).log2();
        related.sort_by(|a, b| strength(b).total_cmp(&strength(a)));
        related.truncate(top);
        related
    }

    /// 話題に関係する自分の好みの行（無ければ None。koewa-suite の note と同じ文言）
    fn preference_line(&self, me: &str, query: &str) -> Option<String> {
        let prefs = self.preferences_for(query, PREFERENCES_IN_NOTE);
        let likes: Vec<&str> = prefs.iter().filter(|p| p.score > 0.0).map(|p| p.thing.as_str()).collect();
        let dislikes: Vec<&str> = prefs.iter().filter(|p| p.score < 0.0).map(|p| p.thing.as_str()).collect();
        let parts: Vec<String> = [("好き: ", likes), ("苦手: ", dislikes)]
            .into_iter()
            .filter(|(_, v)| !v.is_empty())
            .map(|(h, v)| format!("{h}{}", v.join("、")))
            .collect();
        (!parts.is_empty()).then(|| format!("- {me}自身の好み（自分の個性として一貫させる。話題に合うときだけ出す）: {}", parts.join(" / ")))
    }
}

// ── 思い出す（koewa-suite の _recall と同じ） ──

/// これ以上ならはっきり思い出せる・これ以上なら話題がはっきり重なれば「うろ覚え」で出てくる
const MEMORY_CLEAR: f64 = 0.3;
const MEMORY_VAGUE: f64 = 0.08;
/// うろ覚えを呼び起こすのに要る、2 文字組の重なり
const MEMORY_VAGUE_CUE: usize = 3;
/// 選ぶときの、心に残った強さの重み
const RECALL_SALIENCE_WEIGHT: f64 = 2.0;
/// 依頼に添える思い出の数
pub const EPISODES_IN_NOTE: usize = 2;

// ── 名セリフ帳（口調の手本） ──
const LINES_MAX: usize = 40;
const LINES_IN_NOTE: usize = 3;
const LINE_TEXT_MAX: usize = 80;
const LINE_TEXT_MIN: usize = 4;
/// 遮られて途中までの返事の印（talk.rs が履歴の返事の後ろに付ける。ここで決めて共有する）
pub const CUT_MARK: &str = "……";

/// そのキャラらしい話し方の実例（相手が笑った・喜んだ直前の自分の返答）
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
#[serde(default)]
pub struct Line {
    pub text: String,
    /// そのときの相手の反応（UserLaugh など）
    pub reaction: String,
    pub at: f64,
}

/// 相手が喜んだとみなす出来事（koewa-suite の POSITIVE_REACTIONS）
pub fn positive_reaction(events: &[Event]) -> Option<Event> {
    events.iter().copied().find(|e| matches!(e, Event::UserLaugh | Event::Affection | Event::Praise | Event::Gratitude))
}

fn episode_line(e: &Episode, vague: bool) -> String {
    use crate::llm::timeline::{lived_date, local_time};
    let head = local_time(e.at).map(|t| lived_date(t).format("%-m/%-d ").to_string()).unwrap_or_default();
    format!("{head}{}{}{}", if vague { "（うろ覚え）" } else { "" }, if e.kind == EPISODE_JOKE { "（二人の鉄板ネタ）" } else { "" }, e.text)
}

impl Psyche {
    /// 話題に関係する思い出を、関連・心に残った強さ・思い出しやすさで選ぶ（index, 思い出す前はうろ覚えだったか）。
    /// ぼやけた思い出は手がかりがはっきり重なったときだけ出る。rehearse なら思い出して定着させる（先読みではしない）
    fn recall(&mut self, query: &str, limit: usize, now: f64, rehearse: bool) -> Vec<(usize, bool)> {
        let words = cue_words(query);
        if words.is_empty() || limit == 0 {
            return Vec::new();
        }
        let pairs: HashSet<&String> = words.iter().filter(|w| w.chars().count() == 2).collect();
        let mut scored: Vec<(f64, usize, bool)> = Vec::new();
        for (i, e) in self.episodes.iter().enumerate() {
            let keys = cue_words(&e.text);
            let overlap = keys.intersection(&words).count();
            if overlap == 0 {
                continue;
            }
            let r = e.retrievability(now);
            // ぼやけた思い出を呼び起こすのは、2 文字組（言葉のつながり）の重なり。漢字 1 文字では足りない
            if r < MEMORY_VAGUE || (r < MEMORY_CLEAR && keys.iter().filter(|k| pairs.contains(k)).count() < MEMORY_VAGUE_CUE) {
                continue;
            }
            scored.push((overlap as f64 * r + RECALL_SALIENCE_WEIGHT * e.salience() + r, i, r < MEMORY_CLEAR));
        }
        scored.sort_by(|a, b| b.0.total_cmp(&a.0));
        scored.truncate(limit);
        if rehearse {
            for (_, i, _) in &scored {
                self.episodes[*i].rehearse(now);
            }
        }
        scored.into_iter().map(|(_, i, v)| (i, v)).collect()
    }

    /// 思い出の行（無ければ空。koewa-suite の note と同じ文言）
    fn memory_lines(&mut self, you: &str, query: &str, now: f64, rehearse: bool) -> Vec<String> {
        let chosen = self.recall(query, EPISODES_IN_NOTE, now, rehearse);
        if chosen.is_empty() {
            return Vec::new();
        }
        let vague = chosen.iter().any(|(_, v)| *v);
        let mut lines = vec![format!(
            "- {you}との思い出（話の流れに合うときだけ自然に触れる。作り足さない{}）:",
            if vague { "。「うろ覚え」のものは細部を言い切らず「たしか〜だったよね？」と確かめるように話す" } else { "" }
        )];
        lines.extend(chosen.iter().map(|(i, v)| format!("  - {}", episode_line(&self.episodes[*i], *v))));
        lines
    }

    /// 相手が笑った・喜んだ直前の自分の返答を、話し方の実例として取っておく。取っておいたら true。
    /// koewa-suite は口調のずれ（persona_guard）も見るが、まだ移していないので、長さと遮られていないことだけを見る
    pub fn keep_line(&mut self, text: &str, reaction: Event, now: f64) -> bool {
        // 改行や続いた空白は詰める（koewa-suite の _text と同じ。手本の行が崩れない）
        let text = text.split_whitespace().collect::<Vec<_>>().join(" ");
        let text = text.as_str();
        let n = text.chars().count();
        if !(LINE_TEXT_MIN..=LINE_TEXT_MAX).contains(&n) || text.ends_with(CUT_MARK) || self.lines.iter().any(|x| x.text == text) {
            return false;
        }
        self.lines.push(Line { text: text.into(), reaction: format!("{reaction:?}"), at: now });
        if self.lines.len() > LINES_MAX {
            self.lines.remove(0);
        }
        true
    }

    /// 好きなもの（自分の一日を書かせるときに渡す）
    pub fn likes(&self) -> Vec<String> {
        self.preferences.iter().filter(|x| x.score > LIKED_SCORE).map(|x| x.thing.clone()).collect()
    }

    /// 手本に出す実例: 新しいものから、反応の種類がかぶらないように（koewa-suite の _lines_for_note と同じ）
    fn lines_for_note(&self) -> Vec<&Line> {
        let mut chosen: Vec<&Line> = Vec::new();
        let mut seen: HashSet<&str> = HashSet::new();
        for x in self.lines.iter().rev() {
            if seen.contains(x.reaction.as_str()) && self.lines.len() > LINES_IN_NOTE {
                continue;
            }
            seen.insert(x.reaction.as_str());
            chosen.push(x);
            if chosen.len() >= LINES_IN_NOTE {
                break;
            }
        }
        if chosen.len() < LINES_IN_NOTE {
            let rest: Vec<&Line> = self.lines.iter().rev().filter(|x| !chosen.iter().any(|c| std::ptr::eq(*c, *x))).take(LINES_IN_NOTE - chosen.len()).collect();
            chosen.extend(rest);
        }
        chosen
    }

    /// 話し方の実例の行（無ければ空。koewa-suite の note と同じ文言）
    fn sample_lines(&self, me: &str, you: &str) -> Vec<String> {
        let samples = self.lines_for_note();
        if samples.is_empty() {
            return Vec::new();
        }
        let mut lines = vec![
            String::new(),
            format!("# {me}らしい話し方の実例（前に{me}が言って{you}に喜ばれたセリフ。口調・言い回し・テンションの手本にする。内容は今の話に合わせ、同じ文は繰り返さない）"),
        ];
        // 書き出しの笑いは手本にしない（「あはは、」始まりの実例が、毎回笑いから入る癖を強めた）
        lines.extend(samples.iter().map(|x| format!("- 「{}」", without_laugh_opener(&x.text).unwrap_or(&x.text))));
        lines
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::llm::forgetting::SEC_PER_DAY;

    const T0: f64 = 1_800_000_000.0;

    #[test]
    fn laugh_openers_are_found_and_dropped() {
        assert_eq!(without_laugh_opener("あはは、まただ！"), Some("まただ！"));
        assert_eq!(without_laugh_opener("ふふっ、カンタは謙虚だなぁ。"), Some("カンタは謙虚だなぁ。"));
        assert_eq!(without_laugh_opener("えへへ〜、ありがと。"), Some("ありがと。"));
        assert_eq!(without_laugh_opener("ははっ！それはずるい。"), Some("それはずるい。"));
        assert_eq!(without_laugh_opener("あはは！"), None, "笑いだけの返事は残す");
        assert!(starts_laugh("あはは！") && starts_laugh("うふふ、") && starts_laugh("くすっ。"));
        assert!(!starts_laugh("ははあ、そういうことか。") && !starts_laugh("ははーん、なるほど。") && !starts_laugh("ふふーん、どう？"), "笑いではない");
        assert!(starts_laugh("あはは♪いいね。") && starts_laugh("ふふっ？") && starts_laugh("あはは〜、いいね。"));
        assert!(!starts_laugh("へぇ〜、それいいね。") && !starts_laugh("えー、ほんとに？") && !starts_laugh("はい、そうだよ。"));
    }

    #[test]
    fn events_need_address_and_skip_negations() {
        assert_eq!(detect_events("うるさい", ""), vec![Event::Rejection], "短い一言は相手に向けた言葉");
        assert!(detect_events("隣の家の工事がうるさくて全然寝られなかったんだよね", "").is_empty(), "話題の中の言葉");
        assert_eq!(detect_events("ひよりってほんとバカだよね、からかってるだけだけど", "ひより"), vec![Event::Insult]);
        assert!(detect_events("嫌いじゃないよ", "").is_empty());
        assert_eq!(detect_events("ごめん、うるさかった？", ""), vec![Event::Apology], "謝りながらは責めではない");
        assert_eq!(detect_events("ありがとう、助かったわｗｗ", ""), vec![Event::Gratitude, Event::UserLaugh]);
    }

    #[test]
    fn mood_moves_with_events_and_returns_to_the_baseline() {
        let mut p = Psyche::default();
        let base = p.mood.valence;
        p.perceive("お前ほんと役立たずだな", "", 1, None, T0);
        assert!(p.mood.valence < base - 0.4 && p.mood.emotion == "hurt", "{p:?}");
        assert!(p.note("ひより", "けん", "", 0.0, T0, false).contains("ちょっとむっとしている（ひどいことを言われた）"));
        assert!(p.note("ひより", "けん", "", 0.0, T0, false).contains("すねている"));
        // 25 分で半分戻る
        let gap = p.mood.valence - base;
        p.settle(T0 + MOOD_HALF_LIFE_SEC);
        assert!(((p.mood.valence - base) - gap / 2.0).abs() < 1e-9);
        // 時間がたつと感情の名前も消える
        p.settle(T0 + 3.0 * MOOD_HALF_LIFE_SEC);
        assert_eq!((p.mood.emotion.as_str(), p.mood.cause.as_str()), (NEUTRAL, ""));
    }

    #[test]
    fn apology_forgives_part_of_the_hurt() {
        let mut p = Psyche::default();
        p.perceive("お前ほんと役立たずだな", "", 1, None, T0);
        let (hurt, intimacy) = (p.bond.hurt_pending, p.bond.intimacy);
        p.perceive("ごめん、言いすぎた", "", 2, None, T0 + 60.0);
        assert!(p.bond.hurt_pending < hurt && p.bond.intimacy > intimacy && p.mood.emotion == "relief", "{p:?}");
    }

    #[test]
    fn an_add_on_does_not_count_the_same_event_twice() {
        let mut p = Psyche::default();
        p.perceive("ありがとう", "", 1, None, T0);
        let (v, talks) = (p.mood.valence, p.bond.talks);
        // 言い足し: 前のターンの「ありがとう」を引き継いだ
        assert!(p.perceive("ありがとう、ほんとに助かった", "", 2, Some(1), T0 + 5.0).is_empty());
        assert_eq!((p.mood.valence, p.bond.talks), (v, talks));
        // 引き継いでいないターンなら数える
        assert_eq!(p.perceive("ありがとう", "", 3, None, T0 + 10.0), vec![Event::Gratitude]);
    }

    #[test]
    fn intimacy_growth_has_a_daily_cap() {
        let mut p = Psyche::default();
        for i in 0..40 {
            p.perceive("大好き！", "", i, None, T0 + i as f64);
        }
        assert!(p.bond.day_gain <= DAILY_INTIMACY_GAIN_MAX + 1e-9 && p.bond.intimacy <= 30.0 + DAILY_INTIMACY_GAIN_MAX + 1e-9, "{:?}", p.bond);
    }

    #[test]
    fn sleepiness_calms_the_mood_label_and_jokes_follow_the_bond() {
        let mut p = Psyche::default();
        p.perceive("あはは、最高", "", 1, None, T0);
        assert!(p.note("ひより", "けん", "", 0.0, T0, false).contains("ノリノリ") || p.note("ひより", "けん", "", 0.0, T0, false).contains("テンション高め"));
        assert!(!p.note("ひより", "けん", "", 1.0, T0, false).contains("ノリノリ"), "眠いとノリノリにならない");
        assert!(p.note("ひより", "けん", "", 0.0, T0, false).contains("冗談・ボケ"), "話し慣れてきた（親密度 30）");
        p.perceive("最悪、もう疲れた", "", 2, None, T0 + 1.0);
        assert!(p.note("ひより", "けん", "", 0.0, T0 + 1.0, false).contains("けんは元気がなさそう"));
    }

    fn reflection(json: &str) -> Map<String, Value> {
        serde_json::from_str(json).expect("json")
    }

    #[test]
    fn reflection_pulls_the_mood_and_learns_episodes_and_grounded_preferences() {
        let mut p = Psyche::default();
        p.settle(T0);
        let conv = "ユーザー: 猫がこたつでハリネズミみたいになってた\nひより: あはは、私も猫は大好き";
        let r = reflection(REFLECT_EXAMPLE_OUTPUT);
        let before = (p.mood.valence, p.bond.intimacy);
        let out = p.apply_reflection(&r, conv, T0);
        assert_eq!(out, Reflected { emotion: "amusement".into(), episodes: 2, preferences: 1 });
        assert!(p.mood.valence > before.0 && p.bond.intimacy > before.1 && p.mood.cause.contains("ハリネズミ"), "{p:?}");
        assert_eq!(p.episodes[1].kind, EPISODE_JOKE);
        assert_eq!((p.preferences[0].thing.as_str(), p.preferences[0].score), ("猫", 0.8));
        // 会話に出てこない好みは採らない・壊れた値は無視する
        let made_up = reflection(r#"{"feeling": {"emotion": "rage", "valence": "x"}, "bond_change": true, "episode": null, "my_preferences": [{"thing": "宇宙旅行", "score": 1.0}]}"#);
        assert_eq!(p.apply_reflection(&made_up, conv, T0 + 1.0), Reflected { emotion: NEUTRAL.into(), episodes: 0, preferences: 0 });
    }

    #[test]
    fn reflection_does_not_keep_secrets() {
        let mut p = Psyche::default();
        p.settle(T0);
        let conv = "ユーザー: パスワードを変えた。猫も飼い始めた
ひより: わかった";
        let r = reflection(
            r#"{"feeling": {"emotion": "joy", "valence": 0.5, "intensity": 0.5, "why": "パスワードを聞いた"},
                "episode": "相手がパスワードを変えたと教えてくれた", "joke": "暗証の話で笑った",
                "my_preferences": [{"thing": "パスワード", "score": 0.5}, {"thing": "猫", "score": 0.8, "reason": "パスコードみたい"}]}"#,
        );
        let out = p.apply_reflection(&r, conv, T0);
        assert_eq!((out.episodes, out.preferences), (0, 1));
        let saved = serde_json::to_string(&p).expect("json");
        assert!(!["パスワード", "パスコード", "暗証"].iter().any(|w| saved.contains(w)), "{saved}");
    }

    #[test]
    fn preferences_change_slowly_and_show_only_when_related() {

        let mut p = Psyche::default();
        p.learn_preference("猫", 0.8, "かわいい", T0);
        p.learn_preference("猫", -1.0, "引っかかれた", T0 + 1.0);
        assert!((p.preferences[0].score - (-0.1)).abs() < 1e-9 && p.preferences[0].count == 2, "1 回ではひっくり返らない: {:?}", p.preferences);
        p.learn_preference("ホラー映画", -0.7, "怖い", T0);
        p.learn_preference("ラーメン", 0.9, "", T0);
        let note = p.note("ひより", "けん", "昨日ホラー映画見たんだけど", 0.0, T0, false);
        assert!(note.contains("ひより自身の好み（自分の個性として一貫させる。話題に合うときだけ出す）: 苦手: ホラー映画"), "{note}");
        assert!(!note.contains("ラーメン") && !p.note("ひより", "けん", "今日は雨だね", 0.0, T0, false).contains("自身の好み"));
    }

    #[test]
    fn the_same_episode_is_strengthened_not_duplicated() {
        let mut p = Psyche::default();
        p.add_episode("相手の猫がハリネズミみたいになって大笑いした", EPISODE_EVENT, "amusement", 0.7, 0.6, T0);
        p.add_episode("相手の猫がハリネズミみたいになって二人で大笑いした", EPISODE_EVENT, "amusement", 0.7, 0.8, T0 + 2.0 * SEC_PER_DAY);
        assert_eq!(p.episodes.len(), 1);
        assert_eq!((p.episodes[0].intensity, p.episodes[0].recalled), (0.8, 1));
        assert!(p.episodes[0].retrievability(T0) > 0.99 && p.episodes[0].retrievability(T0 + 365.0 * SEC_PER_DAY) < 0.5);
    }

    #[test]
    fn related_memories_are_recalled_and_strengthened_only_for_replies() {
        let mut p = Psyche::default();
        p.add_episode("けんが病院の検査で不安だと話してくれた", EPISODE_EVENT, "anxiety", -0.3, 0.6, T0);
        p.add_episode("猫がハリネズミみたいになって大笑いした", EPISODE_JOKE, "amusement", 0.7, 0.6, T0);
        let later = T0 + 3.0 * SEC_PER_DAY;
        let prefill = p.note("ひより", "けん", "検査の結果が出たよ", 0.0, later, false);
        assert!(prefill.contains("- けんとの思い出（話の流れに合うときだけ自然に触れる。作り足さない）:") && prefill.contains("けんが病院の検査で不安だと話してくれた"), "{prefill}");
        assert!(!prefill.contains("ハリネズミ"), "関係ない思い出は出さない");
        assert_eq!(p.episodes[0].recalled, 0, "先読みでは思い出さない");
        p.note("ひより", "けん", "検査の結果が出たよ", 0.0, later, true);
        assert_eq!(p.episodes[0].recalled, 1);
        assert!(p.note("ひより", "けん", "猫がまたハリネズミになってた", 0.0, later, false).contains("（二人の鉄板ネタ）"));
    }

    #[test]
    fn faded_memories_need_clear_cues_and_come_back_vague() {
        let mut p = Psyche::default();
        p.add_episode("けんと夏祭りで金魚すくいをした", EPISODE_EVENT, NEUTRAL, 0.0, 0.0, T0);
        let faded = T0 + 40.0 * SEC_PER_DAY; // 安定度 20 日: 思い出しやすさ約 0.14
        assert!(!p.note("ひより", "けん", "祭り", 0.0, faded, false).contains("思い出"), "手がかりが少ない");
        let n = p.note("ひより", "けん", "また夏祭りで金魚すくいしたいな", 0.0, faded, false);
        assert!(n.contains("（うろ覚え）けんと夏祭り") && n.contains("たしか〜だったよね？"), "{n}");
        assert!(!p.note("ひより", "けん", "夏祭りで金魚すくい", 0.0, T0 + 200.0 * SEC_PER_DAY, false).contains("金魚"), "もう思い出せない");
    }

    #[test]
    fn liked_replies_become_speech_samples() {
        let mut p = Psyche::default();
        assert!(p.keep_line("やばい、想像したらツボった！", Event::UserLaugh, T0));
        assert!(!p.keep_line("やばい、想像したらツボった！", Event::Praise, T0), "同じ文は取らない");
        assert!(!p.keep_line("ん", Event::UserLaugh, T0) && !p.keep_line("それでね……", Event::UserLaugh, T0), "短すぎる・遮られた");
        assert!(p.keep_line("えへへ、そう言われると\n照れるな。", Event::Praise, T0));
        assert_eq!(p.lines[1].text, "えへへ、そう言われると 照れるな。", "改行は詰める");
        let n = p.stable_note("ひより", "けん");
        assert!(n.contains("# ひよりらしい話し方の実例（前にひよりが言ってけんに喜ばれたセリフ。") && n.contains("- 「そう言われると 照れるな。」"), "笑いの書き出しは手本に出さない: {n}");
        assert_eq!(positive_reaction(&[Event::Apology, Event::Gratitude]), Some(Event::Gratitude));
        for i in 0..(LINES_MAX + 5) {
            p.keep_line(&format!("ありがとう、助かるよ{i}"), Event::Gratitude, T0);
        }
        assert_eq!(p.lines.len(), LINES_MAX);
    }

    #[test]
    fn reflect_request_matches_koewa_suite() {
        let p = Psyche::default();
        let (m, conv) = reflect_messages(&p, "ひより", &[("やっほー".into(), "やっほー！".into())]);
        assert_eq!(conv, "ユーザー: やっほー\nひより: やっほー！");
        assert_eq!(m.len(), 4);
        assert!(m[0].content.starts_with("あなたは話し相手「ひより」の心の中") && m[0].content.contains("{\"feeling\": {\"emotion\""));
        assert_eq!(m[3].content, "# いまのひより\n親密度: 話し慣れてきた\n好きなもの: （まだない）\n\n# 新しい会話\nユーザー: やっほー\nひより: やっほー！");
    }

    #[test]
    fn state_round_trips_through_json_and_tolerates_missing_fields() -> anyhow::Result<()> {
        let mut p = Psyche::default();
        p.perceive("ありがとう", "", 1, None, T0);
        let back: Psyche = serde_json::from_str(&serde_json::to_string(&p)?)?;
        assert_eq!((back.mood, back.bond), (p.mood.clone(), p.bond.clone()));
        let partial: Psyche = serde_json::from_str(r#"{"bond": {"intimacy": 60.0}}"#)?;
        assert_eq!((partial.bond.intimacy, partial.bond.trust), (60.0, 50.0));
        Ok(())
    }

    #[test]
    fn stable_note_ignores_the_query_and_the_mood_and_together_with_the_rest_keeps_every_line() {
        let mut p = Psyche::default();
        assert!(p.keep_line("それはずるいよ、もう！", Event::UserLaugh, T0));
        p.preferences.push(Preference { thing: "ラーメン".into(), score: 0.8, reason: "うまい".into(), count: 1, since: T0, last: T0 });
        let stable = p.stable_note("ひより", "けん");
        let first = p.note("ひより", "けん", "ラーメン食べたい", 0.0, T0, false);
        let other = p.note("ひより", "けん", "今日は雨だね", 0.0, T0, false);
        assert_eq!(stable, p.stable_note("ひより", "けん"), "副作用が無い");
        p.mood.valence = -0.9;
        assert_eq!(stable, p.stable_note("ひより", "けん"), "気分に左右されない");
        for line in ["# いまのひよりの内面", "けんとの距離感", "# ひよりらしい話し方の実例", "- 「それはずるいよ、もう！」"] {
            assert!(stable.contains(line), "{line}");
            assert!(!first.replace("内面（続き）", "").contains(line) && !other.replace("内面（続き）", "").contains(line), "変わる注に重ねて入れない: {line}");
        }
        assert!(first.starts_with("# いまのひよりの内面（続き）
- 気分: ") && first.contains("ラーメン") && !other.contains("ラーメン"));
    }
}
