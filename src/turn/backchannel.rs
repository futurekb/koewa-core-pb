//! 相づち（koewa-suite の voice_suite/stt/backchannel_policy.py の、相手のターンの中の「間」で鳴らす部分）。
//! ターンの状態機械（manager）が「間（Holding）」と判定したとき、その間ごとに 1 回だけ、
//! 短い反応（「うん」「なるほど」「確かに」…）を鳴らすか黙るかを決める。ターンは取らない。
//!
//! 鳴らすのは、次のときだけ:
//! - 言いかけ（Incomplete）の間で、間が 0.65 秒以上（区切り器の区間が閉じてから。相づちの音が相手の区間に混ざらない）。
//! - 確定まで 0.6 秒以上残っている（短い音を鳴らす余裕）。
//! - 前の相づちから 4 秒以上・1 ターンに 3 回まで・声が 1.2 秒以上・前の相づちから 6 文字以上増えた。
//! - 問いかけ（「〜か」「〜？」）ではない（答えるべきで、うなずくところではない）。
//!
//! 種類は文字列の規則で選ぶ（LLM は使わない）: 言い直し → 「あ、そっちか」、考え中 → 「んー」、同意を誘う → 「確かに」、
//! 新しい話 → 「へえ」「なるほど」、それ以外 → 「うん」。語は koewa-suite の settings/ja_speech_lexicon.yaml の backchannel を写したもの。
//!
//! 移していないもの: 学習した推定器（TurnStateEstimator。manager も移していないので、規則の言いかけで決める）と
//! 声の高さ（語尾が上がる → 「うん？」）、笑い・ため息の検出（「ふふっ」「んー…」）、意味の分類（semantic）、
//! 話している最中に重ねる相づち（overlap）、相手の声の大きさに合わせた音量。
//!
//! 時刻はすべて引数（秒）。音・スレッドは持たない。

use super::endpoint::Completeness;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BackchannelKind {
    None,
    /// 説明が続いている: 「うん」
    AckShort,
    /// 同意を誘う意見: 「確かに」
    AckAgree,
    /// 新しい話・驚き: 「へえ」「なるほど」
    AckInterest,
    /// 考え中: 「んー」
    AckHesitate,
    /// 言い直した: 「あ、そっちか」
    AckRepair,
}

impl BackchannelKind {
    pub fn as_str(self) -> &'static str {
        match self {
            BackchannelKind::None => "none",
            BackchannelKind::AckShort => "ack_short",
            BackchannelKind::AckAgree => "ack_agree",
            BackchannelKind::AckInterest => "ack_interest",
            BackchannelKind::AckHesitate => "ack_hesitate",
            BackchannelKind::AckRepair => "ack_repair",
        }
    }
}

/// 種類ごとの言い回し（koewa-suite の TALK_BACKCHANNEL_PHRASES。読点を入れると間の無音で長くなる）
pub const PHRASES: &[(BackchannelKind, &[&str])] = &[
    (BackchannelKind::AckShort, &["うん", "うんうん"]),
    (BackchannelKind::AckAgree, &["確かに", "それはそう"]),
    (BackchannelKind::AckInterest, &["へえ", "なるほど"]),
    (BackchannelKind::AckHesitate, &["んー"]),
    (BackchannelKind::AckRepair, &["あ、そっちか"]),
];

/// 鳴らす条件（koewa-suite の BackchannelConfig の既定）
#[derive(Debug, Clone, PartialEq)]
pub struct BackchannelConfig {
    /// 反応する前の無音（秒）。区切り器の SILENCE_SEC 0.6 以上（相手の区間が閉じてから鳴らす）
    pub min_pause_sec: f64,
    /// 確定まで残っていないといけない無音（秒）
    pub min_headroom_sec: f64,
    pub min_interval_sec: f64,
    pub max_per_turn: usize,
    /// これより短い発話（「ねえ、」・短い質問）には相づちしない
    pub min_voiced_sec: f64,
    pub min_new_chars: usize,
}

impl Default for BackchannelConfig {
    fn default() -> Self {
        Self { min_pause_sec: 0.65, min_headroom_sec: 0.6, min_interval_sec: 4.0, max_per_turn: 3, min_voiced_sec: 1.2, min_new_chars: 6 }
    }
}

/// 間のある瞬間に、判定に使うもの
#[derive(Debug, Clone, PartialEq)]
pub struct BackchannelInput<'a> {
    pub now: f64,
    pub turn_id: u64,
    /// TurnState::Holding
    pub holding: bool,
    pub silence: f64,
    /// この間の確定のしきい値
    pub threshold: Option<f64>,
    /// 最後の声の時刻（間を見分ける）
    pub pause_started: f64,
    /// 相手の区間がまだ閉じていない
    pub segment_open: bool,
    /// 最後の声までの文字起こしがある
    pub transcript_fresh: bool,
    pub text: &'a str,
    pub completeness: Completeness,
    pub voiced_sec: f64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct BackchannelDecision {
    pub kind: BackchannelKind,
    /// 理由（koewa-suite と同じ文言。一致の確認に使う）
    pub reason: String,
    pub turn_id: u64,
    pub at: f64,
}

impl BackchannelDecision {
    pub fn reacts(&self) -> bool {
        self.kind != BackchannelKind::None
    }
}

// ── 語（settings/ja_speech_lexicon.yaml の backchannel。方言は kansai を足す） ──

/// 末尾が問いかけ（伸ばし棒が付いてもよい）
/// 「の」は含めない（「〜その、相手の」を問いと見ると相づちが出なくなる。問いは「？」か上の語で決める）
const QUESTION_ENDINGS: &[&str] = &["か", "かな", "かね", "ですか", "ますか", "でしょうか", "っけ"];
/// 「とか」は並べているだけで問いではない
const QUESTION_NOT_ENDINGS: &[&str] = &["とか"];
/// 末尾が考え中
const THINKING_ENDINGS: &[&str] = &["うーん", "んー", "えっと", "えーっと", "えーと", "ええと", "あのー", "そのー", "なんていうか", "なんというか"];
/// 末尾が同意を誘う（伸ばし棒が付いてもよい）
const AGREE_ENDINGS: &[&str] = &["よね", "よな", "じゃん", "でしょ", "だろ", "と思う", "と思うんだけど", "と思って", "気がする", "って感じ", "んだよね"];
/// 新しく言った部分のどこかにあれば
const INTEREST_WORDS: &[&str] = &["実は", "すごい", "すげー", "びっくり", "驚い", "初めて", "はじめて", "なんと", "まさか", "ついに", "やっと", "意外"];
/// ターンの中の言い直し（「AじゃなくてB」）。これだけが「あ、そっちか」を選ぶ
const REPAIR_WORDS: &[&str] = &["じゃなく", "ではなく", "間違えた", "まちがえた", "訂正", "言い直す", "違う違う", "ちゃうちゃう"];

/// 末尾から削る文字（koewa-suite の _TRAILING_RE。空白も）
const TRAILING: &str = "、。,.!！〜~…‥";
/// 話した文字に数えない文字（koewa-suite の turn_features.py の _NON_SPEECH_RE。空白も）
const NON_SPEECH: &str = "、。，．,.!！?？…‥・~〜ー－-「」『』()（）";
/// 言いよどみの印（その後ろに読点・句点・空白が続いてもよい）
const ELLIPSES: &[&str] = &["…", "‥", "・・", ".."];

/// 話した文字の数（記号・空白・伸ばし棒を除く）
pub fn speech_chars(text: &str) -> usize {
    text.chars().filter(|c| !c.is_whitespace() && !NON_SPEECH.contains(*c)).count()
}

/// 末尾の記号を削った文
fn tail(text: &str) -> &str {
    text.trim().trim_end_matches(|c: char| c.is_whitespace() || TRAILING.contains(c))
}

/// text が words のどれかで終わるか（koewa-suite の at_end / at_end_except）。
/// long_vowel なら後ろに「ー」が 1 つ付いてもよい。except の語の末尾になっているもの（「とか」の「か」）は数えない
fn ends_with_word(text: &str, words: &[&str], long_vowel: bool, except: &[&str]) -> bool {
    let bodies = [Some(text), text.strip_suffix('ー').filter(|_| long_vowel)];
    bodies.into_iter().flatten().any(|t| {
        words.iter().any(|w| {
            let Some(before) = t.strip_suffix(w) else { return false };
            !except.iter().any(|nw| nw.len() > w.len() && nw.strip_suffix(w).is_some_and(|guard| before.ends_with(guard)))
        })
    })
}

/// 問いかけで終わる（「とか」は除く）
fn asks(tail: &str) -> bool {
    tail.ends_with(['？', '?']) || ends_with_word(tail, QUESTION_ENDINGS, true, QUESTION_NOT_ENDINGS)
}

fn thinking_end(tail: &str) -> bool {
    ends_with_word(tail, THINKING_ENDINGS, false, &[])
}

/// 言いよどみの「…」で終わる
fn ellipsis_end(text: &str) -> bool {
    let t = text.trim().trim_end_matches(|c: char| c.is_whitespace() || c == '、' || c == '。');
    ELLIPSES.iter().any(|e| t.ends_with(e))
}

/// 読点・空白に挟まれた「いや」（「火曜、いや水曜」）。文頭の「いや、」（言い返し）・「いやー」（つなぎ）・「いやだ」は言い直しではない
fn mid_iya(text: &str) -> bool {
    let sep = |c: char| c == '、' || c == ',' || c.is_whitespace();
    let follows = |c: char| sep(c) || !(('\u{3040}'..='\u{309F}').contains(&c) || c == 'ー' || c == '〜' || c == '~');
    text.match_indices("いや").any(|(i, m)| {
        let before = text[..i].chars().next_back();
        let after = text[i + m.len()..].chars().next();
        before.is_some_and(sep) && after.is_some_and(follows)
    })
}

/// ターンの中で言い直した（「AじゃなくてB」「火曜、いや水曜」）
pub fn is_self_repair(text: &str) -> bool {
    let t = text.trim();
    REPAIR_WORDS.iter().any(|w| t.contains(w)) || mid_iya(t)
}

/// 鳴らしてよいと決まったあとで、何を言うか（koewa-suite の choose_kind の、推定器・声の高さ・音・意味を使わない部分）
fn choose_kind(text: &str, new_text: &str) -> (BackchannelKind, &'static str) {
    let t = tail(text);
    if is_self_repair(if new_text.is_empty() { text } else { new_text }) {
        return (BackchannelKind::AckRepair, "correction");
    }
    if thinking_end(t) || ellipsis_end(text) {
        return (BackchannelKind::AckHesitate, "thinking");
    }
    if ends_with_word(t, AGREE_ENDINGS, true, &[]) {
        return (BackchannelKind::AckAgree, "opinion");
    }
    if INTEREST_WORDS.iter().any(|w| new_text.contains(w)) {
        return (BackchannelKind::AckInterest, "news");
    }
    (BackchannelKind::AckShort, "explaining")
}

/// このターンで鳴らしたこと
#[derive(Debug, Clone)]
struct Memory {
    turn_id: u64,
    /// このターンの相づちの数
    count: usize,
    /// 最後の相づちのときの話した文字の数
    chars: usize,
    text: String,
    last_at: f64,
    /// 判定した間（ターン, 最後の声の時刻）
    decided_pause: Option<(u64, f64)>,
}

impl Memory {
    fn new(turn_id: u64, last_at: f64) -> Self {
        Self { turn_id, count: 0, chars: 0, text: String::new(), last_at, decided_pause: None }
    }
}

pub struct BackchannelPolicy {
    pub cfg: BackchannelConfig,
    m: Memory,
}

impl BackchannelPolicy {
    pub fn new(cfg: BackchannelConfig) -> Self {
        Self { cfg, m: Memory::new(0, f64::NEG_INFINITY) }
    }

    /// 間ごとに 1 回の判定。まだこの間を判定するには早ければ None
    pub fn decide(&mut self, inp: &BackchannelInput) -> Option<BackchannelDecision> {
        if !inp.holding {
            return None;
        }
        if inp.turn_id != self.m.turn_id {
            self.m = Memory::new(inp.turn_id, self.m.last_at);
        }
        let key = (inp.turn_id, inp.pause_started);
        if self.m.decided_pause == Some(key) {
            return None;
        }
        if inp.silence < self.cfg.min_pause_sec || inp.segment_open || !inp.transcript_fresh {
            return None;
        }
        self.m.decided_pause = Some(key);
        let (kind, reason) = self.judge(inp);
        if kind != BackchannelKind::None {
            self.m.count += 1;
            self.m.last_at = inp.now;
            self.m.chars = speech_chars(inp.text);
            self.m.text = inp.text.to_string();
        }
        Some(BackchannelDecision { kind, reason, turn_id: inp.turn_id, at: inp.now })
    }

    fn judge(&self, inp: &BackchannelInput) -> (BackchannelKind, String) {
        let (cfg, m) = (&self.cfg, &self.m);
        let none = |r: String| (BackchannelKind::None, r);
        if inp.completeness != Completeness::Incomplete {
            return none(format!("rule {}", inp.completeness.as_str()));
        }
        if let Some(th) = inp.threshold
            && th - inp.silence < cfg.min_headroom_sec
        {
            return none(format!("commit in {:.2}s", th - inp.silence));
        }
        if m.count >= cfg.max_per_turn {
            return none(format!("{} already this turn", m.count));
        }
        if inp.now - m.last_at < cfg.min_interval_sec {
            return none(format!("{:.1}s since last", inp.now - m.last_at));
        }
        if inp.voiced_sec < cfg.min_voiced_sec {
            return none(format!("short turn {:.1}s", inp.voiced_sec));
        }
        let t = tail(inp.text);
        // 「なんていうか」は問いではなく考え中
        if (asks(t) && !thinking_end(t)) || inp.text.trim().ends_with(['?', '？']) {
            return none("question: answer it instead".into());
        }
        let chars = speech_chars(inp.text);
        if chars < m.chars + cfg.min_new_chars || inp.text == m.text {
            return none(format!("+{} chars since last", chars as i64 - m.chars as i64));
        }
        let new_text = inp.text.strip_prefix(m.text.as_str()).unwrap_or(inp.text);
        let (kind, reason) = choose_kind(inp.text, new_text);
        (kind, reason.into())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn input(now: f64, turn: u64, text: &str) -> BackchannelInput<'_> {
        BackchannelInput {
            now,
            turn_id: turn,
            holding: true,
            silence: 0.7,
            threshold: Some(1.4),
            pause_started: now - 0.7,
            segment_open: false,
            transcript_fresh: true,
            text,
            completeness: Completeness::Incomplete,
            voiced_sec: 3.0,
        }
    }

    fn kind(p: &mut BackchannelPolicy, inp: &BackchannelInput) -> BackchannelKind {
        p.decide(inp).map_or(BackchannelKind::None, |d| d.kind)
    }

    #[test]
    fn word_rules() {
        assert!(asks("これ何か") && asks("いいの？"));
        assert!(!asks("その、相手の") && !asks("そうなのー"), "「の」で終わるだけでは問いではない");
        assert!(!asks("お菓子とか"), "「とか」は問いではない");
        assert!(thinking_end("それは、なんていうか") && !thinking_end("考える"));
        assert!(ellipsis_end("それで…、") && ellipsis_end("えっと.. ") && !ellipsis_end("それで"));
        assert!(is_self_repair("火曜、いや水曜") && is_self_repair("赤じゃなくて青"));
        assert!(!is_self_repair("いや、それは違う") && !is_self_repair("それは、いやだ") && !is_self_repair("ほんま、いやー"));
        assert_eq!(speech_chars("えっと、 それはー？"), 6);
        assert_eq!(tail("そうだよね〜。 "), "そうだよね");
    }

    #[test]
    fn reacts_once_per_pause_and_keeps_its_distance() {
        let mut p = BackchannelPolicy::new(BackchannelConfig::default());
        let a = input(10.0, 1, "今日は駅前のパン屋に行って");
        assert_eq!(kind(&mut p, &a), BackchannelKind::AckShort);
        assert!(p.decide(&a).is_none(), "同じ間は 1 回だけ");
        // 4 秒たたないうちは鳴らさない
        let b = input(12.0, 1, "今日は駅前のパン屋に行って、そしたら閉まってて");
        assert_eq!(p.decide(&b).map(|d| d.reason), Some("2.0s since last".into()));
        // 4 秒たって、新しく言った所に「実は」
        let c = input(15.0, 1, "今日は駅前のパン屋に行って、そしたら閉まってて、実は昨日もで");
        assert_eq!(kind(&mut p, &c), BackchannelKind::AckInterest);
    }

    #[test]
    fn stays_quiet_when_it_should() {
        let mut p = BackchannelPolicy::new(BackchannelConfig::default());
        let mut a = input(10.0, 1, "明日の天気はどうなのか");
        assert_eq!(p.decide(&a).map(|d| d.reason), Some("question: answer it instead".into()));
        a = BackchannelInput { completeness: Completeness::Neutral, ..input(20.0, 1, "それでいいと思います") };
        assert_eq!(p.decide(&a).map(|d| d.reason), Some("rule neutral".into()));
        a = BackchannelInput { silence: 1.0, ..input(30.0, 1, "今日は駅前のパン屋に行って") };
        assert_eq!(p.decide(&a).map(|d| d.reason), Some("commit in 0.40s".into()));
        a = BackchannelInput { voiced_sec: 0.8, ..input(40.0, 1, "あのさ、今日って") };
        assert_eq!(p.decide(&a).map(|d| d.reason), Some("short turn 0.8s".into()));
        // まだ早い（区間が開いている・間が短い）ときは判定しない
        a = BackchannelInput { segment_open: true, ..input(50.0, 1, "今日は駅前のパン屋に行って") };
        assert!(p.decide(&a).is_none());
        a = BackchannelInput { silence: 0.5, ..input(60.0, 1, "今日は駅前のパン屋に行って") };
        assert!(p.decide(&a).is_none());
    }

    #[test]
    fn three_per_turn_and_a_new_turn_starts_over() {
        let mut p = BackchannelPolicy::new(BackchannelConfig::default());
        let texts = ["一つ目の話をしていて", "一つ目の話をしていて、二つ目の話もしていて", "一つ目の話をしていて、二つ目の話もしていて、三つ目もあって"];
        for (i, t) in texts.iter().enumerate() {
            assert_eq!(kind(&mut p, &input(10.0 + 5.0 * i as f64, 1, t)), BackchannelKind::AckShort);
        }
        let more = "一つ目の話をしていて、二つ目の話もしていて、三つ目もあって、四つ目もあって";
        assert_eq!(p.decide(&input(30.0, 1, more)).map(|d| d.reason), Some("3 already this turn".into()));
        assert_eq!(kind(&mut p, &input(40.0, 2, "次のターンの話をしていて")), BackchannelKind::AckShort);
    }

    #[test]
    fn picks_the_kind_from_the_words() {
        assert_eq!(choose_kind("赤じゃなくて青のほうで", "赤じゃなくて青のほうで").0, BackchannelKind::AckRepair);
        assert_eq!(choose_kind("それはえーっと", "それはえーっと").0, BackchannelKind::AckHesitate);
        assert_eq!(choose_kind("あれってすごいよねー", "あれってすごいよねー").0, BackchannelKind::AckAgree);
        assert_eq!(choose_kind("昨日まさかの雨で", "まさかの雨で").0, BackchannelKind::AckInterest);
        assert_eq!(choose_kind("昨日まさかの雨で", "で").0, BackchannelKind::AckShort, "見るのは新しく言った所だけ");
    }
}
