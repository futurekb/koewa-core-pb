//! 概念と関係の取り出し（#105 Stage 2）。会話から人・ペット・場所・もの・話題・出来事・気持ちと、そのあいだの関係を LLM に JSON で書かせる。
//!
//! - 走らせるのは記憶の整理（memory）と同じ「相手も AI も黙っている間」。止めたら初めから頼み直す（短いので足りる）。
//! - LLM の答えはそのまま信じない。
//!   - 相手の発言に一度も出てこない概念は入れない（AI の作り話や推測で概念が増えないように）。別名も、会話に出てきたものか、知っている概念の別名だけ。
//!   - 秘密らしいもの（looks_secret）は概念にも別名にも関係にも入れない。秘密らしい往復は LLM に見せもしない。
//!   - ユーザー本人・AI 自身・代名詞は概念にしない（何にでもつながる中心になり、連想の役に立たない）。
//! - 関係は一度で確定しない。保存のとき、一緒に出るたびに強める（storage::concepts）。同じ往復に出た概念どうしには「一緒に出た（co）」の弱い関係も付ける。
//! - 同じものの言い方の違い（「母」「お母さん」）は、LLM が出す別名と、表記の正規化（normalize）でまとめる。
//!   ベクトルの近さではまとめない: ruri-v3-30m では「母–父」0.917 が「母–おふくろ」0.863 より近く、「猫–犬」0.943 も「猫–にゃんこ」0.898 より近い（2026-12-05 計測）。

use super::chat::{Message, Role};
use super::memory::{Turn, looks_secret};
use super::prompt::is_stage_mark;
use serde_json::{Map, Value};
use std::collections::{BTreeSet, HashMap};

/// 1 回に読ませる往復の数
pub const CONCEPT_BATCH_TURNS: usize = 8;
/// 答えのトークンの上限
pub const CONCEPTS_MAX_TOKENS: u32 = 600;
/// 1 回で受け取る概念・関係の上限（それより後ろは捨てる）
const CONCEPTS_MAX: usize = 16;
const RELATIONS_MAX: usize = 16;
/// 1 つの概念の別名の上限
const ALIASES_MAX: usize = 4;
/// 概念の名前の長さの上限（文字）。長いものは文で、概念ではない
const NAME_MAX: usize = 16;
/// 1 回で受け取る口癖の上限と、口癖の長さ（文字）
const PHRASES_MAX: usize = 4;
const PHRASE_MIN_CHARS: usize = 2;
const PHRASE_MAX_CHARS: usize = 8;
/// 口癖にしない、誰でも言うつなぎの言葉（寄せても話し方は変わらず、注が増えるだけ。2026-12-05 実データで「かな」「んー」が上がった）
pub const COMMON_PHRASES: [&str; 21] =
    ["かな", "んー", "うーん", "えー", "えっと", "えーと", "えーっと", "あのー", "あー", "あの", "まあ", "うん", "そう", "そうそう", "違う", "違う違う", "いやー", "なんか", "ちょっと", "です", "ます"];
/// LLM に見せる知っている概念の上限
pub const KNOWN_SHOWN_MAX: usize = 40;
/// 「一緒に出た」関係を付ける、1 つの往復の概念の数の上限（多すぎる往復は組が増えすぎる）
const CO_CONCEPTS_MAX: usize = 6;

/// 概念の種類
pub const CONCEPT_KINDS: [&str; 7] = ["person", "pet", "place", "thing", "topic", "event", "feeling"];
/// 関係の種類（LLM が出すもの）
pub const RELATION_KINDS: [&str; 9] = ["family", "friend", "owns", "lives_in", "went_to", "likes", "dislikes", "part_of", "related"];
/// 同じ往復に出た（プログラムが付ける）
pub const CO_KIND: &str = "co";
/// 種類が分からないときの関係
const FALLBACK_RELATION: &str = "related";
/// 概念にしない言葉（誰の話かを言う言葉・代名詞）
const NOT_CONCEPTS: [&str; 14] = ["ユーザー", "話し相手", "あなた", "わたし", "私", "僕", "ぼく", "俺", "おれ", "自分", "君", "きみ", "相手", "AI"];

pub const CONCEPTS_INSTRUCTIONS: &str = r#"あなたは会話の索引係です。「新しい会話」を読み、話に出てきた具体的なもの（概念）と、そのあいだの関係を、次の形の JSON だけで出力してください。

{"concepts": [{"name": 名前, "kind": 種類, "proper": 固有名詞か, "aliases": [同じものの別の言い方]}],
 "relations": [{"from": 概念の名前, "to": 概念の名前, "kind": 関係の種類}],
 "phrases": [ユーザーの口癖・言い回し]}

- concepts: 会話に出てきた人・ペット・場所・もの・話題・出来事・気持ち。name は会話に出てきた言い方のまま短く（10 文字まで）。
  ユーザー本人と話し相手（AI）は入れない。「今日」「最近」のような時の言葉や、「話」「こと」のような言葉も入れない。
- kind: person（人）・pet（ペット）・place（場所）・thing（もの・作品・食べ物）・topic（話題・趣味・仕事）・event（出来事・予定）・feeling（気持ち・体調）のどれか。
- proper: 人の名前・ペットの名前・地名・店や会社の名前・作品名などの固有名詞なら true。「母」「猫」「ラーメン」のような普通の言葉なら false。
- aliases: 同じものの別の言い方のうち、会話に出てきたもの（「母」と「お母さん」など）。なければ []。
  「知っている概念」と同じものなら、name をそちらの名前に合わせる。
- relations: 会話からはっきり分かる関係だけ。from と to は concepts の name。
  kind は family（家族）・friend（友人・知り合い）・owns（飼っている・持っている）・lives_in（住んでいる・そこにある）・went_to（行った・行く）・likes（好き）・dislikes（苦手）・part_of（一部・属している）・related（その他のつながり）のどれか。
- phrases: ユーザーの発言に出てきた、その人らしい口癖・言い回し・方言（「めっちゃ」「〜やん」など）。発言にそのままの形で、8 文字まで。なければ []。
- パスワード・暗証番号・電話番号・番地・口座番号などの秘密は入れない。
- 会話に出てこなかったことは推測で書かない。何も無ければ空の配列。"#;

pub const CONCEPTS_EXAMPLE_INPUT: &str = "# 知っている概念
お母さん（母）、ポチ

# 新しい会話
ユーザー: 去年の春、母と静岡で花見したんだよね。桜がめっちゃすごかった
話し相手: いいなあ。静岡の桜、きれいそう！
ユーザー: 母は一人で静岡に住んでるから、ポチも連れて行ったよ";

pub const CONCEPTS_EXAMPLE_OUTPUT: &str = r#"{"concepts": [{"name": "お母さん", "kind": "person", "proper": false, "aliases": ["母"]}, {"name": "静岡", "kind": "place", "proper": true, "aliases": []}, {"name": "花見", "kind": "event", "proper": false, "aliases": []}, {"name": "桜", "kind": "thing", "proper": false, "aliases": []}, {"name": "ポチ", "kind": "pet", "proper": true, "aliases": []}], "relations": [{"from": "お母さん", "to": "静岡", "kind": "lives_in"}, {"from": "花見", "to": "静岡", "kind": "part_of"}, {"from": "花見", "to": "お母さん", "kind": "related"}, {"from": "花見", "to": "桜", "kind": "related"}, {"from": "ポチ", "to": "静岡", "kind": "went_to"}], "phrases": ["めっちゃ"]}"#;

/// 知っている概念（LLM に見せて、名前をそろえさせる）
#[derive(Debug, Clone, PartialEq)]
pub struct KnownConcept {
    pub name: String,
    /// 名前以外の言い方
    pub aliases: Vec<String>,
}

/// 取り出した概念（相手の発言に出てきたもの）
#[derive(Debug, Clone, PartialEq)]
pub struct NewConcept {
    pub name: String,
    pub kind: String,
    /// 言い方（名前を含む。表記をそろえて重ならないもの）
    pub forms: Vec<String>,
    /// 出てきた往復の id
    pub mentions: Vec<i64>,
    /// 固有名詞か（LLM の見立て。答えに無ければ None。保存のときに票として数える）
    pub proper: Option<bool>,
}

/// 取り出した関係（from・to は NewConcept の name）
#[derive(Debug, Clone, PartialEq)]
pub struct NewRelation {
    pub from: String,
    pub to: String,
    pub kind: String,
}

#[derive(Debug, Clone, Default, PartialEq)]
pub struct Extraction {
    pub concepts: Vec<NewConcept>,
    pub relations: Vec<NewRelation>,
    /// 相手の口癖・言い回し（はっきり聞こえた相手の発言に、そのままの形で出てきたもの。#105 Stage 4）
    pub phrases: Vec<String>,
}

/// 表記をそろえる（照合用）: 空白と中黒を落とし、全角の英数字を半角の小文字に、カタカナをひらがなにする
pub fn normalize(text: &str) -> String {
    text.chars()
        .filter(|c| !c.is_whitespace() && !matches!(c, '・' | '･'))
        .map(|c| {
            let c = match c {
                '\u{FF01}'..='\u{FF5E}' => char::from_u32(c as u32 - 0xFEE0).unwrap_or(c),
                'ァ'..='ヶ' => char::from_u32(c as u32 - 0x60).unwrap_or(c),
                _ => c,
            };
            c.to_ascii_lowercase()
        })
        .collect()
}

/// LLM に見せてよい往復か（秘密らしいもの・舞台の印は見せない）
pub fn turn_is_readable(t: &Turn) -> bool {
    !is_stage_mark(&t.user) && !looks_secret(&t.user) && !looks_secret(&t.reply)
}

/// 索引係への依頼。turns は見せてよい往復だけ（turn_is_readable）
pub fn concepts_messages(known: &[KnownConcept], turns: &[Turn], ai_name: &str) -> Vec<Message> {
    let known_line = if known.is_empty() {
        "（まだない）".to_string()
    } else {
        known
            .iter()
            .take(KNOWN_SHOWN_MAX)
            .map(|k| if k.aliases.is_empty() { k.name.clone() } else { format!("{}（{}）", k.name, k.aliases.join("・")) })
            .collect::<Vec<_>>()
            .join("、")
    };
    let ai = if ai_name.is_empty() { "話し相手" } else { ai_name };
    let conversation: Vec<String> = turns.iter().flat_map(|t| [format!("ユーザー: {}", t.user), format!("{ai}: {}", t.reply)]).collect();
    vec![
        Message::new(Role::System, CONCEPTS_INSTRUCTIONS),
        Message::new(Role::User, CONCEPTS_EXAMPLE_INPUT),
        Message::new(Role::Assistant, CONCEPTS_EXAMPLE_OUTPUT),
        Message::new(Role::User, format!("# 知っている概念\n{known_line}\n\n# 新しい会話\n{}", conversation.join("\n"))),
    ]
}

/// 概念にしてよい言い方か
fn usable_form(form: &str, not_concepts: &[String]) -> bool {
    let norm: Vec<char> = normalize(form).chars().collect();
    // 照合は表記をそろえた形でする。空になるもの（「・」）は何にでも一致し、かなの 1 文字は助詞と重なる。漢字の 1 文字（「母」「猫」）はよい
    let long_enough = norm.len() >= 2 || norm.first().is_some_and(|&c| ('\u{4E00}'..='\u{9FFF}').contains(&c));
    form.chars().count() <= NAME_MAX && long_enough && !looks_secret(form) && !not_concepts.contains(&norm.iter().collect::<String>())
}

/// 答えを確かめて受け取る。
/// turns: 読ませた往復（id 付き）。known: 知っている概念（別名を会話の外から受け取ってよいもの）。
/// exclude: 概念にしない名前（AI の名前・相手の名前と呼び方）
pub fn parse_concepts(result: &Map<String, Value>, turns: &[(i64, Turn)], known: &[KnownConcept], exclude: &[&str], unsure: &HashMap<i64, Vec<String>>) -> Extraction {
    let not_concepts: Vec<String> = NOT_CONCEPTS.iter().copied().chain(exclude.iter().copied()).filter(|s| !s.is_empty()).map(normalize).collect();
    let user_texts: Vec<(i64, String)> = turns.iter().map(|(id, t)| (*id, normalize(&t.user))).collect();
    let unsure: HashMap<i64, Vec<String>> = unsure.iter().map(|(id, ws)| (*id, ws.iter().map(|w| normalize(w)).collect())).collect();
    // 文字起こしがあいまいだった語に重なる言い方は、その往復では出てきたと数えない（聞き違いを概念にしない・強めない）
    let heard = |id: i64, form: &str| !unsure.get(&id).is_some_and(|ws| ws.iter().any(|w| crate::storage::hearing::overlaps(form, w)));
    let all_texts: Vec<(i64, String)> = turns.iter().map(|(id, t)| (*id, normalize(&format!("{}\n{}", t.user, t.reply)))).collect();
    let known_forms: BTreeSet<String> = known.iter().flat_map(|k| std::iter::once(&k.name).chain(&k.aliases)).map(|f| normalize(f)).collect();
    let mut concepts: Vec<NewConcept> = Vec::new();
    // 表記をそろえた言い方 → concepts の位置（同じ答えの中の重なりをまとめる）
    let mut by_form: HashMap<String, usize> = HashMap::new();
    let items = result.get("concepts").and_then(Value::as_array).map(Vec::as_slice).unwrap_or_default();
    for item in items.iter().take(CONCEPTS_MAX) {
        let Some(obj) = item.as_object() else { continue };
        let Some(name) = obj.get("name").and_then(Value::as_str).map(str::trim).filter(|n| usable_form(n, &not_concepts)) else { continue };
        let kind = obj.get("kind").and_then(Value::as_str).filter(|k| CONCEPT_KINDS.contains(k)).unwrap_or("thing");
        let proper = obj.get("proper").and_then(Value::as_bool);
        let aliases = obj.get("aliases").and_then(Value::as_array).map(Vec::as_slice).unwrap_or_default();
        // 別名に本人・AI の名前があれば、概念ごと入れない（「ヒヨリ」の別名に「ひより」など）
        if aliases.iter().filter_map(Value::as_str).any(|a| not_concepts.contains(&normalize(a.trim()))) {
            continue;
        }
        let mut forms: Vec<String> = vec![name.to_string()];
        for a in aliases.iter().filter_map(Value::as_str).map(str::trim).take(ALIASES_MAX) {
            let n = normalize(a);
            // 別名は、会話に出てきたものか、知っている概念の言い方だけ（LLM の連想で別のものをまとめないように）
            let grounded = all_texts.iter().any(|(_, t)| t.contains(&n)) || known_forms.contains(&n);
            if usable_form(a, &not_concepts) && grounded && !forms.iter().any(|f| normalize(f) == n) {
                forms.push(a.to_string());
            }
        }
        let normalized: Vec<String> = forms.iter().map(|f| normalize(f)).collect();
        // 相手の発言に一度も出てこないものは入れない（知っている概念でも、この会話で相手が話していなければ足さない）
        if !user_texts.iter().any(|(id, t)| normalized.iter().any(|f| t.contains(f.as_str()) && heard(*id, f))) {
            continue;
        }
        let mentions: Vec<i64> =
            all_texts.iter().filter(|(id, t)| normalized.iter().any(|f| t.contains(f.as_str()) && heard(*id, f))).map(|(id, _)| *id).collect();
        match normalized.iter().find_map(|f| by_form.get(f).copied()) {
            Some(i) => {
                let c = &mut concepts[i];
                for f in forms {
                    if !c.forms.iter().any(|x| normalize(x) == normalize(&f)) {
                        c.forms.push(f);
                    }
                }
                for m in mentions {
                    if !c.mentions.contains(&m) {
                        c.mentions.push(m);
                    }
                }
                c.proper = c.proper.or(proper);
                for f in &normalized {
                    by_form.insert(f.clone(), i);
                }
            }
            None => {
                for f in &normalized {
                    by_form.insert(f.clone(), concepts.len());
                }
                concepts.push(NewConcept { name: name.to_string(), kind: kind.to_string(), forms, mentions, proper });
            }
        }
    }
    let name_of = |s: &str| by_form.get(&normalize(s.trim())).map(|&i| concepts[i].name.clone());
    let mut relations: Vec<NewRelation> = Vec::new();
    let rels = result.get("relations").and_then(Value::as_array).map(Vec::as_slice).unwrap_or_default();
    for item in rels.iter().take(RELATIONS_MAX) {
        let Some(obj) = item.as_object() else { continue };
        let (Some(from), Some(to)) = (obj.get("from").and_then(Value::as_str).and_then(name_of), obj.get("to").and_then(Value::as_str).and_then(name_of)) else {
            continue;
        };
        if from == to {
            continue;
        }
        let kind = obj.get("kind").and_then(Value::as_str).filter(|k| RELATION_KINDS.contains(k)).unwrap_or(FALLBACK_RELATION).to_string();
        let r = NewRelation { from, to, kind };
        if !relations.contains(&r) {
            relations.push(r);
        }
    }
    // 同じ往復に出た概念どうし（名前の順にそろえて、向きは持たない）
    for (id, _) in &all_texts {
        let mut here: Vec<&str> = concepts.iter().filter(|c| c.mentions.contains(id)).map(|c| c.name.as_str()).collect();
        if here.len() > CO_CONCEPTS_MAX {
            continue;
        }
        here.sort_unstable();
        for (i, a) in here.iter().enumerate() {
            for b in &here[i + 1..] {
                let r = NewRelation { from: a.to_string(), to: b.to_string(), kind: CO_KIND.into() };
                if !relations.contains(&r) {
                    relations.push(r);
                }
            }
        }
    }
    let phrases = parse_phrases(result, turns, &not_concepts, &unsure, &concepts);
    Extraction { concepts, relations, phrases }
}

/// 口癖として受け取る形: 頭の「〜」を落とし、はっきり聞こえた相手の発言にそのままの形で出てきたものだけ
/// （AI の言葉・推測・聞き違いを口癖にしない）。概念の名前・本人や AI の名前・秘密らしいものは除く
fn parse_phrases(result: &Map<String, Value>, turns: &[(i64, Turn)], not_concepts: &[String], unsure: &HashMap<i64, Vec<String>>, concepts: &[NewConcept]) -> Vec<String> {
    let items = result.get("phrases").and_then(Value::as_array).map(Vec::as_slice).unwrap_or_default();
    let mut out: Vec<String> = Vec::new();
    for p in items.iter().filter_map(Value::as_str).take(PHRASES_MAX) {
        let p = p.trim().trim_start_matches(['〜', '～', '~', '…']).trim();
        let n = normalize(p);
        let len = p.chars().count();
        if !(PHRASE_MIN_CHARS..=PHRASE_MAX_CHARS).contains(&len) || looks_secret(p) || not_concepts.contains(&n) || out.iter().any(|o| normalize(o) == n) {
            continue;
        }
        if COMMON_PHRASES.contains(&p) || concepts.iter().any(|c| c.forms.iter().any(|f| normalize(f) == n)) {
            continue;
        }
        let heard = turns.iter().any(|(id, t)| t.user.contains(p) && !unsure.get(id).is_some_and(|ws| ws.iter().any(|w| crate::storage::hearing::overlaps(&n, w))));
        if heard {
            out.push(p.to_string());
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn turn(user: &str, reply: &str) -> Turn {
        Turn { user: user.into(), reply: reply.into(), at: 0.0 }
    }

    fn obj(v: Value) -> Map<String, Value> {
        v.as_object().cloned().unwrap_or_default()
    }

    #[test]
    fn normalize_unifies_kana_width_and_case() {
        assert_eq!(normalize("ラーメン"), normalize("らーめん"));
        assert_eq!(normalize("ＡＢＣ　ｄ"), "abcd");
        assert_eq!(normalize("ポチ・タマ"), "ぽちたま");
    }

    #[test]
    fn keeps_concepts_the_user_said_and_drops_the_rest() {
        let turns = vec![(1, turn("母と静岡で花見した", "いいね！京都もきれいだよ")), (2, turn("ポチも一緒", "かわいい"))];
        let r = obj(json!({
            "concepts": [
                {"name": "お母さん", "kind": "person", "aliases": ["母", "ママ"]},
                {"name": "静岡", "kind": "place", "aliases": []},
                {"name": "京都", "kind": "place", "aliases": []},
                {"name": "ユーザー", "kind": "person", "aliases": []},
                {"name": "ひより", "kind": "person", "aliases": []},
                {"name": "日和", "kind": "person", "aliases": ["ヒヨリ"]},
                {"name": "・", "kind": "thing", "aliases": []},
                {"name": "と", "kind": "thing", "aliases": []},
                {"name": "ポチ", "kind": "dog", "aliases": []},
                {"name": "パスワード1234", "kind": "thing", "aliases": []}
            ],
            "relations": [
                {"from": "母", "to": "静岡", "kind": "lives_in"},
                {"from": "ポチ", "to": "京都", "kind": "went_to"},
                {"from": "静岡", "to": "静岡", "kind": "related"},
                {"from": "ポチ", "to": "お母さん", "kind": "best_friend"}
            ]
        }));
        let x = parse_concepts(&r, &turns, &[], &["ひより"], &HashMap::new());
        let names: Vec<&str> = x.concepts.iter().map(|c| c.name.as_str()).collect();
        assert_eq!(names, vec!["お母さん", "静岡", "ポチ"], "AI だけが話した京都・本人・AI・秘密は入れない");
        assert_eq!(x.concepts[0].forms, vec!["お母さん", "母"], "会話に無い別名（ママ）は入れない");
        assert_eq!(x.concepts[2].kind, "thing", "知らない種類は thing");
        assert_eq!(x.concepts[0].mentions, vec![1]);
        let typed: Vec<(&str, &str, &str)> = x.relations.iter().filter(|r| r.kind != CO_KIND).map(|r| (r.from.as_str(), r.to.as_str(), r.kind.as_str())).collect();
        assert_eq!(typed, vec![("お母さん", "静岡", "lives_in"), ("ポチ", "お母さん", "related")], "別名で書いた関係も受け取る。知らない種類は related");
        assert!(x.relations.iter().any(|r| r.kind == CO_KIND && r.from == "お母さん" && r.to == "静岡"), "同じ往復に出た");
        assert!(!x.relations.iter().any(|r| r.kind == CO_KIND && r.to == "ポチ" && r.from == "静岡"), "別の往復は一緒に出たことにしない");
    }

    #[test]
    fn aliases_of_known_concepts_are_accepted_and_duplicates_merge() {
        let turns = vec![(5, turn("おふくろが風邪ひいた", "大丈夫？"))];
        let known = vec![KnownConcept { name: "お母さん".into(), aliases: vec!["母".into()] }];
        let r = obj(json!({"concepts": [
            {"name": "おふくろ", "kind": "person", "aliases": ["お母さん"]},
            {"name": "お母さん", "kind": "person", "aliases": []},
            {"name": "風邪", "kind": "feeling"}
        ]}));
        let x = parse_concepts(&r, &turns, &known, &[], &HashMap::new());
        assert_eq!(x.concepts.len(), 2, "同じ答えの中の重なりはまとめる");
        assert_eq!(x.concepts[0].forms, vec!["おふくろ", "お母さん"], "知っている概念の言い方は会話に無くても別名にしてよい");
    }

    #[test]
    fn unclear_words_are_not_counted_as_heard() {
        let turns = vec![(1, turn("愛知を打つのが苦手で", "そうなんだ")), (2, turn("猫が膝に乗ってきた", "かわいい"))];
        let r = obj(json!({"concepts": [
            {"name": "愛知", "kind": "place", "aliases": []},
            {"name": "猫", "kind": "pet", "aliases": []}
        ], "relations": [{"from": "愛知", "to": "猫", "kind": "related"}]}));
        let unsure = HashMap::from([(1, vec!["愛知".to_string()])]);
        let x = parse_concepts(&r, &turns, &[], &[], &unsure);
        assert_eq!(x.concepts.iter().map(|c| c.name.as_str()).collect::<Vec<_>>(), ["猫"], "あいまいにしか聞こえていない語は概念にしない");
        assert!(x.relations.is_empty(), "関係も付けない");
        let x = parse_concepts(&r, &turns, &[], &["愛知"], &HashMap::new());
        assert_eq!(x.concepts.len(), 1, "訂正された聞き違いは除く語に入れる");
    }

    #[test]
    fn proper_nouns_and_phrases_are_taken_only_from_what_the_user_said() {
        let turns = vec![(1, turn("モカがめっちゃかわいいやん", "めっちゃ分かる！ほんまにね")), (2, turn("ラーメン食べた", "ええやん"))];
        let r = obj(json!({
            "concepts": [
                {"name": "モカ", "kind": "pet", "proper": true, "aliases": []},
                {"name": "ラーメン", "kind": "thing", "proper": false, "aliases": []},
                {"name": "モカ", "kind": "pet", "aliases": []}
            ],
            "phrases": ["めっちゃ", "〜やん", "ほんまに", "モカ", "x", "パスワード", 3]
        }));
        let x = parse_concepts(&r, &turns, &[], &[], &HashMap::new());
        assert_eq!(x.concepts.iter().map(|c| (c.name.as_str(), c.proper)).collect::<Vec<_>>(), [("モカ", Some(true)), ("ラーメン", Some(false))]);
        assert_eq!(x.phrases, ["めっちゃ", "やん"], "AI だけの言い方（ほんまに）・概念の名前・短すぎ・秘密は入れない。頭の「〜」は落とす");
        let unsure = HashMap::from([(1, vec!["めっちゃ".to_string()])]);
        assert_eq!(parse_concepts(&r, &turns, &[], &[], &unsure).phrases, ["やん"], "あいまいに聞こえた言い方は入れない");
    }

    #[test]
    fn unreadable_turns_are_not_shown() {
        assert!(!turn_is_readable(&turn("パスワードは hunter2 だよ", "覚えないね")));
        assert!(!turn_is_readable(&turn("（相手はしばらく黙っています）", "どうしたの？")));
        assert!(turn_is_readable(&turn("猫を飼ってる", "いいね")));
        let m = concepts_messages(&[KnownConcept { name: "お母さん".into(), aliases: vec!["母".into()] }], &[turn("a", "b")], "ひより");
        assert!(m[3].content.contains("お母さん（母）") && m[3].content.contains("ひより: b"));
    }
}
