//! 概念と関係のネットワーク（#105 Stage 2）の読み書き。表は版 5（SCHEMA_V5）。
//!
//! - concepts: 声ごとの概念。まとめたもの（「母」と「おふくろ」が同じだと分かった）は消さずに merged_into で残った方を指す。
//!   1 つの言い方が別々の概念に当たったら、1 回目は concept_merges に候補（applied = 0）として残すだけで、同じ組が 2 回目に来たらまとめる
//!   （LLM の別名の誤り 1 回で、別のものを恒久的にまとめないように）。concept_merges にまとめた記録を残す。戻すときは merged_into を NULL に戻す（関係・出てきた所は元の id のまま残っている）。
//! - concept_aliases: 表記をそろえた言い方（llm::concepts::normalize）→ 概念。名前もここに入れる。
//! - relations: 関係。一緒に出るたびに weight を 1 - (1 - weight)(1 - gain) で強め、evidence を数える（取り出しの揺れを吸収する）。
//! - concept_mentions: 概念が出てきた往復。concept_scans: 概念を取り出し終えた往復（秘密らしくて読ませなかったものも入れる）。

use super::{SHARED_VOICE, Store, now_secs};
use crate::llm::concepts::{CO_KIND, Extraction, KnownConcept, normalize};
use crate::llm::memory::Turn;
use anyhow::Result;
use rusqlite::{Connection, OptionalExtension, params};
use std::collections::{BTreeSet, HashMap};

/// 関係を 1 度見たときに強める量（LLM が書いた関係）
const TYPED_GAIN: f64 = 0.4;
/// 同じ往復に出ただけのときに強める量
const CO_GAIN: f64 = 0.15;
/// まとめた先をたどる深さの上限（輪になっていても止まる）
const ROOT_DEPTH_MAX: usize = 16;

/// 版 4 → 5
pub(super) const SCHEMA_V5: &str = "
CREATE TABLE concepts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    voice TEXT NOT NULL,
    name TEXT NOT NULL,
    kind TEXT NOT NULL,
    strength REAL NOT NULL DEFAULT 1.0,
    last_recalled_at REAL,
    created_at REAL NOT NULL,
    merged_into INTEGER
);
CREATE INDEX concepts_by_voice ON concepts (voice);
CREATE TABLE concept_aliases (
    voice TEXT NOT NULL,
    form TEXT NOT NULL,
    concept_id INTEGER NOT NULL,
    surface TEXT NOT NULL,
    PRIMARY KEY (voice, form)
);
CREATE TABLE relations (
    src INTEGER NOT NULL,
    dst INTEGER NOT NULL,
    kind TEXT NOT NULL,
    weight REAL NOT NULL,
    evidence INTEGER NOT NULL,
    last_seen_at REAL NOT NULL,
    PRIMARY KEY (src, dst, kind)
);
CREATE TABLE concept_mentions (
    concept_id INTEGER NOT NULL,
    source_kind TEXT NOT NULL,
    source_id INTEGER NOT NULL,
    PRIMARY KEY (concept_id, source_kind, source_id)
);
CREATE TABLE concept_scans (exchange_id INTEGER PRIMARY KEY, at REAL NOT NULL);
CREATE TABLE concept_merges (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    from_id INTEGER NOT NULL,
    into_id INTEGER NOT NULL,
    form TEXT NOT NULL,
    at REAL NOT NULL,
    applied INTEGER NOT NULL DEFAULT 1
);
";

/// 概念の 1 件（まとめた先は merged_into）
#[derive(Debug, Clone, PartialEq)]
pub struct ConceptRow {
    pub id: i64,
    pub name: String,
    pub kind: String,
    pub strength: f64,
    pub merged_into: Option<i64>,
}

/// 関係の 1 件
#[derive(Debug, Clone, PartialEq)]
pub struct RelationRow {
    pub src: i64,
    pub dst: i64,
    pub kind: String,
    pub weight: f64,
}

/// 思い出しのスレッドがメモリに載せるネットワーク（id はまとめる前のまま。たどるのは recall::graph）
#[derive(Debug, Clone, Default, PartialEq)]
pub struct GraphRows {
    pub concepts: Vec<ConceptRow>,
    /// (表記をそろえた言い方, 概念)
    pub aliases: Vec<(String, i64)>,
    pub relations: Vec<RelationRow>,
    /// (概念, 往復)。消えた往復は含まない
    pub mentions: Vec<(i64, i64)>,
}

impl GraphRows {
    /// words（訂正された聞き違いなど）を名前か言い方に持つ概念を外す（その概念へまとめたものも）。外した数を返す
    pub fn drop_forms(&mut self, words: &[String]) -> usize {
        let words: std::collections::HashSet<String> = words.iter().map(|w| crate::llm::concepts::normalize(w)).filter(|w| !w.is_empty()).collect();
        if words.is_empty() {
            return 0;
        }
        let mut bad: std::collections::HashSet<i64> = self.concepts.iter().filter(|c| words.contains(&crate::llm::concepts::normalize(&c.name))).map(|c| c.id).collect();
        bad.extend(self.aliases.iter().filter(|(f, _)| words.contains(f)).map(|(_, id)| *id));
        bad.extend(self.concepts.iter().filter(|c| c.merged_into.is_some_and(|m| bad.contains(&m))).map(|c| c.id).collect::<Vec<_>>());
        let before = self.concepts.len();
        self.concepts.retain(|c| !bad.contains(&c.id));
        self.aliases.retain(|(_, id)| !bad.contains(id));
        self.relations.retain(|r| !bad.contains(&r.src) && !bad.contains(&r.dst));
        self.mentions.retain(|(c, _)| !bad.contains(c));
        before - self.concepts.len()
    }

    /// 聞き違い（wrong）を、相手が言い直した語（right）の概念の別名にする（#105 Stage 4）。
    /// DB の別名には書かない（聞き違いの扱いをやめたら、次の読み直しで消える）。drop_forms のあとに呼ぶ。足した数を返す
    pub fn alias_corrections(&mut self, pairs: &[(String, String)]) -> usize {
        let mut added = 0;
        for (wrong, right) in pairs {
            let (w, r) = (crate::llm::concepts::normalize(wrong), crate::llm::concepts::normalize(right));
            if w.is_empty() || r.is_empty() || self.aliases.iter().any(|(f, _)| *f == w) {
                continue;
            }
            let target = self.aliases.iter().find(|(f, _)| *f == r).map(|(_, id)| *id);
            if let Some(id) = target {
                self.aliases.push((w, id));
                added += 1;
            }
        }
        added
    }
}

/// 保存した結果（ログ用の数）
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SavedConcepts {
    pub added: usize,
    pub merged: usize,
    pub relations: usize,
}

/// まとめた先（たどった最後）
fn root_of(conn: &Connection, id: i64) -> Result<i64> {
    let mut id = id;
    for _ in 0..ROOT_DEPTH_MAX {
        let next: Option<i64> = conn.query_row("SELECT merged_into FROM concepts WHERE id = ?1", [id], |r| r.get(0)).optional()?.flatten();
        match next {
            Some(n) if n != id => id = n,
            _ => break,
        }
    }
    Ok(id)
}

impl Store {
    /// まだ概念を取り出していない往復（新しい方から limit 件を、古い順に）
    pub fn pending_concept_turns(&self, voice: &str, limit: usize) -> Result<Vec<(i64, Turn)>> {
        let mut st = self.conn.prepare(
            "SELECT id, user_text, reply, created_at FROM exchanges x
             WHERE voice = ?1 AND NOT EXISTS (SELECT 1 FROM concept_scans s WHERE s.exchange_id = x.id)
             ORDER BY created_at DESC, id DESC LIMIT ?2",
        )?;
        let rows = st.query_map(params![voice, limit as i64], |r| Ok((r.get(0)?, Turn { user: r.get(1)?, reply: r.get(2)?, at: r.get(3)? })))?;
        let mut out: Vec<(i64, Turn)> = rows.collect::<rusqlite::Result<_>>()?;
        out.reverse();
        Ok(out)
    }

    /// まだ概念を取り出していない往復の数
    pub fn count_pending_concepts(&self, voice: &str) -> Result<usize> {
        let n: i64 = self.conn.query_row(
            "SELECT COUNT(*) FROM exchanges x WHERE voice = ?1 AND NOT EXISTS (SELECT 1 FROM concept_scans s WHERE s.exchange_id = x.id)",
            [voice],
            |r| r.get(0),
        )?;
        Ok(n as usize)
    }

    /// LLM に見せる知っている概念: hint（読ませる会話）に出てくるものを先に、残りは出てきた回数の多い順に limit 件まで
    pub fn known_concepts(&self, voice: &str, hint: &str, limit: usize) -> Result<Vec<KnownConcept>> {
        let mut st = self.conn.prepare(
            "SELECT c.id, c.name, (SELECT COUNT(*) FROM concept_mentions m WHERE m.concept_id = c.id) AS n
             FROM concepts c WHERE c.voice = ?1 AND c.merged_into IS NULL ORDER BY n DESC, c.id DESC",
        )?;
        let roots: Vec<(i64, String)> = st.query_map([voice], |r| Ok((r.get(0)?, r.get(1)?)))?.collect::<rusqlite::Result<_>>()?;
        let mut st = self.conn.prepare("SELECT form, surface, concept_id FROM concept_aliases WHERE voice = ?1")?;
        let alias_rows: Vec<(String, String, i64)> = st.query_map([voice], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)))?.collect::<rusqlite::Result<_>>()?;
        let mut surfaces: HashMap<i64, Vec<(String, String)>> = HashMap::new();
        for (form, surface, id) in alias_rows {
            surfaces.entry(root_of(&self.conn, id)?).or_default().push((form, surface));
        }
        let hint = normalize(hint);
        let known = |(id, name): &(i64, String)| {
            let forms = surfaces.get(id).cloned().unwrap_or_default();
            let aliases: Vec<String> = forms.iter().map(|(_, s)| s.clone()).filter(|s| s != name).collect();
            let in_hint = forms.iter().any(|(f, _)| hint.contains(f.as_str()));
            (in_hint, KnownConcept { name: name.clone(), aliases })
        };
        let all: Vec<(bool, KnownConcept)> = roots.iter().map(known).collect();
        Ok(all.iter().filter(|(h, _)| *h).chain(all.iter().filter(|(h, _)| !*h)).take(limit).map(|(_, k)| k.clone()).collect())
    }

    /// 取り出した概念と関係を書き、scanned を取り出し済みにする（1 つのトランザクション）
    pub fn save_concepts(&mut self, voice: &str, x: &Extraction, scanned: &[i64]) -> Result<SavedConcepts> {
        let at = now_secs();
        let tx = self.transaction()?;
        let mut saved = SavedConcepts::default();
        let mut ids: HashMap<&str, i64> = HashMap::new();
        for c in &x.concepts {
            let forms: Vec<(String, &str)> = c.forms.iter().map(|f| (normalize(f), f.as_str())).collect();
            let mut found: BTreeSet<(i64, String)> = BTreeSet::new();
            for (f, _) in &forms {
                let hit: Option<i64> = tx.query_row("SELECT concept_id FROM concept_aliases WHERE voice = ?1 AND form = ?2", params![voice, f], |r| r.get(0)).optional()?;
                if let Some(id) = hit {
                    found.insert((root_of(&tx, id)?, f.clone()));
                }
            }
            let root = match found.iter().map(|(id, _)| *id).min() {
                Some(root) => {
                    // 言い方が別々の概念に当たった: 2 回目に古い方へまとめる（1 回の取り出しの誤り（「母」の別名に「父」）でまとめないよう、
                    // 1 回目は候補として記録だけする）。まとめても消さない
                    for (other, form) in found.iter().filter(|(id, _)| *id != root) {
                        let proposed: i64 = tx.query_row(
                            "SELECT COUNT(*) FROM concept_merges WHERE from_id = ?1 AND into_id = ?2 AND applied = 0",
                            params![other, root],
                            |r| r.get(0),
                        )?;
                        let apply = proposed > 0;
                        if apply {
                            tx.execute("UPDATE concepts SET merged_into = ?1 WHERE id = ?2 AND merged_into IS NULL", params![root, other])?;
                            saved.merged += 1;
                        }
                        tx.execute(
                            "INSERT INTO concept_merges (from_id, into_id, form, at, applied) VALUES (?1, ?2, ?3, ?4, ?5)",
                            params![other, root, form, at, i64::from(apply)],
                        )?;
                    }
                    root
                }
                None => {
                    tx.execute("INSERT INTO concepts (voice, name, kind, created_at) VALUES (?1, ?2, ?3, ?4)", params![voice, c.name, c.kind, at])?;
                    saved.added += 1;
                    tx.last_insert_rowid()
                }
            };
            for (f, surface) in &forms {
                tx.execute("INSERT OR IGNORE INTO concept_aliases (voice, form, concept_id, surface) VALUES (?1, ?2, ?3, ?4)", params![voice, f, root, surface])?;
            }
            // 固有名詞かは票で数える（小さなモデルの見立ての揺れを吸収する。幅は ±PROPER_VOTES_MAX）
            if let Some(p) = c.proper {
                tx.execute(
                    "UPDATE concepts SET proper = MAX(-?2, MIN(?2, proper + ?1)) WHERE id = ?3",
                    params![if p { 1 } else { -1 }, super::vocabulary::PROPER_VOTES_MAX, root],
                )?;
            }
            for m in &c.mentions {
                tx.execute("INSERT OR IGNORE INTO concept_mentions (concept_id, source_kind, source_id) VALUES (?1, 'exchange', ?2)", params![root, m])?;
            }
            ids.insert(c.name.as_str(), root);
        }
        for r in &x.relations {
            let (Some(&a), Some(&b)) = (ids.get(r.from.as_str()), ids.get(r.to.as_str())) else { continue };
            if a == b {
                continue;
            }
            let co = r.kind == CO_KIND;
            // 一緒に出ただけの関係は向きを持たない（小さい id を src に）
            let (src, dst) = if co { (a.min(b), a.max(b)) } else { (a, b) };
            let gain = if co { CO_GAIN } else { TYPED_GAIN };
            tx.execute(
                "INSERT INTO relations (src, dst, kind, weight, evidence, last_seen_at) VALUES (?1, ?2, ?3, ?4, 1, ?5)
                 ON CONFLICT (src, dst, kind) DO UPDATE SET weight = 1 - (1 - weight) * (1 - excluded.weight), evidence = evidence + 1, last_seen_at = excluded.last_seen_at",
                params![src, dst, r.kind, gain, at],
            )?;
            saved.relations += 1;
        }
        super::vocabulary::note_phrases(&tx, voice, &x.phrases, at)?;
        for id in scanned {
            tx.execute("INSERT OR IGNORE INTO concept_scans (exchange_id, at) VALUES (?1, ?2)", params![id, at])?;
        }
        tx.commit()?;
        Ok(saved)
    }

    /// 声のネットワーク全体（思い出しのスレッドがメモリに載せる）
    pub fn concept_graph(&self, voice: &str) -> Result<GraphRows> {
        let mut st = self.conn.prepare("SELECT id, name, kind, strength, merged_into FROM concepts WHERE voice = ?1")?;
        let concepts = st
            .query_map([voice], |r| Ok(ConceptRow { id: r.get(0)?, name: r.get(1)?, kind: r.get(2)?, strength: r.get(3)?, merged_into: r.get(4)? }))?
            .collect::<rusqlite::Result<_>>()?;
        let mut st = self.conn.prepare("SELECT form, concept_id FROM concept_aliases WHERE voice = ?1")?;
        let aliases = st.query_map([voice], |r| Ok((r.get(0)?, r.get(1)?)))?.collect::<rusqlite::Result<_>>()?;
        let mut st = self.conn.prepare("SELECT r.src, r.dst, r.kind, r.weight FROM relations r JOIN concepts c ON c.id = r.src WHERE c.voice = ?1")?;
        let relations = st
            .query_map([voice], |r| Ok(RelationRow { src: r.get(0)?, dst: r.get(1)?, kind: r.get(2)?, weight: r.get(3)? }))?
            .collect::<rusqlite::Result<_>>()?;
        let mut st = self.conn.prepare(
            "SELECT m.concept_id, m.source_id FROM concept_mentions m
             JOIN concepts c ON c.id = m.concept_id JOIN exchanges x ON x.id = m.source_id
             WHERE c.voice = ?1 AND m.source_kind = 'exchange'",
        )?;
        let mentions = st.query_map([voice], |r| Ok((r.get(0)?, r.get(1)?)))?.collect::<rusqlite::Result<_>>()?;
        Ok(GraphRows { concepts, aliases, relations, mentions })
    }

    /// ネットワークか facts が変わったかを見る印（取り出し済みの往復の数と、facts の一番新しい id。整理は facts を入れ直すので id が進む）
    pub fn concept_rev(&self) -> Result<(i64, i64, i64, i64)> {
        let (a, b, c) = self.conn.query_row(
            "SELECT (SELECT COUNT(*) FROM concept_scans), (SELECT COALESCE(MAX(id), 0) FROM facts), (SELECT COALESCE(SUM(id), 0) FROM facts WHERE archived_at IS NULL)",
            [],
            |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)),
        )?;
        Ok((a, b, c, self.misheard_rev()?))
    }

    /// 声の facts（声のもの・頼まれたもの。ベクトルにするものと同じ範囲）
    pub fn voice_facts(&self, voice: &str) -> Result<Vec<(i64, String)>> {
        let mut st = self.conn.prepare("SELECT id, text FROM facts WHERE ((kind = 'fact' AND voice = ?1) OR (kind = 'explicit' AND voice IN (?1, ?2))) AND archived_at IS NULL")?;
        let rows = st.query_map(params![voice, SHARED_VOICE], |r| Ok((r.get(0)?, r.get(1)?)))?.collect::<rusqlite::Result<_>>()?;
        Ok(rows)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::llm::concepts::{NewConcept, NewRelation};

    #[test]
    fn misheard_concepts_are_dropped_from_the_graph() {
        let row = |id: i64, name: &str, merged_into: Option<i64>| ConceptRow { id, name: name.into(), kind: "thing".into(), strength: 1.0, merged_into };
        let mut g = GraphRows {
            concepts: vec![row(1, "愛知", None), row(2, "猫", None), row(3, "あいち", Some(1))],
            aliases: vec![("あいち".into(), 1), ("ねこ".into(), 2)],
            relations: vec![RelationRow { src: 1, dst: 2, kind: "co".into(), weight: 0.2 }],
            mentions: vec![(1, 10), (2, 11)],
        };
        assert_eq!(g.drop_forms(&["アイチ".into()]), 2, "言い方が一致すれば外し、まとめた先も外す");
        assert_eq!((g.concepts.len(), g.relations.len(), g.mentions.len(), g.aliases.len()), (1, 0, 1, 1));
        let pairs = vec![("ネコ科".to_string(), "猫".to_string()), ("ポチ".to_string(), "犬".to_string())];
        assert_eq!(g.alias_corrections(&pairs), 0, "言い直した語の概念が無ければ足さない");
        let pairs = vec![("寝子".to_string(), "ねこ".to_string())];
        assert_eq!(g.alias_corrections(&pairs), 1);
        assert!(g.aliases.contains(&("寝子".to_string(), 2)), "聞き違いの言い方で、言い直した語の概念に入れる");
    }

    fn store() -> Result<(tempfile::TempDir, Store)> {
        let dir = tempfile::tempdir()?;
        let s = Store::open(&dir.path().join(super::super::DB_NAME))?;
        Ok((dir, s))
    }

    fn concept(name: &str, forms: &[&str], mentions: &[i64]) -> NewConcept {
        NewConcept { name: name.into(), kind: "person".into(), forms: forms.iter().map(|f| f.to_string()).collect(), mentions: mentions.to_vec(), proper: None }
    }

    fn rel(from: &str, to: &str, kind: &str) -> NewRelation {
        NewRelation { from: from.into(), to: to.into(), kind: kind.into() }
    }

    #[test]
    fn saves_strengthens_and_merges_without_deleting() -> Result<()> {
        let (_d, mut s) = store()?;
        let x1 = s.add_exchange("v", "母と静岡で花見", "いいね", 1.0)?;
        let x2 = s.add_exchange("v", "おふくろが風邪", "大丈夫？", 2.0)?;
        let x3 = s.add_exchange("v", "お母さんは静岡に住んでる", "そうなんだ", 3.0)?;
        assert_eq!(s.pending_concept_turns("v", 2)?.iter().map(|(id, _)| *id).collect::<Vec<_>>(), vec![x2, x3], "新しい方から、古い順に");
        let first = Extraction { concepts: vec![concept("母", &["母"], &[x1]), concept("静岡", &["静岡"], &[x1])], relations: vec![rel("母", "静岡", "related")], phrases: vec![] };
        let got = s.save_concepts("v", &first, &[x1])?;
        assert_eq!(got, SavedConcepts { added: 2, merged: 0, relations: 1 });
        let second = Extraction { concepts: vec![concept("おふくろ", &["おふくろ"], &[x2])], relations: vec![], phrases: vec![] };
        s.save_concepts("v", &second, &[x2])?;
        assert_eq!(s.count_pending_concepts("v")?, 1);
        // 「お母さん」が「母」と「おふくろ」の両方の別名で来た: 1 回目は候補として記録だけ、2 回目に古い「母」へまとめる
        let third = Extraction {
            concepts: vec![concept("お母さん", &["お母さん", "母", "おふくろ"], &[x3]), concept("静岡", &["静岡"], &[x3])],
            relations: vec![rel("お母さん", "静岡", "related"), rel("静岡", "お母さん", CO_KIND)],
            phrases: vec![],
        };
        let got = s.save_concepts("v", &third, &[x3])?;
        assert_eq!((got.added, got.merged), (0, 0), "1 回ではまとめない");
        assert!(s.concept_graph("v")?.concepts.iter().all(|c| c.merged_into.is_none()));
        let again = Extraction { concepts: vec![concept("お母さん", &["お母さん", "母", "おふくろ"], &[x3])], relations: vec![], phrases: vec![] };
        let got = s.save_concepts("v", &again, &[x3])?;
        assert_eq!((got.added, got.merged), (0, 1), "2 回目にまとめる");
        let g = s.concept_graph("v")?;
        assert_eq!(g.concepts.len(), 3, "まとめても消さない");
        let mom = g.concepts.iter().find(|c| c.name == "母").map(|c| c.id).unwrap_or_default();
        assert!(g.concepts.iter().any(|c| c.name == "おふくろ" && c.merged_into == Some(mom)));
        let typed = g.relations.iter().find(|r| r.kind == "related").map(|r| r.weight).unwrap_or_default();
        assert!((typed - 0.64).abs() < 1e-9, "2 回見た関係は強まる: {typed}");
        assert_eq!(g.mentions.len(), 5);
        let merges: i64 = s.conn.query_row("SELECT COUNT(*) FROM concept_merges", [], |r| r.get(0))?;
        assert_eq!(merges, 2, "候補と、まとめた記録");
        let known = s.known_concepts("v", "静岡に行く", 10)?;
        assert_eq!(known[0].name, "静岡", "会話に出てくるものを先に");
        assert!(known.iter().any(|k| k.name == "母" && k.aliases.contains(&"おふくろ".to_string()) && k.aliases.contains(&"お母さん".to_string())));
        assert!(!known.iter().any(|k| k.name == "おふくろ"), "まとめたものは出さない");
        // 往復が消えたら、出てきた所も読まない
        s.delete_exchange(x1)?;
        assert_eq!(s.concept_graph("v")?.mentions.len(), 3);
        assert!(s.concept_graph("other")?.concepts.is_empty(), "声ごと");
        Ok(())
    }
}
