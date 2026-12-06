//! 概念と関係のネットワークをメモリに載せて、連想をたどる（活性化の拡散。#105 Stage 2）。
//!
//! 1. 入口: 相手の発言に出てきた概念（別名の文字の一致）と、意味の近さで思い出した往復に出てくる概念に、活性を与える。
//! 2. 関係に沿って HOPS_MAX 段まで流す。流れる量は「活性 × 関係の重さ × 段ごとの減衰 × 概念の強さ」。ACT_MIN より下は止める。
//!    1 つの概念から流すのは、重い関係の上位 FANOUT 本まで（何にでもつながる概念から全部に広がらないように）。
//! 3. 活性のある概念が出てくる記憶（往復・facts）に点を付ける。多くの記憶に出てくる概念ほど 1 件あたりの点を小さくする（「仕事」より「ポチ」）。
//!
//! 関係の種類は問わず、向きも持たない（「母は静岡に住む」も「静岡 → 母」と連想する）。同じ 2 つの概念の関係は 1 本にまとめる。

use super::index::{ItemKey, ItemKind};
use crate::llm::concepts::{CO_KIND, normalize};
use crate::storage::concepts::GraphRows;
use std::collections::{HashMap, HashSet};

/// たどる段の数
const HOPS_MAX: usize = 2;
/// 1 段ごとに残る割合
const HOP_DECAY: f32 = 0.6;
/// これより弱い活性は流さない
const ACT_MIN: f32 = 0.08;
/// 1 つの概念から流す関係の数
const FANOUT: usize = 8;
/// 「一緒に出た」だけの関係は、書かれた関係より弱く数える
const CO_SCALE: f32 = 0.5;
/// 1 文字の言い方で入口にしてよい文字（漢字だけ。「母」「猫」は 1 文字でも具体的。かなの 1 文字は助詞と重なる）
fn single_char_ok(c: char) -> bool {
    ('\u{4E00}'..='\u{9FFF}').contains(&c)
}

/// 概念の 1 つ（まとめた先だけを持つ）
#[derive(Debug, Clone)]
struct Node {
    name: String,
    strength: f32,
}

/// たどった結果の 1 つ
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Active {
    pub act: f32,
    /// 入口からの段の数（入口は 0）
    pub hop: usize,
    /// どの概念から来たか（入口は None）
    pub parent: Option<i64>,
}

/// 点を付けた記憶
#[derive(Debug, Clone, PartialEq)]
pub struct Scored {
    pub id: i64,
    pub score: f32,
    /// 一番点をくれた概念
    pub via: i64,
}

#[derive(Debug, Default)]
pub struct Graph {
    nodes: HashMap<i64, Node>,
    /// (表記をそろえた言い方の文字, 概念)。長い言い方から順に。照合のたびに文字に分けないよう、読んだときに分けておく
    forms: Vec<(Vec<char>, i64)>,
    /// 概念 → (となりの概念, 重さ)。重い順
    adj: HashMap<i64, Vec<(i64, f32)>>,
    /// 概念 → 出てくる記憶
    mentions: HashMap<i64, Vec<ItemKey>>,
    /// 記憶 → 出てくる概念
    concepts_of: HashMap<ItemKey, Vec<i64>>,
}

impl Graph {
    /// DB の行から作る。facts は (id, 文)。facts に出てくる概念は文字の一致で結ぶ
    pub fn build(rows: &GraphRows, facts: &[(i64, String)]) -> Self {
        let parent: HashMap<i64, Option<i64>> = rows.concepts.iter().map(|c| (c.id, c.merged_into)).collect();
        let root = |id: i64| {
            let mut id = id;
            for _ in 0..parent.len() {
                match parent.get(&id).copied().flatten() {
                    Some(n) if n != id && parent.contains_key(&n) => id = n,
                    _ => break,
                }
            }
            id
        };
        let mut g = Graph::default();
        for c in rows.concepts.iter().filter(|c| root(c.id) == c.id) {
            g.nodes.insert(c.id, Node { name: c.name.clone(), strength: c.strength.clamp(0.0, 1.0) as f32 });
        }
        let mut forms: HashMap<String, i64> = HashMap::new();
        for (f, id) in &rows.aliases {
            let r = root(*id);
            let one_kana = f.chars().count() == 1 && !f.chars().all(single_char_ok);
            if g.nodes.contains_key(&r) && !f.is_empty() && !one_kana {
                forms.insert(f.clone(), r);
            }
        }
        g.forms = forms.into_iter().map(|(f, id)| (f.chars().collect(), id)).collect();
        g.forms.sort_by(|a, b| b.0.len().cmp(&a.0.len()).then_with(|| a.0.cmp(&b.0)));
        let mut pair: HashMap<(i64, i64), f32> = HashMap::new();
        for r in &rows.relations {
            let (a, b) = (root(r.src), root(r.dst));
            if a == b || !g.nodes.contains_key(&a) || !g.nodes.contains_key(&b) {
                continue;
            }
            let w = (r.weight.clamp(0.0, 1.0) as f32) * if r.kind == CO_KIND { CO_SCALE } else { 1.0 };
            // 同じ 2 つの間の関係は 1 本に（どれか 1 本で通じればよい: 1 - Π(1 - w)）
            let e = pair.entry((a.min(b), a.max(b))).or_insert(0.0);
            *e = 1.0 - (1.0 - *e) * (1.0 - w);
        }
        for ((a, b), w) in pair {
            g.adj.entry(a).or_default().push((b, w));
            g.adj.entry(b).or_default().push((a, w));
        }
        for list in g.adj.values_mut() {
            list.sort_by(|x, y| y.1.total_cmp(&x.1).then(x.0.cmp(&y.0)));
        }
        let fact_hits: Vec<(i64, i64)> = facts.iter().flat_map(|(id, text)| g.seeds_in(text).into_iter().map(move |c| (c, *id))).collect();
        let mut link = |c: i64, key: ItemKey| {
            let m = g.mentions.entry(c).or_default();
            if !m.contains(&key) {
                m.push(key);
                g.concepts_of.entry(key).or_default().push(c);
            }
        };
        for (c, x) in &rows.mentions {
            let r = root(*c);
            if g.nodes.contains_key(&r) {
                link(r, (ItemKind::Exchange, *x));
            }
        }
        for (c, id) in fact_hits {
            link(c, (ItemKind::Fact, id));
        }
        g
    }

    pub fn len(&self) -> usize {
        self.nodes.len()
    }

    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }

    pub fn name(&self, id: i64) -> Option<&str> {
        self.nodes.get(&id).map(|n| n.name.as_str())
    }

    /// 文に出てくる概念（長い言い方を先に取り、取った所に重なる短い言い方は数えない。「お母さん」の中の「母」など）
    pub fn seeds_in(&self, text: &str) -> Vec<i64> {
        let mut t: Vec<char> = normalize(text).chars().collect();
        let mut out = Vec::new();
        for (f, id) in &self.forms {
            let mut i = 0;
            while i + f.len() <= t.len() {
                if t[i..i + f.len()] == f[..] {
                    if !out.contains(id) {
                        out.push(*id);
                    }
                    // 取った所は埋めて、短い言い方に二度数えさせない
                    t[i..i + f.len()].iter_mut().for_each(|c| *c = '\0');
                    i += f.len();
                } else {
                    i += 1;
                }
            }
        }
        out
    }

    /// 記憶に出てくる概念
    pub fn concepts_of(&self, key: ItemKey) -> &[i64] {
        self.concepts_of.get(&key).map(Vec::as_slice).unwrap_or_default()
    }

    /// 入口（概念, 活性）から流す
    pub fn spread(&self, seeds: &[(i64, f32)]) -> HashMap<i64, Active> {
        let mut act: HashMap<i64, Active> = HashMap::new();
        for &(id, a) in seeds {
            if self.nodes.contains_key(&id) && act.get(&id).is_none_or(|x| x.act < a) {
                act.insert(id, Active { act: a, hop: 0, parent: None });
            }
        }
        let mut frontier: Vec<i64> = act.keys().copied().collect();
        frontier.sort_unstable();
        for hop in 1..=HOPS_MAX {
            let mut next = Vec::new();
            for u in frontier {
                let a = act[&u].act;
                for &(v, w) in self.adj.get(&u).map(Vec::as_slice).unwrap_or_default().iter().take(FANOUT) {
                    let strength = self.nodes.get(&v).map_or(0.0, |n| n.strength);
                    let flowed = a * w * HOP_DECAY * strength;
                    if flowed < ACT_MIN || act.get(&v).is_some_and(|x| x.act >= flowed) {
                        continue;
                    }
                    act.insert(v, Active { act: flowed, hop, parent: Some(u) });
                    if !next.contains(&v) {
                        next.push(v);
                    }
                }
            }
            frontier = next;
        }
        act
    }

    /// 入口から id までの名前（「桜 → 母 → 静岡」）
    pub fn path(&self, act: &HashMap<i64, Active>, id: i64) -> Vec<String> {
        let mut out = Vec::new();
        let mut cur = Some(id);
        let mut seen = HashSet::new();
        while let Some(c) = cur {
            if !seen.insert(c) {
                break;
            }
            out.push(self.name(c).unwrap_or("?").to_string());
            cur = act.get(&c).and_then(|a| a.parent);
        }
        out.reverse();
        out
    }

    /// 活性のある概念が出てくる kind の記憶に点を付ける（高い順。skip は除く）
    pub fn score_items(&self, act: &HashMap<i64, Active>, kind: ItemKind, skip: &dyn Fn(i64) -> bool) -> Vec<Scored> {
        let mut scores: HashMap<i64, (f32, i64, f32)> = HashMap::new();
        let mut ids: Vec<&i64> = act.keys().collect();
        ids.sort_unstable();
        for c in ids {
            let a = act[c].act;
            let items = self.mentions.get(c).map(Vec::as_slice).unwrap_or_default();
            // 多くの記憶に出てくる概念は、1 件あたりの手掛かりが弱い
            let share = a / (1.0 + (items.len() as f32).ln());
            for &(k, id) in items {
                if k != kind || skip(id) {
                    continue;
                }
                let e = scores.entry(id).or_insert((0.0, *c, 0.0));
                e.0 += share;
                if share > e.2 {
                    (e.1, e.2) = (*c, share);
                }
            }
        }
        let mut out: Vec<Scored> = scores.into_iter().map(|(id, (score, via, _))| Scored { id, score, via }).collect();
        // 同点は新しい（id の大きい）方を先に
        out.sort_by(|a, b| b.score.total_cmp(&a.score).then(b.id.cmp(&a.id)));
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::storage::concepts::{ConceptRow, RelationRow};

    fn rows() -> GraphRows {
        let c = |id: i64, name: &str, merged_into: Option<i64>| ConceptRow { id, name: name.into(), kind: "thing".into(), strength: 1.0, merged_into };
        let r = |src: i64, dst: i64, kind: &str, weight: f64| RelationRow { src, dst, kind: kind.into(), weight };
        GraphRows {
            concepts: vec![c(1, "桜", None), c(2, "母", None), c(3, "静岡", None), c(4, "引っ越し", None), c(5, "おふくろ", Some(2)), c(6, "仕事", None)],
            aliases: vec![("桜".into(), 1), ("母".into(), 2), ("お母さん".into(), 2), ("静岡".into(), 3), ("引っ越し".into(), 4), ("おふくろ".into(), 5), ("仕事".into(), 6)],
            relations: vec![r(1, 2, "related", 0.64), r(5, 3, "lives_in", 0.64), r(3, 4, "related", 0.4), r(1, 2, CO_KIND, 0.15)],
            mentions: vec![(1, 10), (2, 11), (5, 12), (3, 12), (4, 13), (6, 14), (6, 15), (6, 16)],
        }
    }

    #[test]
    fn seeds_prefer_long_forms_and_skip_single_kana() {
        let g = Graph::build(&rows(), &[]);
        assert_eq!(g.seeds_in("お母さんと桜を見た"), vec![2, 1], "「お母さん」で取った所の「母」は数えない");
        assert_eq!(g.seeds_in("母が来た"), vec![2], "漢字の 1 文字は入口になる");
        assert!(g.seeds_in("今日は晴れ").is_empty());
    }

    #[test]
    fn spreads_through_merged_concepts_with_decay() {
        let g = Graph::build(&rows(), &[(100, "ユーザーの母は静岡に住んでいる".into())]);
        assert_eq!(g.len(), 5, "まとめたものは数えない");
        let act = g.spread(&[(1, 1.0)]);
        assert_eq!(act[&2].hop, 1);
        assert_eq!(act[&3].hop, 2, "まとめた「おふくろ」の関係も「母」からたどる");
        assert!(!act.contains_key(&4), "3 段目は流さない");
        assert!(act[&2].act > act[&3].act);
        assert_eq!(g.path(&act, 3), vec!["桜", "母", "静岡"]);
        let ex = g.score_items(&act, ItemKind::Exchange, &|_| false);
        assert_eq!(ex[0].id, 10, "入口の概念の往復が一番");
        assert!(ex.iter().any(|s| s.id == 12 && s.via == 2), "まとめた概念の往復も、残った方から点が付く");
        let skipped = g.score_items(&act, ItemKind::Exchange, &|id| id == 10);
        assert!(skipped.iter().all(|s| s.id != 10));
        let facts = g.score_items(&act, ItemKind::Fact, &|_| false);
        assert_eq!(facts.iter().map(|s| s.id).collect::<Vec<_>>(), vec![100], "facts は文字の一致で結ぶ");
    }

    #[test]
    fn common_concepts_give_less_per_item() {
        let g = Graph::build(&rows(), &[]);
        let act = g.spread(&[(6, 1.0), (4, 1.0)]);
        let ex = g.score_items(&act, ItemKind::Exchange, &|_| false);
        assert_eq!(ex[0].id, 13, "3 件に出る「仕事」より、1 件だけの「引っ越し」");
    }
}
