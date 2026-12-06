//! 「近い順に k 件」の検索の差し替え口（#105）。
//! 今はメモリ上の総当たり（数年分・数万件なら数 ms）。件数が増えて、検索 1 回が 10 ms を超えるか、
//! ベクトルの常駐が 200 MB を超えたら、中身を sqlite-vec の vec0 に替える（変更はこの差し替え口の中だけ）。
//!
//! 類似度は「中心化した cos」: 全件の平均ベクトルを、記憶と問いの両方から引いてから cos を取る。
//! ruri-v3-30m はどの文どうしも cos が 0.8 台に固まり、短く当たり障りのない記憶がどの問いでも 1 位に来た（ハブ化）。
//! 平均を引くと、作ったテストセット＋実データ 1,407 往復で、上位 6 件に正解が入る割合が 0.79 → 0.87 に上がった（#105）。

use std::collections::HashMap;

/// 記憶の種類
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ItemKind {
    /// facts の 1 件
    Fact,
    /// exchanges の 1 往復
    Exchange,
    /// summary_entries の 1 件（あらすじの章に書き足した文。Stage 3）
    Summary,
}

impl ItemKind {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Fact => "fact",
            Self::Exchange => "exchange",
            Self::Summary => "summary",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "fact" => Some(Self::Fact),
            "exchange" => Some(Self::Exchange),
            "summary" => Some(Self::Summary),
            _ => None,
        }
    }
}

/// 記憶の 1 件の鍵（種類と、その表の id）
pub type ItemKey = (ItemKind, i64);

pub trait VectorIndex {
    fn insert(&mut self, key: ItemKey, vector: Vec<f32>);
    fn remove(&mut self, key: ItemKey);
    fn contains(&self, key: ItemKey) -> bool;
    fn len(&self) -> usize;
    fn is_empty(&self) -> bool {
        self.len() == 0
    }
    /// kind の記憶のうち、query に近い順に k 件（類似度は中心化した cos。ベクトルは長さ 1 の前提）。skip が真のものは除く
    fn search(&self, query: &[f32], kind: ItemKind, k: usize, skip: &dyn Fn(i64) -> bool) -> Vec<(i64, f32)>;
}

/// 中心化するのに要る件数（少ないと平均がぶれる。それまでは素の cos）
pub const CENTER_MIN_ITEMS: usize = 20;

/// メモリ上の総当たり
#[derive(Default)]
pub struct BruteForce {
    items: HashMap<ItemKey, Vec<f32>>,
    /// 全件の和（平均を出すため。次元が揃わないものは入れない）
    sum: Vec<f64>,
    /// sum に入れた件数
    summed: usize,
}

impl BruteForce {
    fn add_to_sum(&mut self, v: &[f32], sign: f64) {
        if self.sum.is_empty() {
            self.sum = vec![0.0; v.len()];
        }
        if self.sum.len() != v.len() {
            return;
        }
        for (s, x) in self.sum.iter_mut().zip(v) {
            *s += sign * f64::from(*x);
        }
        self.summed = if sign > 0.0 { self.summed + 1 } else { self.summed.saturating_sub(1) };
    }

    /// 中心化に使う平均（件数が足りなければ None）
    fn mean(&self, dim: usize) -> Option<Vec<f32>> {
        (self.summed >= CENTER_MIN_ITEMS && self.sum.len() == dim).then(|| self.sum.iter().map(|s| (s / self.summed as f64) as f32).collect())
    }
}

/// 平均を引いて長さ 1 にした cos（m が None なら素の cos）
fn centered_cos(v: &[f32], q: &[f32], m: Option<&[f32]>) -> f32 {
    match m {
        None => v.iter().zip(q).map(|(a, b)| a * b).sum(),
        Some(m) => {
            let (mut dot, mut nv, mut nq) = (0f32, 0f32, 0f32);
            for ((a, b), c) in v.iter().zip(q).zip(m) {
                let (x, y) = (a - c, b - c);
                dot += x * y;
                nv += x * x;
                nq += y * y;
            }
            let n = (nv * nq).sqrt();
            if n > 0.0 { dot / n } else { 0.0 }
        }
    }
}

impl VectorIndex for BruteForce {
    fn insert(&mut self, key: ItemKey, vector: Vec<f32>) {
        self.add_to_sum(&vector, 1.0);
        if let Some(old) = self.items.insert(key, vector) {
            self.add_to_sum(&old, -1.0);
        }
    }

    fn remove(&mut self, key: ItemKey) {
        if let Some(old) = self.items.remove(&key) {
            self.add_to_sum(&old, -1.0);
        }
    }

    fn contains(&self, key: ItemKey) -> bool {
        self.items.contains_key(&key)
    }

    fn len(&self) -> usize {
        self.items.len()
    }

    fn search(&self, query: &[f32], kind: ItemKind, k: usize, skip: &dyn Fn(i64) -> bool) -> Vec<(i64, f32)> {
        let mean = self.mean(query.len());
        let mut scored: Vec<(i64, f32)> = self
            .items
            .iter()
            .filter(|((kd, id), v)| *kd == kind && v.len() == query.len() && !skip(*id))
            .map(|((_, id), v)| (*id, centered_cos(v, query, mean.as_deref())))
            .collect();
        // 同点は新しい（id が大きい）方を先に（select_facts と同じ）
        scored.sort_by(|a, b| b.1.total_cmp(&a.1).then(b.0.cmp(&a.0)));
        scored.truncate(k);
        scored
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn search_ranks_by_cosine_within_kind_and_skips() {
        let mut ix = BruteForce::default();
        ix.insert((ItemKind::Fact, 1), vec![1.0, 0.0]);
        ix.insert((ItemKind::Fact, 2), vec![0.6, 0.8]);
        ix.insert((ItemKind::Fact, 3), vec![0.0, 1.0]);
        ix.insert((ItemKind::Exchange, 9), vec![1.0, 0.0]);
        let r = ix.search(&[1.0, 0.0], ItemKind::Fact, 2, &|_| false);
        assert_eq!(r.iter().map(|x| x.0).collect::<Vec<_>>(), vec![1, 2]);
        let r = ix.search(&[1.0, 0.0], ItemKind::Fact, 5, &|id| id == 1);
        assert_eq!(r.iter().map(|x| x.0).collect::<Vec<_>>(), vec![2, 3]);
        assert_eq!(ix.search(&[1.0, 0.0], ItemKind::Exchange, 5, &|_| false).len(), 1);
        ix.remove((ItemKind::Fact, 1));
        assert!(!ix.contains((ItemKind::Fact, 1)));
        assert_eq!(ix.len(), 3);
    }

    #[test]
    fn centering_removes_the_shared_direction() {
        let mut ix = BruteForce::default();
        // どれも同じ向き（1, 0, 0）に寄っていて、違いは 2・3 番目の成分にだけある
        let item = |y: f32, z: f32| {
            let v = [3.0f32, y, z];
            let n = v.iter().map(|x| x * x).sum::<f32>().sqrt();
            v.iter().map(|x| x / n).collect::<Vec<f32>>()
        };
        for i in 0..CENTER_MIN_ITEMS as i64 {
            ix.insert((ItemKind::Exchange, i), item(if i % 2 == 0 { 1.0 } else { -1.0 }, 0.0));
        }
        // 共通の向きが強い記憶（素の cos では問いに一番近い）と、問いと同じ違いを持つ記憶
        ix.insert((ItemKind::Fact, 100), item(0.0, 0.0));
        ix.insert((ItemKind::Fact, 101), item(0.0, 1.0));
        let q = item(0.0, 1.0);
        let r = ix.search(&q, ItemKind::Fact, 2, &|_| false);
        assert_eq!(r[0].0, 101, "{r:?}");
        assert!(r[0].1 > 0.9 && r[1].1 < 0.5, "平均を引くと、共通の向きだけの記憶は離れる: {r:?}");
        // 消すと和からも引く（同じ鍵で入れ直しても数がずれない）
        ix.insert((ItemKind::Fact, 101), item(0.0, 1.0));
        ix.remove((ItemKind::Fact, 100));
        assert_eq!(ix.summed, ix.len());
    }

    #[test]
    fn ties_prefer_newer_and_wrong_dimension_is_ignored() {
        let mut ix = BruteForce::default();
        ix.insert((ItemKind::Fact, 1), vec![1.0, 0.0]);
        ix.insert((ItemKind::Fact, 2), vec![1.0, 0.0]);
        ix.insert((ItemKind::Fact, 3), vec![1.0, 0.0, 0.0]);
        let r = ix.search(&[1.0, 0.0], ItemKind::Fact, 5, &|_| false);
        assert_eq!(r.iter().map(|x| x.0).collect::<Vec<_>>(), vec![2, 1]);
    }
}
