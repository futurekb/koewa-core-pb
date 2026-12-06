//! 話者のベクトル（WeSpeaker ResNet34 の ONNX を ONNX Runtime の CPU で動かす。#120）。
//! 入力は Kaldi 互換の 80 本のフィルタバンクから発話ごとの平均を引いたもの、出力は長さ 1 にした 256 次元。

use std::path::Path;

use anyhow::{Context, Result, anyhow};
use ort::session::Session;
use ort::value::Tensor;

use super::fbank::{Fbank, NUM_BINS};

/// CPU のスレッド数。4 で 0.5 / 1.0 / 2.0 秒の声に 6 / 14 / 23 ms（1 で 18 / 35 / 70 ms、全コアで 7 / 9 / 18 ms。check_speaker）。
/// マイクの 1 ブロック（32 ms）に収まり、ほかの処理から CPU を取りすぎない数
const INTRA_THREADS: usize = 4;

/// 声の長さ（秒）からベクトルを作るもの。テストでは偽物に差し替える
pub trait Embed {
    fn embed(&mut self, x: &[f32]) -> Result<Vec<f32>>;
}

pub struct Embedder {
    fbank: Fbank,
    session: Session,
    _env: ort::environment::Environment,
}

impl Embedder {
    pub fn load(model: &Path) -> Result<Self> {
        let env = ort::init().with_name("koewa-speaker").build().map_err(|e| anyhow!("ONNX Runtime を用意できない: {e}"))?;
        let session = Session::builder(&env)
            .and_then(|b| b.with_intra_threads(INTRA_THREADS).map_err(Into::into))
            .and_then(|mut b| b.commit_from_file(model))
            .map_err(|e| anyhow!("{e}"))
            .with_context(|| format!("話者のモデルを読めない: {}", model.display()))?;
        Ok(Self { fbank: Fbank::new(), session, _env: env })
    }

    /// 平均を引いたフィルタバンク（PyTorch 版との一致を確かめるため公開する）
    pub fn features(&self, x: &[f32]) -> Vec<[f32; NUM_BINS]> {
        let mut rows = self.fbank.compute(x);
        if rows.is_empty() {
            return rows;
        }
        let n = rows.len() as f32;
        let mut mean = [0f32; NUM_BINS];
        for r in &rows {
            mean.iter_mut().zip(r).for_each(|(m, v)| *m += v / n);
        }
        for r in &mut rows {
            r.iter_mut().zip(&mean).for_each(|(v, m)| *v -= m);
        }
        rows
    }
}

impl Embed for Embedder {
    fn embed(&mut self, x: &[f32]) -> Result<Vec<f32>> {
        let rows = self.features(x);
        anyhow::ensure!(!rows.is_empty(), "声が短すぎる（{} 標本）", x.len());
        let t = rows.len();
        let flat: Vec<f32> = rows.into_iter().flatten().collect();
        let input = Tensor::from_array(([1usize, t, NUM_BINS], flat)).map_err(|e| anyhow!("{e}"))?;
        let out = self.session.run(ort::inputs![input]).map_err(|e| anyhow!("話者のベクトルを作れない: {e}"))?;
        let (_, e) = out[0].try_extract_tensor::<f32>().map_err(|e| anyhow!("{e}"))?;
        Ok(normalize(e))
    }
}

/// 長さ 1 にする
pub fn normalize(e: &[f32]) -> Vec<f32> {
    let n = e.iter().map(|v| v * v).sum::<f32>().sqrt() + 1e-12;
    e.iter().map(|v| v / n).collect()
}

pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}
