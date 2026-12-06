//! 文のベクトル化（CPU。cl-nagoya/ruri-v3-30m・ModernBERT）。GPU は使わない（VRAM 12 GB を TTS と LLM に残す。#105）。
//!
//! - 平均プーリングのあと長さ 1 にそろえる（ruri-v3 の sentence-transformers 設定どおり）。内積がそのまま cos 類似度になる。
//! - 問いには「検索クエリ: 」、記憶には「検索文書: 」を前に付ける（ruri-v3 の使い方どおり）。
//! - 計算は 1 スレッドの rayon プールの中でする。短い文は 1 スレッドが一番速く（Stage 0 で 1 件 11.9 ms、4 スレッドで 13.8 ms）、
//!   CPU に専門家を置いている llama-server（--cpu-moe）と取り合わない。

use anyhow::{Context, Result, bail};
use candle_core::{DType, Device, Tensor};
use candle_nn::VarBuilder;
use candle_transformers::models::modernbert;
use std::path::Path;
use tokenizers::{Tokenizer, TruncationParams};

/// 問いに付ける前置き（ruri-v3）
pub const QUERY_PREFIX: &str = "検索クエリ: ";
/// 記憶に付ける前置き（ruri-v3）
pub const DOC_PREFIX: &str = "検索文書: ";
/// 1 つの文の長さの上限（トークン）。記憶も往復も短いので、長い返答の後ろは切ってよい
const MAX_TOKENS: usize = 256;
/// 計算に使うスレッドの数
const THREADS: usize = 1;

pub struct Embedder {
    model: modernbert::ModernBert,
    tokenizer: Tokenizer,
    pool: rayon::ThreadPool,
    /// 保存するベクトルに付けるモデルの名前（フォルダ名と重みの大きさ。替えたら作り直す）
    pub model_id: String,
    pub dim: usize,
}

impl Embedder {
    /// dir: config.json・tokenizer.json・model.safetensors のあるフォルダ
    pub fn load(dir: &Path) -> Result<Self> {
        let config_text = std::fs::read_to_string(dir.join("config.json")).with_context(|| format!("{} に config.json が無い", dir.display()))?;
        if !config_text.contains("ModernBert") {
            bail!("{} は ModernBERT（ruri-v3）のモデルではない", dir.display());
        }
        let config: modernbert::Config = serde_json::from_str(&config_text)?;
        let mut tokenizer = Tokenizer::from_file(dir.join("tokenizer.json")).map_err(anyhow::Error::msg)?;
        tokenizer.with_padding(None);
        tokenizer
            .with_truncation(Some(TruncationParams { max_length: MAX_TOKENS, ..Default::default() }))
            .map_err(anyhow::Error::msg)?;
        let weights = dir.join("model.safetensors");
        let size = std::fs::metadata(&weights).with_context(|| format!("{} が無い", weights.display()))?.len();
        // SAFETY: 重みのファイルは読んでいる間に書き換えない（mmap）
        let vb = unsafe { VarBuilder::from_mmaped_safetensors(&[&weights], DType::F32, &Device::Cpu)? };
        // ruri-v3 は ModernBertModel の重みで、candle が期待する「model.」の接頭辞が無い
        let vb = vb.rename_f(|n: &str| n.strip_prefix("model.").unwrap_or(n).to_string());
        let model = modernbert::ModernBert::load(vb, &config)?;
        let pool = rayon::ThreadPoolBuilder::new().num_threads(THREADS).thread_name(|_| "embed".into()).build()?;
        let name = dir.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
        Ok(Self { model, tokenizer, pool, model_id: format!("{name}:{size}"), dim: config.hidden_size })
    }

    /// 1 つの文のベクトル（長さ 1）。prefix は QUERY_PREFIX か DOC_PREFIX
    pub fn embed(&self, prefix: &str, text: &str) -> Result<Vec<f32>> {
        self.pool.install(|| self.embed_now(&format!("{prefix}{text}")))
    }

    fn embed_now(&self, text: &str) -> Result<Vec<f32>> {
        let enc = self.tokenizer.encode(text, true).map_err(anyhow::Error::msg)?;
        let ids = Tensor::new(enc.get_ids(), &Device::Cpu)?.unsqueeze(0)?;
        let mask = Tensor::new(enc.get_attention_mask(), &Device::Cpu)?.unsqueeze(0)?;
        let hidden = self.model.forward(&ids, &mask)?;
        let m = mask.to_dtype(DType::F32)?.unsqueeze(2)?;
        let pooled = hidden.broadcast_mul(&m)?.sum(1)?.broadcast_div(&m.sum(1)?)?;
        let v: Vec<f32> = pooled.squeeze(0)?.to_vec1()?;
        Ok(normalize(v))
    }
}

/// 長さ 1 にそろえる（0 ベクトルはそのまま）
pub fn normalize(mut v: Vec<f32>) -> Vec<f32> {
    let n = v.iter().map(|x| x * x).sum::<f32>().sqrt();
    if n > 0.0 {
        v.iter_mut().for_each(|x| *x /= n);
    }
    v
}

/// 保存の形: f32 のリトルエンディアンを並べたもの（sqlite-vec の vec0 が受け付ける形と同じ。#105）
pub fn to_blob(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

/// to_blob の逆。長さが 4 の倍数でなければ None
pub fn from_blob(b: &[u8]) -> Option<Vec<f32>> {
    if !b.len().is_multiple_of(4) {
        return None;
    }
    Some(b.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn blob_round_trips_little_endian_f32() {
        let v = vec![1.0f32, -0.5, 0.25];
        let b = to_blob(&v);
        assert_eq!(b.len(), 12);
        assert_eq!(&b[..4], &1.0f32.to_le_bytes());
        assert_eq!(from_blob(&b), Some(v));
        assert_eq!(from_blob(&[0, 0, 0]), None);
    }

    #[test]
    fn normalize_makes_unit_length_and_keeps_zero() {
        let v = normalize(vec![3.0, 4.0]);
        assert!((v[0] - 0.6).abs() < 1e-6 && (v[1] - 0.8).abs() < 1e-6);
        assert_eq!(normalize(vec![0.0, 0.0]), vec![0.0, 0.0]);
    }
}
