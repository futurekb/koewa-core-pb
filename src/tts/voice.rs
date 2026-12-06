//! 声（話者）の読み込み。koewa-suite の `voices/*.speaker.safetensors`（Speaker Inversion の埋め込み）を読む。
//! 元: koewa-suite/irodori_tts/speaker_inversion.py（load_speaker_inversion_payload・speaker_inversion_batch_tensors）。
//! 中身の `speaker_embedding`（N, D）は話者エンコーダを通したあとの状態そのもので、そのまま speaker_state に使う
//! （参照音声から作るときのような、先頭の masked mean のトークンは足さない）。マスクはすべて 1。

use anyhow::{Result, bail};
use candle_core::{DType, Device, Tensor};
use std::path::Path;

/// 声のファイルの拡張子（koewa-suite の EMBED_SUFFIX）
pub const VOICE_FILE_SUFFIX: &str = ".speaker.safetensors";
/// ファイルの中のキー
const EMBEDDING_KEY: &str = "speaker_embedding";

/// 合成に使える形にした声。声ごとに1回読み込めば、毎回の合成で使い回せる。
#[derive(Debug, Clone)]
pub struct Voice {
    pub name: String,
    /// (1, N, D)・モデルの精度
    pub state: Tensor,
    /// (1, N) の u8（すべて 1）
    pub mask: Tensor,
}

impl Voice {
    /// path: `<名前>.speaker.safetensors`。speaker_dim は ModelConfig の値（違えばエラー）。
    pub fn load(path: &Path, speaker_dim: usize, dtype: DType, dev: &Device) -> Result<Self> {
        let name = path
            .file_name()
            .and_then(|f| f.to_str())
            .and_then(|f| f.strip_suffix(VOICE_FILE_SUFFIX))
            .ok_or_else(|| anyhow::anyhow!("声のファイルは *{VOICE_FILE_SUFFIX}: {}", path.display()))?
            .to_string();
        let mut tensors = candle_core::safetensors::load(path, dev)?;
        let emb = tensors
            .remove(EMBEDDING_KEY)
            .ok_or_else(|| anyhow::anyhow!("{} に {EMBEDDING_KEY} が無い", path.display()))?;
        // (N, D) か (1, N, D)
        let emb = match emb.rank() {
            2 => emb.unsqueeze(0)?,
            3 if emb.dim(0)? == 1 => emb,
            _ => bail!("{EMBEDDING_KEY} の形 {:?} は (N, D) か (1, N, D) であること", emb.dims()),
        };
        let (_, n, d) = emb.dims3()?;
        if d != speaker_dim || n == 0 {
            bail!("{EMBEDDING_KEY} の形 {:?} がモデルの speaker_dim {speaker_dim} と合わない", emb.dims());
        }
        let state = emb.to_dtype(dtype)?.contiguous()?;
        let mask = Tensor::ones((1, n), DType::U8, dev)?;
        Ok(Self { name, state, mask })
    }
}

/// 話者の状態 (1, N, D) を `<名前>.speaker.safetensors` の形で書く（load でそのまま読める）
pub fn save(path: &Path, state: &Tensor) -> Result<()> {
    let (b, _, _) = state.dims3()?;
    if b != 1 {
        bail!("話者の状態は 1 件分であること（{b} 件）");
    }
    let emb = state.squeeze(0)?.to_dtype(DType::F32)?.to_device(&Device::Cpu)?.contiguous()?;
    candle_core::safetensors::save(&std::collections::HashMap::from([(EMBEDDING_KEY.to_string(), emb)]), path)?;
    Ok(())
}

/// フォルダの中の声のファイル（名前順）
pub fn list_voices(dir: &Path) -> Result<Vec<std::path::PathBuf>> {
    let mut v: Vec<_> = std::fs::read_dir(dir)?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.file_name().and_then(|f| f.to_str()).is_some_and(|f| f.ends_with(VOICE_FILE_SUFFIX)))
        .collect();
    v.sort();
    Ok(v)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    fn write_voice(dir: &Path, name: &str, t: &Tensor) -> std::path::PathBuf {
        let path = dir.join(format!("{name}{VOICE_FILE_SUFFIX}"));
        candle_core::safetensors::save(&HashMap::from([(EMBEDDING_KEY.to_string(), t.clone())]), &path).unwrap();
        path
    }

    #[test]
    fn saved_voice_loads_back() -> Result<()> {
        let dev = Device::Cpu;
        let dir = tempfile::tempdir()?;
        let path = dir.path().join(format!("a{VOICE_FILE_SUFFIX}"));
        let state = Tensor::randn(0f32, 1.0, (1, 3, 8), &dev)?;
        save(&path, &state)?;
        let v = Voice::load(&path, 8, DType::F32, &dev)?;
        assert_eq!((v.state - state)?.abs()?.max_all()?.to_scalar::<f32>()?, 0.0);
        Ok(())
    }

    #[test]
    fn loads_2d_and_3d_embeddings() -> Result<()> {
        let dir = std::env::temp_dir().join(format!("koewa-voice-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir)?;
        let dev = Device::Cpu;
        let a = write_voice(&dir, "a", &Tensor::randn(0f32, 1.0, (5, 8), &dev)?);
        let b = write_voice(&dir, "b", &Tensor::randn(0f32, 1.0, (1, 3, 8), &dev)?);
        let va = Voice::load(&a, 8, DType::F32, &dev)?;
        assert_eq!((va.name.as_str(), va.state.dims(), va.mask.dims()), ("a", &[1, 5, 8][..], &[1, 5][..]));
        assert_eq!(Voice::load(&b, 8, DType::F32, &dev)?.state.dims(), &[1, 3, 8]);
        assert!(Voice::load(&a, 16, DType::F32, &dev).is_err());
        assert_eq!(list_voices(&dir)?.len(), 2);
        std::fs::remove_dir_all(&dir)?;
        Ok(())
    }
}
