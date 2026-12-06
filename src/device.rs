//! 計算する場所（CPU / CUDA）と精度の選択。

use anyhow::{Result, bail};
use candle_core::{DType, Device};

/// "cpu" / "cuda" / "cuda:1" を読む。
pub fn parse_device(s: &str) -> Result<Device> {
    match s {
        "cpu" => Ok(Device::Cpu),
        _ if s == "cuda" || s.starts_with("cuda:") => {
            let ord = match s.strip_prefix("cuda:") {
                Some(n) => n.parse().map_err(|_| anyhow::anyhow!("デバイスは cpu / cuda / cuda:N のどれか: {s}"))?,
                None => 0,
            };
            if !candle_core::utils::cuda_is_available() {
                bail!("CUDA が使えない（--features cuda でビルドしていないか、GPU が見つからない）");
            }
            let dev = Device::new_cuda(ord).map_err(|e| anyhow::anyhow!("GPU {ord} を使えない（ドライバと GPU を確認）: {e}"))?;
            keep_gpu_memory(&dev)?;
            Ok(dev)
        }
        _ => bail!("デバイスは cpu / cuda / cuda:N のどれか: {s}"),
    }
}

/// GPU のメモリプールに、解放したメモリを OS に返さず持っておかせる。
/// candle（cudarc）は stream ごとの非同期確保（cuMemAllocAsync）を使う。既定のプールは同期のたびに空きを OS に返すので、
/// 次の合成で大きなテンソル（デコーダの後ろのブロックは 1 枚 250 MB ほど）を確保し直すのに時間がかかる
/// （RTX 3060 で 250 MB の足し算が、確保し直しありで 7.0 ms、なしで 2.9 ms）。PyTorch もキャッシュして使い回す。
/// 持っておく分は、使った分の最大（nvidia-smi の見え方は合成のあとも下がらなくなる）。
pub fn keep_gpu_memory(dev: &Device) -> Result<()> {
    #[cfg(feature = "cuda")]
    if let Device::Cuda(d) = dev {
        use candle_core::cuda_backend::cudarc::driver::{result, sys};
        let cu_dev = d.cuda_stream().context().cu_device();
        let mut threshold = u64::MAX;
        // SAFETY: cu_dev は candle が開いた CUDA デバイス。属性の値は u64（cuuint64_t）。
        unsafe {
            let pool = result::device::get_default_mem_pool(cu_dev)?;
            result::mem_pool::set_attribute(
                pool,
                sys::CUmemPool_attribute::CU_MEMPOOL_ATTR_RELEASE_THRESHOLD,
                (&mut threshold as *mut u64).cast(),
            )?;
        }
    }
    let _ = dev;
    Ok(())
}

/// keep_gpu_memory で持っておいた空きを OS に返す（使用中のテンソルはそのまま）。
/// 同じ GPU で LLM（Ollama など別のプロセス）に生成させる前に、GPU を割り当てるスケジューラから呼ぶ。
/// 返したあとの最初の合成は、大きなテンソルの確保し直しで少し遅くなる。
pub fn release_gpu_memory(dev: &Device) -> Result<()> {
    #[cfg(feature = "cuda")]
    if let Device::Cuda(d) = dev {
        use candle_core::cuda_backend::cudarc::driver::result;
        // 解放待ちのテンソルを片づけてから返す
        dev.synchronize()?;
        let cu_dev = d.cuda_stream().context().cu_device();
        // SAFETY: cu_dev は candle が開いた CUDA デバイス
        unsafe { result::mem_pool::trim_to(result::device::get_default_mem_pool(cu_dev)?, 0)? };
    }
    let _ = dev;
    Ok(())
}

/// "f32" / "bf16" を読む。f16 は注意の内積が 65504 を超えると inf → NaN になるので受け付けない
/// （koewa-suite も cuda では bf16 / fp32 だけ）。
pub fn parse_dtype(s: &str) -> Result<DType> {
    Ok(match s {
        "f32" | "fp32" => DType::F32,
        "bf16" => DType::BF16,
        _ => bail!("精度は f32 / bf16 のどちらか: {s}"),
    })
}

/// GPU のメモリ（使用中, 全体）をバイトで返す。CPU や CUDA なしのビルドでは None。
/// 他のプロセスの使用分も含む（nvidia-smi と同じ見え方）。
pub fn gpu_memory(dev: &Device) -> Option<(usize, usize)> {
    #[cfg(feature = "cuda")]
    if let Device::Cuda(d) = dev {
        use candle_core::cuda_backend::cudarc::driver::result;
        let _ = d.cuda_stream().context().bind_to_thread();
        if let Ok((free, total)) = result::mem_get_info() {
            return Some((total - free, total));
        }
    }
    let _ = dev;
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_names() {
        assert!(matches!(parse_device("cpu").unwrap(), Device::Cpu));
        assert!(parse_device("tpu").is_err());
        assert_eq!(parse_dtype("bf16").unwrap(), DType::BF16);
        assert!(parse_dtype("f16").is_err());
        assert!(parse_device("cuda:x").unwrap_err().to_string().contains("cuda:N"));
    }

    /// 持っておいた GPU メモリが release_gpu_memory で返る。CUDA が無ければ何もしない。
    #[test]
    fn releases_kept_gpu_memory() -> Result<()> {
        let Ok(dev) = parse_device("cuda") else { return Ok(()) };
        const BYTES: usize = 1 << 30;
        let used = || gpu_memory(&dev).map(|(u, _)| u).unwrap_or(0);
        let t = candle_core::Tensor::zeros(BYTES / 4, DType::F32, &dev)?;
        dev.synchronize()?;
        drop(t);
        dev.synchronize()?;
        let kept = used();
        release_gpu_memory(&dev)?;
        let released = used();
        // 他のプロセスの増減があっても、1 GiB の半分以上は減っているはず
        assert!(kept > released + BYTES / 2, "kept {kept} released {released}");
        Ok(())
    }
}
