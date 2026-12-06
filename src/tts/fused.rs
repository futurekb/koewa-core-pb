//! 拡散モデル（と Whisper）の要素ごとの処理を1回の CUDA カーネルにまとめた演算（CUDA だけ。CPU は組み合わせ版を使う）。
//! candle の演算を組み合わせると、f32 への変換・転置・連結などでテンソルを何度もメモリ往復する。
//! RTX 3060・13 秒の文（bf16）で、注意機構の softmax・RMSNorm・RoPE・AdaLN の正規化が、行列積より重かった。
//!
//! どの演算も、組み合わせ版と同じ順で f32 で計算し、最後に入力と同じ精度で書く。
//! 違うのは足し算の順番（並列に足す）だけで、f32 で 1e-6 程度の差になる。
//! softmax だけは、スケールを掛ける前の値を一度モデルの精度に丸めない（丸めが1回減る）。

// CUDA なしのビルドでは cuda_fwd が無く、各演算の設定値を読まない
#![cfg_attr(not(feature = "cuda"), allow(dead_code))]

#[cfg(feature = "cuda")]
use candle_core::{DType, backend::BackendStorage};
use candle_core::{CpuStorage, CustomOp2, CustomOp3, Layout, Result, Shape};

/// 1ブロックのスレッド数の上限
const MAX_THREADS: u32 = 256;

fn contiguous(l: &Layout, what: &str) -> Result<(usize, usize)> {
    l.contiguous_offsets()
        .ok_or_else(|| candle_core::Error::Msg(format!("{what}: 連続でない入力は受け付けない")))
}

fn no_cpu(name: &str) -> Result<(CpuStorage, Shape)> {
    candle_core::bail!("{name}: CUDA だけ（CPU は組み合わせ版を使う）")
}

/// 1行を1ブロックで受け持つときのスレッド数（32 の倍数）
fn row_threads(d: usize) -> u32 {
    (d.div_ceil(32) * 32).clamp(32, MAX_THREADS as usize) as u32
}

// ------------------------------------------------------------------ softmax

/// att: (B, H, S, K) のスコア、mask: (B, 1, 1, K) の加算マスク（att と同じ精度）。
/// y = softmax(att * scale + mask) を f32 で計算して att の精度で返す。
pub(crate) struct ScaledMaskedSoftmax {
    pub scale: f32,
}

impl CustomOp2 for ScaledMaskedSoftmax {
    fn name(&self) -> &'static str {
        "scaled-masked-softmax"
    }
    fn cpu_fwd(&self, _: &CpuStorage, _: &Layout, _: &CpuStorage, _: &Layout) -> Result<(CpuStorage, Shape)> {
        no_cpu(self.name())
    }
    #[cfg(feature = "cuda")]
    fn cuda_fwd(
        &self,
        s1: &candle_core::CudaStorage,
        l1: &Layout,
        s2: &candle_core::CudaStorage,
        l2: &Layout,
    ) -> Result<(candle_core::CudaStorage, Shape)> {
        let (b, h, s, k) = l1.shape().dims4()?;
        if l2.shape().dims() != [b, 1, 1, k] {
            candle_core::bail!("softmax: mask {:?} は att {:?} に合わない", l2.shape(), l1.shape());
        }
        if s1.dtype() != s2.dtype() {
            candle_core::bail!("softmax: mask {:?} は att {:?} と同じ精度であること", s2.dtype(), s1.dtype());
        }
        let (a, m) = (contiguous(l1, "softmax")?, contiguous(l2, "softmax")?);
        let rows = (b * h * s) as u32;
        let out = cuda::launch2(
            "smsoftmax",
            [s1, s2],
            [a, m],
            (rows, row_threads(k)),
            &[(h * s) as u32, k as u32],
            &[self.scale],
        )?;
        Ok((out, l1.shape().clone()))
    }
}

// ------------------------------------------------------------------ RMSNorm

/// x: (..., D) を最後の次元で RMS 正規化して重みを掛ける。
/// w: f32・要素数は D の倍数（R×D）。行 r には w[(r % R)] を使う（q/k の正規化は重みが (H, Dh)）。
pub(crate) struct RmsNormOp {
    pub eps: f32,
}

impl CustomOp2 for RmsNormOp {
    fn name(&self) -> &'static str {
        "rms-norm"
    }
    fn cpu_fwd(&self, _: &CpuStorage, _: &Layout, _: &CpuStorage, _: &Layout) -> Result<(CpuStorage, Shape)> {
        no_cpu(self.name())
    }
    #[cfg(feature = "cuda")]
    fn cuda_fwd(
        &self,
        s1: &candle_core::CudaStorage,
        l1: &Layout,
        s2: &candle_core::CudaStorage,
        l2: &Layout,
    ) -> Result<(candle_core::CudaStorage, Shape)> {
        let d = *l1.shape().dims().last().unwrap_or(&0);
        let wn = l2.shape().elem_count();
        if s2.dtype() != DType::F32 || d == 0 || !wn.is_multiple_of(d) {
            candle_core::bail!("rms-norm: 重み {:?} は f32・最後の次元 {d} の倍数であること", l2.shape());
        }
        let (x, w) = (contiguous(l1, "rms-norm")?, contiguous(l2, "rms-norm")?);
        let rows = (l1.shape().elem_count() / d) as u32;
        let out = cuda::launch2("rmsnorm", [s1, s2], [x, w], (rows, row_threads(d)), &[d as u32, (wn / d) as u32], &[self.eps])?;
        Ok((out, l1.shape().clone()))
    }
}

// ------------------------------------------------------------------ AdaLN の正規化

/// x: (B, S, D)、scale・shift: (B, 1, D) の f32。y = rms(x) * (scale + 1) + shift を x の精度で返す。
pub(crate) struct RmsModulateOp {
    pub eps: f32,
}

impl CustomOp3 for RmsModulateOp {
    fn name(&self) -> &'static str {
        "rms-modulate"
    }
    fn cpu_fwd(
        &self,
        _: &CpuStorage,
        _: &Layout,
        _: &CpuStorage,
        _: &Layout,
        _: &CpuStorage,
        _: &Layout,
    ) -> Result<(CpuStorage, Shape)> {
        no_cpu(self.name())
    }
    #[cfg(feature = "cuda")]
    fn cuda_fwd(
        &self,
        s1: &candle_core::CudaStorage,
        l1: &Layout,
        s2: &candle_core::CudaStorage,
        l2: &Layout,
        s3: &candle_core::CudaStorage,
        l3: &Layout,
    ) -> Result<(candle_core::CudaStorage, Shape)> {
        let (b, s, d) = l1.shape().dims3()?;
        for (st, l) in [(s2, l2), (s3, l3)] {
            if st.dtype() != DType::F32 || l.shape().dims() != [b, 1, d] {
                candle_core::bail!("rms-modulate: scale/shift {:?} は f32 の (B, 1, D) であること", l.shape());
            }
        }
        let offs = [contiguous(l1, "rms-modulate")?, contiguous(l2, "rms-modulate")?, contiguous(l3, "rms-modulate")?];
        let out = cuda::launch3("rmsmod", [s1, s2, s3], offs, ((b * s) as u32, row_threads(d)), &[d as u32, s as u32], &[self.eps])?;
        Ok((out, l1.shape().clone()))
    }
}

// ------------------------------------------------------------------ RoPE

/// x: (B, S, H, Dh) の先頭 rot_heads 個のヘッドに、隣り合う2要素を複素数として回す RoPE を掛ける（残りはそのまま）。
/// cos・sin: (S 以上, Dh/2) の f32。計算は f32 で、x の精度で返す。
pub(crate) struct RopeOp {
    pub rot_heads: usize,
}

impl CustomOp3 for RopeOp {
    fn name(&self) -> &'static str {
        "rope-interleaved"
    }
    fn cpu_fwd(
        &self,
        _: &CpuStorage,
        _: &Layout,
        _: &CpuStorage,
        _: &Layout,
        _: &CpuStorage,
        _: &Layout,
    ) -> Result<(CpuStorage, Shape)> {
        no_cpu(self.name())
    }
    #[cfg(feature = "cuda")]
    fn cuda_fwd(
        &self,
        s1: &candle_core::CudaStorage,
        l1: &Layout,
        s2: &candle_core::CudaStorage,
        l2: &Layout,
        s3: &candle_core::CudaStorage,
        l3: &Layout,
    ) -> Result<(candle_core::CudaStorage, Shape)> {
        let (b, s, h, dh) = l1.shape().dims4()?;
        let half = dh / 2;
        for (st, l) in [(s2, l2), (s3, l3)] {
            let (rows, cols) = l.shape().dims2()?;
            if st.dtype() != DType::F32 || cols != half || rows < s || !dh.is_multiple_of(2) {
                candle_core::bail!("rope: cos/sin {:?} は f32 の (S 以上, Dh/2) であること", l.shape());
            }
        }
        let offs = [contiguous(l1, "rope")?, contiguous(l2, "rope")?, contiguous(l3, "rope")?];
        let pairs = (b * s * h * half) as u32;
        let grid = pairs.div_ceil(MAX_THREADS);
        let ints = [s as u32, h as u32, half as u32, self.rot_heads.min(h) as u32, pairs];
        let out = cuda::launch3("rope", [s1, s2, s3], offs, (grid, MAX_THREADS), &ints, &[])?;
        Ok((out, l1.shape().clone()))
    }
}

// ------------------------------------------------------------------ バイアス + GELU / バイアス + 残差（Whisper）

/// x: (..., D)、bias: (D)（x と同じ精度）。y = gelu(x + bias)（誤差関数を使う正確な GELU）
pub(crate) struct BiasGeluOp;

impl CustomOp2 for BiasGeluOp {
    fn name(&self) -> &'static str {
        "bias-gelu"
    }
    fn cpu_fwd(&self, _: &CpuStorage, _: &Layout, _: &CpuStorage, _: &Layout) -> Result<(CpuStorage, Shape)> {
        no_cpu(self.name())
    }
    #[cfg(feature = "cuda")]
    fn cuda_fwd(
        &self,
        s1: &candle_core::CudaStorage,
        l1: &Layout,
        s2: &candle_core::CudaStorage,
        l2: &Layout,
    ) -> Result<(candle_core::CudaStorage, Shape)> {
        let d = check_bias(l1, l2, s1.dtype(), s2.dtype(), self.name())?;
        let n = l1.shape().elem_count() as u32;
        let offs = [contiguous(l1, self.name())?, contiguous(l2, self.name())?];
        let out = cuda::launch2("biasgelu", [s1, s2], offs, (n.div_ceil(MAX_THREADS), MAX_THREADS), &[d, n], &[])?;
        Ok((out, l1.shape().clone()))
    }
}

/// x・res: (..., D)、bias: (D)（どれも同じ精度）。y = x + bias + res
pub(crate) struct BiasResidualOp;

impl CustomOp3 for BiasResidualOp {
    fn name(&self) -> &'static str {
        "bias-residual"
    }
    fn cpu_fwd(
        &self,
        _: &CpuStorage,
        _: &Layout,
        _: &CpuStorage,
        _: &Layout,
        _: &CpuStorage,
        _: &Layout,
    ) -> Result<(CpuStorage, Shape)> {
        no_cpu(self.name())
    }
    #[cfg(feature = "cuda")]
    fn cuda_fwd(
        &self,
        s1: &candle_core::CudaStorage,
        l1: &Layout,
        s2: &candle_core::CudaStorage,
        l2: &Layout,
        s3: &candle_core::CudaStorage,
        l3: &Layout,
    ) -> Result<(candle_core::CudaStorage, Shape)> {
        let d = check_bias(l1, l2, s1.dtype(), s2.dtype(), self.name())?;
        if l3.shape() != l1.shape() || s3.dtype() != s1.dtype() {
            candle_core::bail!("bias-residual: 残差 {:?} は x {:?} と同じ形・精度であること", l3.shape(), l1.shape());
        }
        let n = l1.shape().elem_count() as u32;
        let offs = [contiguous(l1, self.name())?, contiguous(l2, self.name())?, contiguous(l3, self.name())?];
        let grid = (n.div_ceil(MAX_THREADS), MAX_THREADS);
        let out = cuda::launch3_same("biasres", [s1, s2, s3], offs, grid, &[d, n])?;
        Ok((out, l1.shape().clone()))
    }
}

/// bias が x の最後の次元と同じ長さで、同じ精度か。返すのは最後の次元の長さ
#[cfg(feature = "cuda")]
fn check_bias(x: &Layout, b: &Layout, xd: DType, bd: DType, name: &str) -> Result<u32> {
    let d = *x.shape().dims().last().unwrap_or(&0);
    if b.shape().dims() != [d] || xd != bd {
        candle_core::bail!("{name}: bias {:?}（{bd:?}）は x {:?}（{xd:?}）の最後の次元と同じ長さ・精度であること", b.shape(), x.shape());
    }
    Ok(d as u32)
}

#[cfg(feature = "cuda")]
mod cuda {
    use candle_core::backend::BackendStorage;
    use candle_core::cuda_backend::WrapErr;
    use candle_core::cuda_backend::cudarc::driver::{LaunchArgs, LaunchConfig, PushKernelArg};
    use candle_core::{CudaStorage, DType, Result};
    use std::sync::OnceLock;

    const MODULE_NAME: &str = "koewa_fused";

    // bf16 は cuda_bf16.h を使わず、ビット演算で f32 と行き来する（nvrtc にヘッダの場所を渡さずに済む）。
    // f32 → bf16 は最近接偶数丸め（candle の to_dtype と同じ）。
    const SRC: &str = r#"
#define NEG_INF __int_as_float(0xff800000)
#define SQRT1_2 0.70710678118654752f
typedef unsigned short bf16_t;
__device__ __forceinline__ float ld(const float* p, unsigned long long i) { return p[i]; }
__device__ __forceinline__ float ld(const bf16_t* p, unsigned long long i) {
    return __uint_as_float(((unsigned int)p[i]) << 16);
}
__device__ __forceinline__ void st(float* p, unsigned long long i, float v) { p[i] = v; }
__device__ __forceinline__ void st(bf16_t* p, unsigned long long i, float v) {
    unsigned int u = __float_as_uint(v);
    if ((u & 0x7fffffffu) > 0x7f800000u) { p[i] = (bf16_t)((u >> 16) | 0x40u); return; }
    u += 0x7fffu + ((u >> 16) & 1u);
    p[i] = (bf16_t)(u >> 16);
}

// ブロック内の最大値か和（blockDim.x は 32 の倍数）
__device__ __forceinline__ float block_reduce(float v, bool is_max) {
    __shared__ float sh[32];
    for (int o = 16; o > 0; o >>= 1) {
        float w = __shfl_xor_sync(0xffffffffu, v, o);
        v = is_max ? fmaxf(v, w) : v + w;
    }
    int lane = threadIdx.x & 31, wid = threadIdx.x >> 5, nw = blockDim.x >> 5;
    if (lane == 0) sh[wid] = v;
    __syncthreads();
    if (wid == 0) {
        v = lane < nw ? sh[lane] : (is_max ? NEG_INF : 0.0f);
        for (int o = 16; o > 0; o >>= 1) {
            float w = __shfl_xor_sync(0xffffffffu, v, o);
            v = is_max ? fmaxf(v, w) : v + w;
        }
        if (lane == 0) sh[0] = v;
    }
    __syncthreads();
    float r = sh[0];
    __syncthreads();
    return r;
}

template <typename T>
__device__ void smsoftmax(const T* att, const T* mask, T* out, unsigned int rows_per_batch, unsigned int k, float scale) {
    unsigned long long row = blockIdx.x;
    const T* a = att + row * k;
    const T* m = mask + (row / rows_per_batch) * k;
    T* o = out + row * k;
    float mx = NEG_INF;
    for (unsigned int j = threadIdx.x; j < k; j += blockDim.x) mx = fmaxf(mx, ld(a, j) * scale + ld(m, j));
    mx = block_reduce(mx, true);
    float sum = 0.0f;
    for (unsigned int j = threadIdx.x; j < k; j += blockDim.x) sum += expf(ld(a, j) * scale + ld(m, j) - mx);
    sum = block_reduce(sum, false);
    for (unsigned int j = threadIdx.x; j < k; j += blockDim.x) st(o, j, expf(ld(a, j) * scale + ld(m, j) - mx) / sum);
}

// 1/sqrt(mean(x^2) + eps)
template <typename T>
__device__ float rms_inv(const T* x, unsigned int d, float eps) {
    float s = 0.0f;
    for (unsigned int j = threadIdx.x; j < d; j += blockDim.x) { float v = ld(x, j); s += v * v; }
    s = block_reduce(s, false);
    return 1.0f / sqrtf(s / (float)d + eps);
}

template <typename T>
__device__ void rmsnorm(const T* x, const float* w, T* y, unsigned int d, unsigned int wrows, float eps) {
    unsigned long long row = blockIdx.x;
    const T* xr = x + row * d;
    const float* wr = w + (row % wrows) * d;
    float r = rms_inv(xr, d, eps);
    for (unsigned int j = threadIdx.x; j < d; j += blockDim.x) st(y + row * d, j, (ld(xr, j) * r) * wr[j]);
}

template <typename T>
__device__ void rmsmod(const T* x, const float* scale, const float* shift, T* y, unsigned int d, unsigned int s, float eps) {
    unsigned long long row = blockIdx.x;
    const T* xr = x + row * d;
    const float* sc = scale + (row / s) * d;
    const float* sh = shift + (row / s) * d;
    float r = rms_inv(xr, d, eps);
    for (unsigned int j = threadIdx.x; j < d; j += blockDim.x) st(y + row * d, j, (ld(xr, j) * r) * (sc[j] + 1.0f) + sh[j]);
}

// 1スレッドが1組（2要素）を受け持つ
template <typename T>
__device__ void rope(const T* x, const float* cs, const float* sn, T* y,
                     unsigned int s, unsigned int h, unsigned int half, unsigned int rot, unsigned int pairs) {
    unsigned int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= pairs) return;
    unsigned int i = p % half;
    unsigned int head = (p / half) % h;
    unsigned int pos = (p / (half * h)) % s;
    unsigned long long e = 2ull * p;
    float x0 = ld(x, e), x1 = ld(x, e + 1);
    if (head < rot) {
        float c = cs[pos * half + i], sv = sn[pos * half + i];
        st(y, e, x0 * c - x1 * sv);
        st(y, e + 1, x0 * sv + x1 * c);
    } else {
        st(y, e, x0);
        st(y, e + 1, x1);
    }
}

extern "C" __global__ void smsoftmax_f32(const float* a, const float* m, float* o, unsigned int rpb, unsigned int k, float sc) { smsoftmax(a, m, o, rpb, k, sc); }
extern "C" __global__ void smsoftmax_bf16(const bf16_t* a, const bf16_t* m, bf16_t* o, unsigned int rpb, unsigned int k, float sc) { smsoftmax(a, m, o, rpb, k, sc); }
extern "C" __global__ void rmsnorm_f32(const float* x, const float* w, float* y, unsigned int d, unsigned int wr, float eps) { rmsnorm(x, w, y, d, wr, eps); }
extern "C" __global__ void rmsnorm_bf16(const bf16_t* x, const float* w, bf16_t* y, unsigned int d, unsigned int wr, float eps) { rmsnorm(x, w, y, d, wr, eps); }
extern "C" __global__ void rmsmod_f32(const float* x, const float* sc, const float* sh, float* y, unsigned int d, unsigned int s, float eps) { rmsmod(x, sc, sh, y, d, s, eps); }
extern "C" __global__ void rmsmod_bf16(const bf16_t* x, const float* sc, const float* sh, bf16_t* y, unsigned int d, unsigned int s, float eps) { rmsmod(x, sc, sh, y, d, s, eps); }
extern "C" __global__ void rope_f32(const float* x, const float* c, const float* sn, float* y, unsigned int s, unsigned int h, unsigned int hf, unsigned int rot, unsigned int n) { rope(x, c, sn, y, s, h, hf, rot, n); }
extern "C" __global__ void rope_bf16(const bf16_t* x, const float* c, const float* sn, bf16_t* y, unsigned int s, unsigned int h, unsigned int hf, unsigned int rot, unsigned int n) { rope(x, c, sn, y, s, h, hf, rot, n); }

// 1スレッドが1要素。bias は最後の次元（長さ d）に沿って繰り返す
template <typename T>
__device__ void biasgelu(const T* x, const T* b, T* y, unsigned int d, unsigned int n) {
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float v = ld(x, i) + ld(b, i % d);
    st(y, i, 0.5f * v * (1.0f + erff(v * SQRT1_2)));
}
template <typename T>
__device__ void biasres(const T* x, const T* b, const T* r, T* y, unsigned int d, unsigned int n) {
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    st(y, i, ld(x, i) + ld(b, i % d) + ld(r, i));
}
extern "C" __global__ void biasgelu_f32(const float* x, const float* b, float* y, unsigned int d, unsigned int n) { biasgelu(x, b, y, d, n); }
extern "C" __global__ void biasgelu_bf16(const bf16_t* x, const bf16_t* b, bf16_t* y, unsigned int d, unsigned int n) { biasgelu(x, b, y, d, n); }
extern "C" __global__ void biasres_f32(const float* x, const float* b, const float* r, float* y, unsigned int d, unsigned int n) { biasres(x, b, r, y, d, n); }
extern "C" __global__ void biasres_bf16(const bf16_t* x, const bf16_t* b, const bf16_t* r, bf16_t* y, unsigned int d, unsigned int n) { biasres(x, b, r, y, d, n); }
"#;

    /// 初回に nvrtc で PTX にする（以後は使い回す）
    fn ptx() -> Result<&'static str> {
        static PTX: OnceLock<std::result::Result<String, String>> = OnceLock::new();
        PTX.get_or_init(|| {
            candle_core::cuda_backend::cudarc::nvrtc::compile_ptx(SRC)
                .map(|p| p.to_src())
                .map_err(|e| format!("fused: nvrtc のコンパイルに失敗: {e:?}"))
        })
        .as_deref()
        .map_err(|e| candle_core::Error::Msg(e.clone()))
    }

    fn push_scalars<'a>(b: &mut LaunchArgs<'a>, ints: &'a [u32], floats: &'a [f32]) {
        for v in ints {
            b.arg(v);
        }
        for v in floats {
            b.arg(v);
        }
    }

    /// 1つ目の入力と同じ精度・要素数の出力を作り、`{name}_{f32|bf16}` を起動する。
    /// 2つ目の入力の精度は、カーネルの宣言に合わせて呼び出し側で確かめておく（softmax は x と同じ、ほかは f32）。
    pub(super) fn launch2(
        name: &str,
        [x, a]: [&CudaStorage; 2],
        [xo, ao]: [(usize, usize); 2],
        (grid, block): (u32, u32),
        ints: &[u32],
        floats: &[f32],
    ) -> Result<CudaStorage> {
        let dev = &x.device;
        let cfg = LaunchConfig { grid_dim: (grid, 1, 1), block_dim: (block, 1, 1), shared_mem_bytes: 0 };
        let n = xo.1 - xo.0;
        macro_rules! go {
            ($t:ty, $suffix:expr, $at:ty) => {{
                let xs = x.as_cuda_slice::<$t>()?.slice(xo.0..xo.1);
                let as_ = a.as_cuda_slice::<$at>()?.slice(ao.0..ao.1);
                let func = dev.get_or_load_custom_func(&format!("{name}_{}", $suffix), MODULE_NAME, ptx()?)?;
                // SAFETY: すべての要素をカーネルが書く
                let out = unsafe { dev.alloc::<$t>(n)? };
                let mut b = func.builder();
                b.arg(&xs);
                b.arg(&as_);
                b.arg(&out);
                push_scalars(&mut b, ints, floats);
                // SAFETY: 引数の型と個数はカーネルの宣言と合わせてある
                unsafe { b.launch(cfg) }.w()?;
                CudaStorage::wrap_cuda_slice(out, dev.clone())
            }};
        }
        Ok(match (x.dtype(), a.dtype()) {
            (DType::F32, DType::F32) => go!(f32, "f32", f32),
            (DType::BF16, DType::BF16) => go!(half::bf16, "bf16", half::bf16),
            (DType::BF16, DType::F32) => go!(half::bf16, "bf16", f32),
            (xd, ad) => candle_core::bail!("{name}: {xd:?}・{ad:?} の組は未対応"),
        })
    }

    /// launch2 の入力3つ版（2つ目・3つ目は f32）
    pub(super) fn launch3(
        name: &str,
        [x, a, c]: [&CudaStorage; 3],
        [xo, ao, co]: [(usize, usize); 3],
        (grid, block): (u32, u32),
        ints: &[u32],
        floats: &[f32],
    ) -> Result<CudaStorage> {
        let dev = &x.device;
        let cfg = LaunchConfig { grid_dim: (grid, 1, 1), block_dim: (block, 1, 1), shared_mem_bytes: 0 };
        let n = xo.1 - xo.0;
        let as_ = a.as_cuda_slice::<f32>()?.slice(ao.0..ao.1);
        let cs = c.as_cuda_slice::<f32>()?.slice(co.0..co.1);
        macro_rules! go {
            ($t:ty, $suffix:expr) => {{
                let xs = x.as_cuda_slice::<$t>()?.slice(xo.0..xo.1);
                let func = dev.get_or_load_custom_func(&format!("{name}_{}", $suffix), MODULE_NAME, ptx()?)?;
                // SAFETY: すべての要素をカーネルが書く
                let out = unsafe { dev.alloc::<$t>(n)? };
                let mut b = func.builder();
                b.arg(&xs);
                b.arg(&as_);
                b.arg(&cs);
                b.arg(&out);
                push_scalars(&mut b, ints, floats);
                // SAFETY: 引数の型と個数はカーネルの宣言と合わせてある
                unsafe { b.launch(cfg) }.w()?;
                CudaStorage::wrap_cuda_slice(out, dev.clone())
            }};
        }
        Ok(match x.dtype() {
            DType::F32 => go!(f32, "f32"),
            DType::BF16 => go!(half::bf16, "bf16"),
            xd => candle_core::bail!("{name}: {xd:?} は未対応"),
        })
    }

    /// 入力3つがどれも x と同じ精度のときの launch3（整数の引数だけ）
    pub(super) fn launch3_same(
        name: &str,
        [x, a, c]: [&CudaStorage; 3],
        [xo, ao, co]: [(usize, usize); 3],
        (grid, block): (u32, u32),
        ints: &[u32],
    ) -> Result<CudaStorage> {
        let dev = &x.device;
        let cfg = LaunchConfig { grid_dim: (grid, 1, 1), block_dim: (block, 1, 1), shared_mem_bytes: 0 };
        let n = xo.1 - xo.0;
        macro_rules! go {
            ($t:ty, $suffix:expr) => {{
                let xs = x.as_cuda_slice::<$t>()?.slice(xo.0..xo.1);
                let as_ = a.as_cuda_slice::<$t>()?.slice(ao.0..ao.1);
                let cs = c.as_cuda_slice::<$t>()?.slice(co.0..co.1);
                let func = dev.get_or_load_custom_func(&format!("{name}_{}", $suffix), MODULE_NAME, ptx()?)?;
                // SAFETY: すべての要素をカーネルが書く
                let out = unsafe { dev.alloc::<$t>(n)? };
                let mut b = func.builder();
                b.arg(&xs);
                b.arg(&as_);
                b.arg(&cs);
                b.arg(&out);
                push_scalars(&mut b, ints, &[]);
                // SAFETY: 引数の型と個数はカーネルの宣言と合わせてある
                unsafe { b.launch(cfg) }.w()?;
                CudaStorage::wrap_cuda_slice(out, dev.clone())
            }};
        }
        Ok(match x.dtype() {
            DType::F32 => go!(f32, "f32"),
            DType::BF16 => go!(half::bf16, "bf16"),
            xd => candle_core::bail!("{name}: {xd:?} は未対応"),
        })
    }
}
