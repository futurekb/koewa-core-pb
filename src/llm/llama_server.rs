//! llama-server（llama.cpp）を起動して止める。koewa-suite の voice_suite/remote/llama_server.py と同じ起動のしかた。
//! - exe は Ollama に付いてくるもの（%LOCALAPPDATA%\Programs\Ollama\lib\ollama\llama-server.exe）を使う。
//! - モデルは Ollama の名前（gemma4:26b-a4b-it-qat など）か .gguf のパス。名前なら Ollama のマニフェストから GGUF の場所を引く
//!   （層の mediaType が application/vnd.ollama.image.model のもの。gemma4 は画像・音声用の層もある）。
//! - MoE の専門家を RAM に置く（--cpu-moe）。gemma4 26B で VRAM は約 2.5 GB に収まり、TTS・Whisper と同じ GPU に載る
//!   （Ollama で動かすと 9.5 GB 使い、載らなかった）。
//! - そのまま起動すると GPU を見つけないので、PATH の先頭に cuda_v12 と exe の場所を足し、GGML_BACKEND_PATH を渡す。
//! - mmap のまま専門家を CPU に置くと読み込みが数分かかるので --load-mode none。読み込み中の /health は 503。
//! - すでにそのポートで動いていればそれを使い、止めるのは自分で起動したものだけ。

use super::llama::{DEFAULT_LLAMA_PORT, Health, LlamaClient};
use anyhow::{Context, Result, anyhow, bail};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

/// koewa-suite の TALK_LLAMACPP_CTX
pub const DEFAULT_CTX: usize = 8192;
/// koewa-suite の TALK_LLAMACPP_THREADS（i7-12700F の P コア 8 つ）
pub const DEFAULT_THREADS: usize = 8;
/// 準備できるまで待つ上限（koewa-suite の TALK_LLAMACPP_LOAD_TIMEOUT_S）
pub const DEFAULT_LOAD_TIMEOUT: Duration = Duration::from_secs(600);
/// /health を見る間隔
const HEALTH_POLL: Duration = Duration::from_millis(500);
/// GPU に載せる層の数（全部）
const GPU_LAYERS: &str = "99";
/// -np 1: 枠を 1 つだけにする
/// 会話の枠と、記憶の整理の枠（memory_slot のとき）
pub const CONVERSATION_SLOT: u32 = 0;
pub const MEMORY_SLOT: u32 = 1;
/// --load-mode none: mmap しない（専門家を CPU に置くと、mmap のままでは読み込みが数分かかる）
const LOAD_MODE: &str = "none";
const OLLAMA_REGISTRY: &str = "registry.ollama.ai";
const OLLAMA_LIBRARY: &str = "library";
const OLLAMA_DEFAULT_TAG: &str = "latest";
const MODEL_LAYER: &str = "application/vnd.ollama.image.model";
const GGML_CUDA_DLL: &str = "ggml-cuda.dll";
/// Windows の CreateProcess の CREATE_NO_WINDOW
#[cfg(windows)]
const CREATE_NO_WINDOW: u32 = 0x0800_0000;

#[derive(Debug, Clone, PartialEq)]
pub struct LlamaServerSettings {
    /// Ollama のモデル名か .gguf のパス
    pub model: String,
    pub port: u16,
    pub ctx: usize,
    pub threads: usize,
    /// 1 つの枠だけにする（-np 1）。先読みを後から来た依頼で切っても、読んだ所が使い回される
    pub single_slot: bool,
    /// None なら Ollama に付いてくるもの
    pub exe: Option<PathBuf>,
    /// CUDA の部品の場所。None なら exe の隣の cuda_v12
    pub cuda_dir: Option<PathBuf>,
    /// サーバのログを書く場所。None なら捨てる
    pub log_path: Option<PathBuf>,
    /// 記憶の整理のための枠をもう 1 つ持つ（-np 2。文脈の長さは枠ごとに ctx のまま）。VRAM は約 0.5 GB 増える
    pub memory_slot: bool,
    /// MoE の専門家を CPU に置く層の数（--n-cpu-moe）。None なら全部の層（--cpu-moe）。
    /// 少ないほど速いが VRAM を食う（gemma4 26B・RTX 3060: 全部 21.2 トークン/秒・2.6 GB、24 で 24.6・5.1 GB、20 で 28.0・6.7 GB）
    pub cpu_moe_layers: Option<u32>,
}

impl Default for LlamaServerSettings {
    fn default() -> Self {
        Self {
            model: "gemma4:26b-a4b-it-qat".into(),
            port: DEFAULT_LLAMA_PORT,
            ctx: DEFAULT_CTX,
            threads: DEFAULT_THREADS,
            single_slot: true,
            exe: None,
            cuda_dir: None,
            log_path: None,
            cpu_moe_layers: None,
            memory_slot: false,
        }
    }
}

impl LlamaServerSettings {
    pub fn base_url(&self) -> String {
        format!("http://127.0.0.1:{}", self.port)
    }

    pub fn exe_path(&self) -> Result<PathBuf> {
        match &self.exe {
            Some(p) => Ok(p.clone()),
            None => Ok(default_ollama_lib()?.join("llama-server.exe")),
        }
    }

    fn cuda_path(&self, exe: &Path) -> PathBuf {
        self.cuda_dir.clone().unwrap_or_else(|| exe.parent().unwrap_or(Path::new(".")).join("cuda_v12"))
    }
}

/// Ollama の部品の場所（%LOCALAPPDATA%\Programs\Ollama\lib\ollama）
pub fn default_ollama_lib() -> Result<PathBuf> {
    let base = std::env::var_os("LOCALAPPDATA").ok_or_else(|| anyhow!("LOCALAPPDATA が無い（llama-server の場所は設定で指定する）"))?;
    Ok(PathBuf::from(base).join("Programs").join("Ollama").join("lib").join("ollama"))
}

/// Ollama のモデルの置き場所（OLLAMA_MODELS か ~/.ollama/models）
pub fn ollama_models_dir() -> Result<PathBuf> {
    if let Some(d) = std::env::var_os("OLLAMA_MODELS") {
        return Ok(PathBuf::from(d));
    }
    let home = std::env::var_os("USERPROFILE")
        .or_else(|| std::env::var_os("HOME"))
        .ok_or_else(|| anyhow!("ホームのフォルダが分からない（OLLAMA_MODELS で指定できる）"))?;
    Ok(PathBuf::from(home).join(".ollama").join("models"))
}

/// Ollama の名前のマニフェストの場所。"gemma4:26b" → manifests/registry.ollama.ai/library/gemma4/26b、
/// "hf.co/a/b:Q4" → manifests/hf.co/a/b/Q4、"user/m" → manifests/registry.ollama.ai/user/m/latest
pub fn manifest_path(models_dir: &Path, name: &str) -> PathBuf {
    let (repo, tag) = match name.rsplit_once(':') {
        Some((r, t)) if !t.contains('/') => (r, t),
        _ => (name, OLLAMA_DEFAULT_TAG),
    };
    let parts: Vec<&str> = repo.split('/').collect();
    let mut p = models_dir.join("manifests");
    // Ollama と同じ規則: 1 つなら公式の library、2 つなら 名前空間/モデル、3 つ以上なら先頭がホスト（hf.co など）
    match parts.len() {
        1 => p = p.join(OLLAMA_REGISTRY).join(OLLAMA_LIBRARY).join(parts[0]),
        2 => {
            p.push(OLLAMA_REGISTRY);
            parts.iter().for_each(|s| p.push(s));
        }
        _ => parts.iter().for_each(|s| p.push(s)),
    }
    p.join(tag)
}

/// モデル（Ollama の名前か .gguf のパス）を GGUF のパスにする
pub fn resolve_gguf(model: &str) -> Result<PathBuf> {
    let model = model.trim();
    if model.to_ascii_lowercase().ends_with(".gguf") {
        let p = Path::new(model);
        if !p.is_file() {
            bail!("GGUF が無い: {model}");
        }
        return Ok(p.to_path_buf());
    }
    resolve_gguf_in(&ollama_models_dir()?, model)
}

/// Ollama のモデルの置き場所 dir から、名前 model の GGUF を引く
pub fn resolve_gguf_in(dir: &Path, model: &str) -> Result<PathBuf> {
    let mp = manifest_path(dir, model);
    let text = std::fs::read_to_string(&mp)
        .with_context(|| format!("{model} のマニフェストが無い（{}）。ollama pull {model} を確かめる", mp.display()))?;
    let v: serde_json::Value = serde_json::from_str(&text).with_context(|| format!("{} を解釈できない", mp.display()))?;
    let digest = v["layers"]
        .as_array()
        .and_then(|ls| ls.iter().find(|l| l["mediaType"] == MODEL_LAYER))
        .and_then(|l| l["digest"].as_str())
        .ok_or_else(|| anyhow!("{model} のマニフェストにモデルの層が無い（{}）", mp.display()))?;
    let blob = dir.join("blobs").join(digest.replace(':', "-"));
    if !blob.is_file() {
        bail!("{model} の GGUF が無い（{}）", blob.display());
    }
    Ok(blob)
}

/// llama-server の引数
pub fn server_args(s: &LlamaServerSettings, gguf: &Path) -> Vec<String> {
    let mut a: Vec<String> = [
        "-m",
        &gguf.to_string_lossy(),
        "--port",
        &s.port.to_string(),
        "-c",
        &(s.ctx * s.slots()).to_string(),
        "-ngl",
        GPU_LAYERS,
        "-t",
        &s.threads.to_string(),
        "--jinja",
        "--load-mode",
        LOAD_MODE,
    ]
    .iter()
    .map(|x| x.to_string())
    .collect();
    match s.cpu_moe_layers {
        Some(n) => a.extend(["--n-cpu-moe".into(), n.to_string()]),
        None => a.push("--cpu-moe".into()),
    }
    if s.single_slot || s.memory_slot {
        a.extend(["-np".into(), s.slots().to_string()]);
    }
    a
}

/// 起動した（か、使い回す）llama-server。drop で、自分で起動したものだけ止める
pub struct LlamaServer {
    pub settings: LlamaServerSettings,
    pub client: LlamaClient,
    child: Option<Child>,
    /// 持っている間だけ llama-server が生きる（閉じると OS が止める）
    _job: Option<job::Job>,
}

impl LlamaServerSettings {
    /// 枠の数
    pub fn slots(&self) -> usize {
        if self.memory_slot { 2 } else { 1 }
    }
}

impl LlamaServer {
    /// 動いていればそれを使い、無ければ起動する（待たない。wait_ready で待つ）
    pub fn start(settings: LlamaServerSettings) -> Result<Self> {
        let client = LlamaClient::new(&settings.base_url())?;
        match client.health() {
            Ok(Health::Ready | Health::Loading) => {
                tracing::info!("llama-server: ポート {} で動いているものを使う", settings.port);
                if settings.single_slot {
                    tracing::warn!("llama-server: 動いているものを使うので -np 1 が効いているかは分からない（先読みを使うなら一度止めてから始める）");
                }
                return Ok(Self { settings, client, child: None, _job: None });
            }
            Ok(Health::Other(s)) => {
                bail!("ポート {} を llama-server でないものが使っている（/health が {s}）。設定でポートを変える", settings.port)
            }
            // つながらない: 動いていないので起動する
            Err(_) => {}
        }
        let exe = settings.exe_path()?;
        if !exe.is_file() {
            bail!("llama-server が見つからない（{}）。設定で場所を指定できる", exe.display());
        }
        let gguf = resolve_gguf(&settings.model)?;
        let cuda = settings.cuda_path(&exe);
        if !cuda.join(GGML_CUDA_DLL).is_file() {
            tracing::warn!("{} が無い。llama-server が GPU を見つけず、CPU だけで動くかもしれない", cuda.join(GGML_CUDA_DLL).display());
        }
        let lib = exe.parent().unwrap_or(Path::new("."));
        let path = std::env::join_paths(
            [cuda.clone(), lib.to_path_buf()].into_iter().chain(std::env::var_os("PATH").map(|p| std::env::split_paths(&p).collect::<Vec<_>>()).unwrap_or_default()),
        )?;
        let (out, err) = match &settings.log_path {
            Some(p) => {
                if let Some(d) = p.parent() {
                    std::fs::create_dir_all(d)?;
                }
                // 前回の内容（落ちた理由など）を消さないよう、後ろに書き足す
                let f = std::fs::OpenOptions::new()
                    .create(true)
                    .append(true)
                    .open(p)
                    .with_context(|| format!("llama-server のログを開けない（{}）", p.display()))?;
                (Stdio::from(f.try_clone()?), Stdio::from(f))
            }
            None => (Stdio::null(), Stdio::null()),
        };
        let mut cmd = Command::new(&exe);
        cmd.args(server_args(&settings, &gguf))
            .env("PATH", path)
            .env("GGML_BACKEND_PATH", cuda.join(GGML_CUDA_DLL))
            .stdin(Stdio::null())
            .stdout(out)
            .stderr(err);
        // コンソールの無いアプリ（画面）から起動すると、llama-server のコンソールの窓が開くので開かせない
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            cmd.creation_flags(CREATE_NO_WINDOW);
        }
        let child = cmd.spawn().with_context(|| format!("llama-server を起動できない（{}）", exe.display()))?;
        tracing::info!("llama-server を起動した（{}・ポート {}・pid {}）", settings.model, settings.port, child.id());
        // このプロセスが Ctrl+C や異常終了で落ちても、OS が llama-server を一緒に止める（GPU とポートを握ったまま残さない）
        let job = match job::Job::kill_on_close().and_then(|j| j.assign(&child).map(|_| j)) {
            Ok(j) => Some(j),
            Err(e) => {
                tracing::warn!("llama-server を Job Object に入れられない（このプロセスが落ちると残る）: {e:#}");
                None
            }
        };
        Ok(Self { settings, client, child: Some(child), _job: job })
    }

    /// 自分で起動したか（使い回しなら false）
    pub fn owned(&self) -> bool {
        self.child.is_some()
    }

    /// 答えられるようになるまで待ち、待った時間を返す。途中で終わった・待ちきれないならエラー
    pub fn wait_ready(&mut self, timeout: Duration) -> Result<Duration> {
        let never = AtomicBool::new(false);
        Ok(self.wait_ready_unless(timeout, &never)?.unwrap_or_default())
    }

    /// wait_ready と同じだが、stop が立ったら待つのをやめて None を返す（画面の「停止」・窓を閉じたとき）
    pub fn wait_ready_unless(&mut self, timeout: Duration, stop: &AtomicBool) -> Result<Option<Duration>> {
        let t = Instant::now();
        loop {
            if stop.load(Ordering::Relaxed) {
                return Ok(None);
            }
            if let Some(c) = self.child.as_mut()
                && let Some(status) = c.try_wait()?
            {
                self.child = None;
                bail!("llama-server が終わった（{status}）{}", self.log_hint());
            }
            match self.client.health() {
                Ok(Health::Ready) => return Ok(Some(t.elapsed())),
                Ok(Health::Loading) => {}
                Ok(Health::Other(s)) => tracing::debug!("llama-server の /health が {s}"),
                // 起動直後はまだつながらない
                Err(e) => tracing::debug!("llama-server にまだつながらない: {e}"),
            }
            if t.elapsed() >= timeout {
                bail!("llama-server が {} 秒たっても準備できない{}", timeout.as_secs(), self.log_hint());
            }
            std::thread::sleep(HEALTH_POLL);
        }
    }

    fn log_hint(&self) -> String {
        self.settings.log_path.as_ref().map(|p| format!("（ログ {}）", p.display())).unwrap_or_default()
    }

    /// 自分で起動したものだけ止める
    /// このプロセスが起動したか（動いていたものを使い回したなら false。そのときは枠の数などの設定が効いているか分からない）
    pub fn started_here(&self) -> bool {
        self.child.is_some()
    }

    pub fn stop(&mut self) {
        if let Some(mut c) = self.child.take() {
            if let Err(e) = c.kill() {
                tracing::warn!("llama-server を止められない: {e}");
            }
            if let Err(e) = c.wait() {
                tracing::warn!("llama-server の終わりを待てない: {e}");
            }
            tracing::info!("llama-server を止めた（ポート {}）", self.settings.port);
        }
    }
}

/// 子プロセスを、このプロセスが終わると止まる Job Object に入れる（Windows だけ。ほかでは何もしない）
mod job {
    use anyhow::Result;
    use std::process::Child;

    #[cfg(windows)]
    pub struct Job(windows_sys::Win32::Foundation::HANDLE);

    // SAFETY: HANDLE はカーネルのオブジェクトの番号で、どのスレッドから閉じてもよい
    #[cfg(windows)]
    unsafe impl Send for Job {}
    #[cfg(windows)]
    unsafe impl Sync for Job {}

    #[cfg(windows)]
    impl Job {
        pub fn kill_on_close() -> Result<Self> {
            use windows_sys::Win32::System::JobObjects::{
                CreateJobObjectW, JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE, JOBOBJECT_EXTENDED_LIMIT_INFORMATION,
                JobObjectExtendedLimitInformation, SetInformationJobObject,
            };
            // SAFETY: 名前も属性も無しで作る。失敗は null で返る
            let h = unsafe { CreateJobObjectW(std::ptr::null(), std::ptr::null()) };
            if h.is_null() {
                return Err(std::io::Error::last_os_error().into());
            }
            let job = Self(h);
            // SAFETY: すべて 0 の構造体は有効な既定値
            let mut info: JOBOBJECT_EXTENDED_LIMIT_INFORMATION = unsafe { std::mem::zeroed() };
            info.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
            // SAFETY: info は渡した大きさのとおりの構造体
            let ok = unsafe {
                SetInformationJobObject(
                    job.0,
                    JobObjectExtendedLimitInformation,
                    (&info as *const JOBOBJECT_EXTENDED_LIMIT_INFORMATION).cast(),
                    std::mem::size_of::<JOBOBJECT_EXTENDED_LIMIT_INFORMATION>() as u32,
                )
            };
            if ok == 0 {
                return Err(std::io::Error::last_os_error().into());
            }
            Ok(job)
        }

        pub fn assign(&self, child: &Child) -> Result<()> {
            use std::os::windows::io::AsRawHandle;
            use windows_sys::Win32::System::JobObjects::AssignProcessToJobObject;
            // SAFETY: child のハンドルは child が生きている間有効
            let ok = unsafe { AssignProcessToJobObject(self.0, child.as_raw_handle()) };
            if ok == 0 {
                return Err(std::io::Error::last_os_error().into());
            }
            Ok(())
        }
    }

    #[cfg(windows)]
    impl Drop for Job {
        fn drop(&mut self) {
            // SAFETY: kill_on_close で作ったハンドルを 1 回だけ閉じる
            if unsafe { windows_sys::Win32::Foundation::CloseHandle(self.0) } == 0 {
                tracing::warn!("Job Object を閉じられない: {}", std::io::Error::last_os_error());
            }
        }
    }

    #[cfg(not(windows))]
    pub struct Job;

    #[cfg(not(windows))]
    impl Job {
        pub fn kill_on_close() -> Result<Self> {
            Ok(Self)
        }
        pub fn assign(&self, _child: &Child) -> Result<()> {
            Ok(())
        }
    }
}

impl Drop for LlamaServer {
    fn drop(&mut self) {
        self.stop();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn manifest_paths_follow_ollama_layout() {
        let d = Path::new("M");
        let p = |n: &str| manifest_path(d, n).to_string_lossy().replace('\\', "/");
        assert_eq!(p("gemma4:26b-a4b-it-qat"), "M/manifests/registry.ollama.ai/library/gemma4/26b-a4b-it-qat");
        assert_eq!(p("qwen2.5:3b"), "M/manifests/registry.ollama.ai/library/qwen2.5/3b");
        assert_eq!(p("gemma3"), "M/manifests/registry.ollama.ai/library/gemma3/latest");
        assert_eq!(p("hf.co/Aratako/NemoAurora-RP-12B-GGUF:Q4_K_M"), "M/manifests/hf.co/Aratako/NemoAurora-RP-12B-GGUF/Q4_K_M");
        assert_eq!(p("user/model:v1"), "M/manifests/registry.ollama.ai/user/model/v1");
        assert_eq!(p("my.user/model"), "M/manifests/registry.ollama.ai/my.user/model/latest");
    }

    #[test]
    fn resolves_the_model_layer_from_a_manifest() -> Result<()> {
        let dir = std::env::temp_dir().join(format!("koewa-llama-test-{}", std::process::id()));
        let mp = manifest_path(&dir, "gemma4:x");
        std::fs::create_dir_all(mp.parent().unwrap())?;
        std::fs::create_dir_all(dir.join("blobs"))?;
        std::fs::write(
            &mp,
            r#"{"layers":[{"mediaType":"application/vnd.ollama.image.projector","digest":"sha256:aa"},{"mediaType":"application/vnd.ollama.image.model","digest":"sha256:bb"}]}"#,
        )?;
        std::fs::write(dir.join("blobs").join("sha256-bb"), b"gguf")?;
        let got = resolve_gguf_in(&dir, "gemma4:x");
        let missing = resolve_gguf_in(&dir, "gemma4:none");
        std::fs::remove_dir_all(&dir)?;
        assert_eq!(got?, dir.join("blobs").join("sha256-bb"));
        assert!(missing.unwrap_err().to_string().contains("ollama pull"));
        Ok(())
    }

    #[test]
    fn args_use_cpu_moe_and_single_slot() {
        let a = server_args(&LlamaServerSettings::default(), Path::new("x.gguf"));
        let s = a.join(" ");
        assert!(s.contains("--cpu-moe") && s.contains("--load-mode none") && s.ends_with("-np 1") && s.contains("--port 8092"), "{s}");
        let a = server_args(&LlamaServerSettings { single_slot: false, ..LlamaServerSettings::default() }, Path::new("x.gguf"));
        assert!(!a.contains(&"-np".to_string()));
        let a = server_args(&LlamaServerSettings { memory_slot: true, ..LlamaServerSettings::default() }, Path::new("x.gguf")).join(" ");
        assert!(a.ends_with("-np 2") && a.contains(&format!("-c {}", DEFAULT_CTX * 2)), "{a}");
        let a = server_args(&LlamaServerSettings { cpu_moe_layers: Some(24), ..LlamaServerSettings::default() }, Path::new("x.gguf")).join(" ");
        assert!(a.contains("--n-cpu-moe 24") && !a.contains("--cpu-moe "), "{a}");
    }
}
