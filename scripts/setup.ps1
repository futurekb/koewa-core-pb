# koewa-core をゼロから動かせる状態にするセットアップ（Windows 用）。
#
# 使い方（リポジトリのルートで）:
#   powershell -ExecutionPolicy Bypass -File scripts\setup.ps1
#   powershell -ExecutionPolicy Bypass -File scripts\setup.ps1 -VoiceWav C:\path\to\myvoice.wav
#
# やること:
#   1. 前提ツール（Rust / Python / Ollama / CUDA / cuDNN）の確認
#   2. モデルのダウンロード（models/ 以下。済んでいるものは飛ばす。再開可能）
#   3. DACVAE の weights.pth を safetensors に変換（tools/convert_dacvae.py）
#   4. 声ファイルの作成（-VoiceWav が無ければ Irodori-TTS のサンプル参照音声で試作用の声を作る）
#   5. koewa.toml の作成（既にあれば上書きしない。-Force で上書き）
#   6. LLM モデルの取得（ollama pull。-SkipLlm で飛ばす）
#   7. GUI のビルド（cuDNN があれば dist/ に DLL 込みでまとめる。-SkipBuild で飛ばす）
#   8. 動作確認（TTS で1文合成＋サンプル音声の文字起こし。-SkipSmokeTest で飛ばす）
#
# オプション:
#   -WithMemory     記憶のベクトル化モデル（ruri-v3-30m）も入れて retrieval = "vector" にする
#   -WithVoiceprint 声紋モデル（Wespeaker）も入れる
#   -LlmModel 名前  LLM モデル（既定 gemma4:26b-a4b-it-qat。約15.6GB、RAM 32GB 以上を推奨）
#   -CheckOnly      何もダウンロードせず、前提とファイルの状態だけ出す
[CmdletBinding()]
param(
    [string]$VoiceWav,
    [string]$LlmModel = "gemma4:26b-a4b-it-qat",
    [switch]$SkipLlm,
    [switch]$SkipBuild,
    [switch]$SkipSmokeTest,
    [switch]$WithMemory,
    [switch]$WithVoiceprint,
    [switch]$Force,
    [switch]$CheckOnly
)
$ErrorActionPreference = "Stop"
$Repo = Split-Path -Parent $PSScriptRoot
Set-Location $Repo

function Say([string]$msg) { Write-Host "`n== $msg" -ForegroundColor Cyan }
function Warn([string]$msg) { Write-Host "注意: $msg" -ForegroundColor Yellow }
function Have([string]$cmd) { return [bool](Get-Command $cmd -ErrorAction SilentlyContinue) }

# ---- ダウンロードするもの（リビジョンとサイズ・SHA256 を固定） ----
# URL は https://huggingface.co/<repo>/resolve/<rev>/<file>
$Downloads = @(
    @{ Repo = "Aratako/Irodori-TTS-500M-v3"; Rev = "236c1e56591279fc24e3c1bf6609fc06e48dde28"; File = "model.safetensors"; Dest = "models\irodori-tts-500m-v3\model.safetensors"; Size = 2048269748; Sha256 = "c4b8e7e982697664f829b7fb6bea307a25bd7ee013ad0d6114efc3e326acbd54" },
    @{ Repo = "Aratako/Semantic-DACVAE-Japanese-32dim"; Rev = "2ad9673b0a5e8c81a387e50fe5a83b5d9af97444"; File = "weights.pth"; Dest = "models\dacvae\weights.pth"; Size = 429620065; Sha256 = "db120339c5ee7eca1912cdf29bc612b947a0808e69c3cebfb4936b45a762c1d5" },
    @{ Repo = "openai/whisper-large-v3-turbo"; Rev = "41f01f3fe87f28c78e2fbf8b568835947dd65ed9"; File = "model.safetensors"; Dest = "models\whisper-large-v3-turbo\model.safetensors"; Size = 1617824864; Sha256 = "542566a422ae4f3fd23f1ba11add198fca01bbf82e66e6a2857b3f608b1eb9d1" },
    @{ Repo = "openai/whisper-large-v3-turbo"; Rev = "41f01f3fe87f28c78e2fbf8b568835947dd65ed9"; File = "config.json"; Dest = "models\whisper-large-v3-turbo\config.json"; Size = 1256; Sha256 = "" },
    @{ Repo = "openai/whisper-large-v3-turbo"; Rev = "41f01f3fe87f28c78e2fbf8b568835947dd65ed9"; File = "tokenizer.json"; Dest = "models\whisper-large-v3-turbo\tokenizer.json"; Size = 2710337; Sha256 = "" },
    @{ Repo = "llm-jp/llm-jp-3-150m"; Rev = "b112feef602fff752e4dac4c30af6a2c2fa41c7a"; File = "tokenizer.json"; Dest = "models\llm-jp-3-150m\tokenizer.json"; Size = 6416433; Sha256 = "" },
    @{ Repo = "llm-jp/llm-jp-3-150m"; Rev = "b112feef602fff752e4dac4c30af6a2c2fa41c7a"; File = "tokenizer_config.json"; Dest = "models\llm-jp-3-150m\tokenizer_config.json"; Size = 494; Sha256 = "" }
)
if (-not $VoiceWav) {
    # 試作用の声の元にする、Irodori-TTS 公式のサンプル参照音声（モノラル16bit・48kHz）
    $Downloads += @{ Repo = "Aratako/Irodori-TTS-500M-v3"; Rev = "236c1e56591279fc24e3c1bf6609fc06e48dde28"; File = "samples/clone_ref1.wav"; Dest = "models\sample_ref.wav"; Size = 729644; Sha256 = "99f6bedd737df9c5f7c831d8e471eaeaa59360efe771b33b0c45bfe5d47f6ac1" }
}
if ($WithMemory) {
    $Downloads += @(
        @{ Repo = "cl-nagoya/ruri-v3-30m"; Rev = "24899e5de370b56d179604a007c0d727bf144504"; File = "model.safetensors"; Dest = "models\ruri-v3-30m\model.safetensors"; Size = 146828152; Sha256 = "e94155e342cbfc33280c345c6e2912905fb5de6e1a3adeb938f395aafd2f8832" },
        @{ Repo = "cl-nagoya/ruri-v3-30m"; Rev = "24899e5de370b56d179604a007c0d727bf144504"; File = "config.json"; Dest = "models\ruri-v3-30m\config.json"; Size = 1323; Sha256 = "" },
        @{ Repo = "cl-nagoya/ruri-v3-30m"; Rev = "24899e5de370b56d179604a007c0d727bf144504"; File = "tokenizer.json"; Dest = "models\ruri-v3-30m\tokenizer.json"; Size = 6724873; Sha256 = "" }
    )
}
if ($WithVoiceprint) {
    $Downloads += @{ Repo = "Wespeaker/wespeaker-voxceleb-resnet34-LM"; Rev = "f0c48c298fd835726c27956a5d617bad7115627e"; File = "voxceleb_resnet34_LM.onnx"; Dest = "models\wespeaker\voxceleb_resnet34_LM.onnx"; Size = 26530309; Sha256 = "7bb2f06e9df17cdf1ef14ee8a15ab08ed28e8d0ef5054ee135741560df2ec068" }
}

function Test-Downloaded($d) {
    if (-not (Test-Path $d.Dest)) { return $false }
    return (Get-Item $d.Dest).Length -eq $d.Size
}

function Get-ModelFile($d) {
    if (Test-Downloaded $d) {
        Write-Host "済み: $($d.Dest)"
        return
    }
    $dir = Split-Path -Parent $d.Dest
    if ($dir) { New-Item -ItemType Directory -Force $dir | Out-Null }
    $url = "https://huggingface.co/$($d.Repo)/resolve/$($d.Rev)/$($d.File)"
    $part = "$($d.Dest).part"
    if ((Test-Path $part) -and (Get-Item $part).Length -gt $d.Size) { Remove-Item $part -Force }
    Write-Host "ダウンロード: $($d.Repo)/$($d.File) ($([math]::Round($d.Size / 1MB)) MB)"
    & curl.exe -L --fail --retry 3 -C - -o $part $url
    if ($LASTEXITCODE -ne 0) { throw "ダウンロードに失敗した: $url（もう一度実行すると続きから再開する）" }
    if ((Get-Item $part).Length -ne $d.Size) {
        throw "$($d.Dest) のサイズが合わない（$((Get-Item $part).Length) / $($d.Size) バイト）。$part を消して再実行する"
    }
    if ($d.Sha256) {
        $hash = (Get-FileHash $part -Algorithm SHA256).Hash.ToLowerInvariant()
        if ($hash -ne $d.Sha256) {
            Remove-Item $part -Force
            throw "$($d.Dest) の SHA256 が合わない（壊れているか、配布元が変わった）"
        }
    }
    Move-Item $part $d.Dest -Force
}

# ---- 前提の確認 ----
Say "前提ツールの確認"
$missingTools = @()
if (Have "cargo") { Write-Host "Rust: $(rustc --version)" } else { $missingTools += "Rust（https://rustup.rs から stable を入れる）" }
$PythonExe = $null; $PythonArgs = @()
if (Have "py") { $PythonExe = "py"; $PythonArgs = @("-3") } elseif (Have "python") { $PythonExe = "python" }
if ($PythonExe) { Write-Host "Python: $(& $PythonExe @PythonArgs --version 2>&1)" } else { $missingTools += "Python 3.10 以上（https://www.python.org/downloads/ 。DACVAE の変換に使う）" }
if (-not $SkipLlm) {
    if (Have "ollama") { Write-Host "Ollama: あり" } else { $missingTools += "Ollama（https://ollama.com/download 。llama-server と LLM モデルに使う）" }
}
if (Have "nvidia-smi") {
    $gpu = (& nvidia-smi --query-gpu=name,memory.total,compute_cap --format=csv,noheader) -join "; "
    Write-Host "GPU: $gpu"
} else {
    Warn "nvidia-smi が無い。NVIDIA GPU とドライバが要る（会話は GPU 前提。CPU では実用速度にならない）"
}
$vswhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
if (Test-Path $vswhere) { Write-Host "Visual Studio: あり" } else { $missingTools += "Visual Studio の C++ ビルドツール（https://visualstudio.microsoft.com/ja/downloads/ の Build Tools で「C++ によるデスクトップ開発」）" }

$CudaPath = $env:CUDA_PATH
if (-not $CudaPath -or -not (Test-Path "$CudaPath\bin\nvcc.exe")) {
    $CudaPath = Get-ChildItem "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA" -Directory -Filter "v12*" -ErrorAction SilentlyContinue |
        Sort-Object Name -Descending | Select-Object -First 1 -ExpandProperty FullName
}
if ($CudaPath -and (Test-Path "$CudaPath\bin\nvcc.exe")) {
    Write-Host "CUDA: $CudaPath"
} else {
    $missingTools += "CUDA ツールキット 12.x（https://developer.nvidia.com/cuda-downloads 。13 系ではビルドできない）"
    $CudaPath = $null
}
$CudnnPath = $env:CUDNN_PATH
if (-not $CudnnPath -or -not (Get-ChildItem "$CudnnPath\bin" -Recurse -Filter "cudnn64_9.dll" -ErrorAction SilentlyContinue)) {
    $dll = Get-ChildItem "C:\Program Files\NVIDIA\CUDNN" -Recurse -Filter "cudnn64_9.dll" -ErrorAction SilentlyContinue |
        Where-Object { $_.FullName -match "12" } | Select-Object -First 1
    # DLL の場所から上へたどり、include\cudnn.h のあるフォルダを cuDNN の根とする
    # （配置が bin\12.x\x64 と bin\x64 の両方あるため）
    $CudnnPath = $null
    if ($dll) {
        $dir = $dll.Directory
        for ($i = 0; $i -lt 5 -and $dir; $i++) {
            if (Test-Path "$($dir.FullName)\include\cudnn.h") { $CudnnPath = $dir.FullName; break }
            $dir = $dir.Parent
        }
    }
}
if ($CudnnPath) {
    Write-Host "cuDNN: $CudnnPath"
} else {
    Warn "cuDNN 9（CUDA 12 版）が見つからない。無くても --features cuda で動くが、TTS が少し遅くなる（https://developer.nvidia.com/cudnn ）"
}
$freeGb = [math]::Round((Get-PSDrive -Name (Split-Path -Qualifier $Repo).TrimEnd(':')).Free / 1GB)
Write-Host "空き容量: 約 $freeGb GB（モデル合計 約4.3GB + LLM 約15.6GB + ビルド）"
if ($freeGb -lt 25 -and -not $SkipLlm) { Warn "空きが 25GB 未満。LLM を小さいモデルにするか、-SkipLlm で後回しにできる" }

if ($CheckOnly) {
    Say "ファイルの状態（-CheckOnly なので何もしない）"
    foreach ($d in $Downloads) {
        $state = if (Test-Downloaded $d) { "済み" } else { "未取得" }
        Write-Host "$state`: $($d.Dest)"
    }
    foreach ($p in @("models\dacvae_decoder.safetensors", "models\dacvae_encoder.safetensors", "koewa.toml")) {
        Write-Host "$(if (Test-Path $p) { '済み' } else { '未作成' }): $p"
    }
    if ($missingTools) { Warn ("足りないもの:`n  - " + ($missingTools -join "`n  - ")) }
    return
}
if ($missingTools) {
    throw ("先にこれを入れてから再実行する:`n  - " + ($missingTools -join "`n  - "))
}

# ---- モデルのダウンロード ----
Say "モデルのダウンロード"
foreach ($d in $Downloads) { Get-ModelFile $d }

# ---- DACVAE の変換とアイコン（Python の venv を使う） ----
$needConvert = -not (Test-Path "models\dacvae_decoder.safetensors") -or -not (Test-Path "models\dacvae_encoder.safetensors") -or $Force
$needIcon = -not (Test-Path "app\assets\koewa.ico")
if ($needConvert -or $needIcon) {
    Say "Python 環境の準備（.venv-setup）"
    if (-not (Test-Path ".venv-setup\Scripts\python.exe")) {
        & $PythonExe @PythonArgs -m venv .venv-setup
        if ($LASTEXITCODE -ne 0) { throw "venv を作れない" }
    }
    $venvPy = ".venv-setup\Scripts\python.exe"
    & $venvPy -m pip install -q --upgrade pip
    if ($needConvert) {
        # torch は CPU 版（変換だけなので GPU 版は要らない）
        & $venvPy -m pip install -q --index-url https://download.pytorch.org/whl/cpu torch
        if ($LASTEXITCODE -ne 0) { throw "torch（CPU 版）のインストールに失敗した" }
        & $venvPy -m pip install -q safetensors numpy
        if ($LASTEXITCODE -ne 0) { throw "safetensors のインストールに失敗した" }
        Say "DACVAE の変換（weights.pth → safetensors）"
        & $venvPy tools\convert_dacvae.py models\dacvae\weights.pth models
        if ($LASTEXITCODE -ne 0) { throw "DACVAE の変換に失敗した" }
    }
    if ($needIcon) {
        & $venvPy -m pip install -q pillow
        if ($LASTEXITCODE -eq 0) {
            & $venvPy tools\make_icon.py
            if ($LASTEXITCODE -ne 0) { Warn "アイコンを作れなかった（既定のアイコンで続ける）" }
        } else {
            Warn "Pillow を入れられなかった（既定のアイコンで続ける）"
        }
    }
} else {
    Write-Host "DACVAE 変換済み・アイコンあり"
}

# ---- 声ファイル ----
$voiceName = if ($VoiceWav) { "myvoice" } else { "sample" }
$voicePath = "voices\$voiceName.speaker.safetensors"
if ((Test-Path $voicePath) -and -not $Force) {
    Write-Host "声ファイル済み: $voicePath"
} else {
    $refWav = if ($VoiceWav) { $VoiceWav } else { "models\sample_ref.wav" }
    if (-not (Test-Path $refWav)) { throw "参照音声が無い: $refWav" }
    if ($VoiceWav) {
        Write-Host "参照音声はモノラル16bit PCMのWAV、5〜30秒が目安。本人の同意がある声だけを使うこと。"
    } else {
        Warn "試作用に Irodori-TTS 公式サンプルの声で作る。自分の声に変えるには -VoiceWav で参照音声（モノラル16bit WAV）を渡して再実行する"
    }
    Say "声ファイルの作成（$voicePath）"
    New-Item -ItemType Directory -Force voices | Out-Null
    if (Test-Path $voicePath) { Remove-Item $voicePath -Force }
    cargo run --release --example make_voice -- models\irodori-tts-500m-v3\model.safetensors models\dacvae_encoder.safetensors $refWav $voicePath
    if ($LASTEXITCODE -ne 0) { throw "声ファイルの作成に失敗した（参照音声がモノラル16bit PCMのWAVか確かめる）" }
}

# ---- koewa.toml ----
function New-ConfigText([string]$prefix) {
    $lines = @(
        "# scripts/setup.ps1 が作った設定。相対パスはこのファイルのあるフォルダ基準。",
        "# 項目の意味と既定値は koewa.example.toml を参照。",
        "",
        "[models]",
        "whisper_dir = `"${prefix}models/whisper-large-v3-turbo`"",
        "tts_model = `"${prefix}models/irodori-tts-500m-v3/model.safetensors`"",
        "tts_decoder = `"${prefix}models/dacvae_decoder.safetensors`"",
        "tts_tokenizer_dir = `"${prefix}models/llm-jp-3-150m`"",
        "voice = `"${prefix}voices/$voiceName.speaker.safetensors`""
    )
    if ($WithMemory) { $lines += "embedding_dir = `"${prefix}models/ruri-v3-30m`"" }
    if ($WithVoiceprint) { $lines += "speaker_model = `"${prefix}models/wespeaker/voxceleb_resnet34_LM.onnx`"" }
    $lines += @(
        "",
        "[llm]",
        "backend = `"llama`"",
        "model = `"$LlmModel`"",
        "# cpu_moe_layers = 24   # VRAM 12GB で速くするなら（既定は全部CPUでVRAM約2.5GB、24で約5.1GB）",
        "",
        "[profile]",
        "# ai_name = `"ひより`"   # 名前・口調などを変えるならここ（koewa.example.toml 参照）"
    )
    if ($WithMemory) { $lines += @("", "[memory]", "retrieval = `"vector`"") }
    return ($lines -join "`n") + "`n"
}
if ((Test-Path "koewa.toml") -and -not $Force) {
    Write-Host "koewa.toml は既にあるのでそのまま使う（作り直すなら -Force）"
} else {
    Say "koewa.toml の作成"
    [System.IO.File]::WriteAllText("$Repo\koewa.toml", (New-ConfigText ""), (New-Object System.Text.UTF8Encoding($false)))
    Write-Host "koewa.toml を作った"
}

# ---- LLM モデル ----
if (-not $SkipLlm) {
    Say "LLM モデルの取得（ollama pull $LlmModel）"
    ollama pull $LlmModel
    if ($LASTEXITCODE -ne 0) { throw "ollama pull に失敗した（Ollama が起動しているか確かめる）" }
}

# ---- ビルド ----
$feature = if ($CudnnPath) { "cudnn" } else { "cuda" }
if (-not $SkipBuild) {
    if ($CudaPath) { $env:CUDA_PATH = $CudaPath }
    if ($CudnnPath) { $env:CUDNN_PATH = $CudnnPath; $env:CUDNN_LIB = $CudnnPath }
    $env:NVCC_APPEND_FLAGS = "-allow-unsupported-compiler -Xcompiler=/MD"
    if (Have "nvidia-smi") {
        $cap = (& nvidia-smi --query-gpu=compute_cap --format=csv,noheader | Select-Object -First 1).Trim() -replace '\.', ''
        if ($cap) { $env:CUDA_COMPUTE_CAP = $cap; Write-Host "CUDA_COMPUTE_CAP=$cap" }
    }
    Say "動作確認用の例のビルド（--features $feature）"
    cargo build --release --features $feature --example synth_text --example transcribe --example talk
    if ($LASTEXITCODE -ne 0) { throw "ビルドに失敗した（CUDA 12.x と VS の C++ ビルドツールを確認）" }
    if ($CudnnPath) {
        Say "GUI のビルドと dist/ へのまとめ（scripts\build_release.ps1）"
        $releaseArgs = @()
        if ($CudaPath) { $releaseArgs += @("-CudaPath", $CudaPath) }
        if ($CudnnPath) { $releaseArgs += @("-CudnnPath", $CudnnPath) }
        if ($env:CUDA_COMPUTE_CAP) { $releaseArgs += @("-ComputeCap", $env:CUDA_COMPUTE_CAP) }
        & powershell -NoProfile -ExecutionPolicy Bypass -File scripts\build_release.ps1 @releaseArgs
        if ($LASTEXITCODE -ne 0) { throw "dist の作成に失敗した" }
        # dist/koewa.toml は1つ上の models/・voices/ を指す
        if (-not (Test-Path "dist\koewa.toml") -or $Force) {
            [System.IO.File]::WriteAllText("$Repo\dist\koewa.toml", (New-ConfigText "../"), (New-Object System.Text.UTF8Encoding($false)))
        }
    } else {
        Say "GUI のビルド（--features cuda）"
        cargo build --release -p koewa --features cuda
        if ($LASTEXITCODE -ne 0) { throw "GUI のビルドに失敗した" }
    }
}

# ---- 動作確認 ----
if (-not $SkipSmokeTest -and -not $SkipBuild) {
    Say "動作確認: TTS で1文合成"
    New-Item -ItemType Directory -Force outputs | Out-Null
    & "target\release\examples\synth_text.exe" --device cuda models\irodori-tts-500m-v3\model.safetensors models\dacvae_decoder.safetensors models\llm-jp-3-150m $voicePath "こんにちは、準備ができました。" outputs\setup-check.wav
    if ($LASTEXITCODE -ne 0) { throw "TTS の動作確認に失敗した" }
    Say "動作確認: 合成した音声を文字起こし"
    & "target\release\examples\transcribe.exe" --device cuda models\whisper-large-v3-turbo outputs\setup-check.wav
    if ($LASTEXITCODE -ne 0) { throw "文字起こしの動作確認に失敗した" }
}

Say "完了"
Write-Host @"
会話の画面（GUI）:
$(if ($CudnnPath -and -not $SkipBuild) { "  dist\koewa.exe を開く（設定は dist\koewa.toml、履歴は dist\data\）" } else { "  cargo run --release -p koewa --features $feature -- --config koewa.toml" })
会話（CLI）:
  cargo run --release --features $feature --example talk -- --config koewa.toml
LLM だけ先に確かめる:
  cargo run --release --example chat -- こんにちは
声を変える:
  powershell -ExecutionPolicy Bypass -File scripts\setup.ps1 -VoiceWav <参照音声.wav> -Force
"@
