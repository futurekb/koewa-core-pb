# koewa.exe（会話の画面）を GPU（CUDA + cuDNN）版でビルドし、動かすのに要るものを dist/ にまとめる。
# 使い方（リポジトリのどこからでも。相対パスの引数はリポジトリから）:
#   powershell -ExecutionPolicy Bypass -File scripts\build_release.ps1 [-CudaPath <CUDA 12>] [-CudnnPath <cuDNN 9>] [-ComputeCap 86] [-Dist dist] [-TargetDir target\cudnn] [-Restart]
# -Restart: 試しに入れ替えるとき用（scripts\update_dist.bat）。ビルドが通ってから dist の koewa.exe を閉じ、
#   前のログを koewa.log.<日時>-before-rebuild に残し、入れ替えたあと起動し直す。ビルドの間は開いたままでよい。
# 要るもの: Visual Studio の C++ ビルドツール、CUDA ツールキット 12.x（nvcc）、cuDNN 9（CUDA 12 版）。
# dist/ にできるもの: koewa.exe、CUDA と cuDNN の DLL、DirectML.dll（ONNX Runtime が読む）、koewa.example.toml、README.md（koewa.toml・data/ など利用者のファイルは残す）。
# 動かす PC に要るもの: NVIDIA のドライバと、llama-server（Ollama に入っているもの）。重みは koewa.toml にパスを書く。
[CmdletBinding()]
param(
    [string]$CudaPath = $(if ($env:CUDA_PATH) { $env:CUDA_PATH } else { "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.4" }),
    [string]$CudnnPath = $env:CUDNN_PATH,
    # RTX 3060 は 8.6
    [string]$ComputeCap = "86",
    [string]$Dist = "dist",
    [string]$TargetDir = "target\cudnn",
    [switch]$Restart
)
$ErrorActionPreference = "Stop"

# CUDA の DLL（candle が実行時に読み込む: cuBLAS・cuRAND・NVRTC）
$CudaDlls = @("cublas64_12.dll", "cublasLt64_12.dll", "curand64_10.dll", "cudart64_12.dll", "nvrtc64_120_0.dll", "nvrtc-builtins64_*.dll")
# cuDNN は cudnn64_9.dll が、使うときに残りの cudnn_*64_9.dll を読み込む（どれが要るかは処理で変わるので全部入れる）
$CudnnDlls = @("cudnn64_9.dll", "cudnn_*64_9.dll")
# ONNX Runtime（声紋。ort が静的にリンクする）が起動時に読み込む DirectML.dll。cargo が target の release に置く（シンボリックリンクのことがある）
$OrtDlls = @("DirectML.dll")
# 新しい MSVC を nvcc が知らないと止まるので、版の確認を外す
# -Xcompiler=/MD: nvcc は既定で静的な CRT（/MT）でビルドする。candle-kernels の libmoe.a が /MT だと、
# 動的な CRT（/MD）の onnxruntime.lib（声紋。ort）とリンクで食い違う（LNK2038）ので、Rust と同じ /MD にそろえる
$NvccFlags = "-allow-unsupported-compiler -Xcompiler=/MD"
# -Restart で koewa.exe が閉じるのを待つ秒数（閉じるときに llama-server も止めるので数秒かかる）
$CloseTimeoutSec = 20
# cuDNN を探す場所（-CudnnPath も CUDNN_PATH も無いとき）
$CudnnSearchRoot = "C:\Program Files\NVIDIA\CUDNN"

$Repo = Split-Path -Parent $PSScriptRoot
Set-Location $Repo

# cuDNN のフォルダの中で、CUDA 12 用の cudnn64_9.dll のあるフォルダ（新しい配置 bin\12.x\x64 と、古い配置 bin\x64・bin）
function Get-CudnnBin([string]$root) {
    $dirs = @()
    $dirs += Get-ChildItem "$root\bin" -Directory -Filter "12*" -ErrorAction SilentlyContinue | Sort-Object Name -Descending | ForEach-Object { "$($_.FullName)\x64"; $_.FullName }
    $dirs += @("$root\bin\x64", "$root\bin")
    foreach ($d in $dirs) {
        if (Test-Path "$d\cudnn64_9.dll") { return $d }
    }
    return $null
}

function Find-Cudnn {
    if ($CudnnPath) {
        if (-not (Get-CudnnBin $CudnnPath)) { throw "$CudnnPath に CUDA 12 用の cudnn64_9.dll が無い（bin\12.x\x64・bin\x64・bin を見た）" }
        return $CudnnPath
    }
    # cudnn.h のあるフォルダを根とみなす。版の新しい順に、CUDA 12 用の DLL があるものを選ぶ
    $roots = Get-ChildItem $CudnnSearchRoot -Recurse -Filter "cudnn.h" -ErrorAction SilentlyContinue |
        ForEach-Object { $_.Directory.Parent.FullName } | Select-Object -Unique | Sort-Object -Descending
    foreach ($r in $roots) {
        if ($r -notmatch "cuda1[13]" -and (Get-CudnnBin $r)) { return $r }
    }
    throw "CUDA 12 用の cuDNN 9 が $CudnnSearchRoot に見つからない。-CudnnPath に cuDNN のフォルダ（include・lib・bin のある所）を渡す"
}

# Visual Studio の C++ の環境（vcvars64.bat）をこの PowerShell に取り込む
function Import-VcVars {
    $vswhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
    if (-not (Test-Path $vswhere)) { throw "vswhere.exe が無い（Visual Studio の C++ ビルドツールを入れる）" }
    $vs = & $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
    if (-not $vs) { throw "C++ ビルドツールの入った Visual Studio が見つからない" }
    $vcvars = Join-Path $vs "VC\Auxiliary\Build\vcvars64.bat"
    # vcvars64.bat も vswhere を探すので、PATH に入れておく
    $env:PATH = "$(Split-Path -Parent $vswhere);$env:PATH"
    # バッチのメッセージ（stdout）だけ捨てる。エラー（stderr）は出す
    $lines = cmd /c "call `"$vcvars`" >nul && set"
    if ($LASTEXITCODE -ne 0) { throw "vcvars64.bat が失敗した（終了コード $LASTEXITCODE）: $vcvars" }
    foreach ($line in $lines) {
        if ($line -match "^([^=]+)=(.*)$") { [Environment]::SetEnvironmentVariable($Matches[1], $Matches[2], "Process") }
    }
    if (-not $env:VCINSTALLDIR) { throw "vcvars64.bat の環境を取り込めなかった: $vcvars" }
}

if (-not (Test-Path "$CudaPath\bin\nvcc.exe")) { throw "$CudaPath\bin\nvcc.exe が無い。-CudaPath に CUDA ツールキットのフォルダを渡す" }
if (-not (Test-Path "$CudaPath\bin\cudart64_12.dll")) { throw "$CudaPath は CUDA 12 ではない（cudart64_12.dll が無い）。-CudaPath に CUDA 12.x を渡す" }
$CudnnPath = Find-Cudnn
$CudnnBin = Get-CudnnBin $CudnnPath
Write-Host "CUDA: $CudaPath"
Write-Host "cuDNN: $CudnnPath（DLL: $CudnnBin）"

Import-VcVars
$env:CUDA_PATH = $CudaPath
$env:CUDNN_PATH = $CudnnPath
$env:CUDNN_LIB = $CudnnPath
$env:CUDA_COMPUTE_CAP = $ComputeCap
$env:NVCC_APPEND_FLAGS = $NvccFlags
$env:PATH = "$CudaPath\bin;$CudnnBin;$env:PATH"

# cargo は進み具合を stderr に書くので、ここだけは止めずに終了コードで見る
$ErrorActionPreference = "Continue"
cargo build --release -p koewa --features cudnn --target-dir $TargetDir
$code = $LASTEXITCODE
$ErrorActionPreference = "Stop"
if ($code -ne 0) { throw "ビルドに失敗した（終了コード $code）" }

# コピーするものを先に全部そろえる（足りなければ dist に触る前に止める）
function Resolve-Files([string]$from, [string[]]$patterns) {
    foreach ($p in $patterns) {
        $files = @(Get-ChildItem $from -Filter $p -File)
        if ($files.Count -eq 0) { throw "$from に $p が無い" }
        $files
    }
}
# シンボリックリンクなら指している本体（大きさと日時で同じか見るため）
function Resolve-Link([System.IO.FileInfo]$f) {
    if (-not $f.LinkType) { return $f }
    $t = @($f.Target)[0]
    # 相対のリンクは、リンクのあるフォルダから
    if (-not [System.IO.Path]::IsPathRooted($t)) { $t = Join-Path $f.DirectoryName $t }
    $real = Get-Item -LiteralPath $t
    # dist ではリンクの名前で置く（コピーと古い DLL の掃除は名前で見る）
    if ($real.Name -ne $f.Name) { throw "$($f.Name) のリンク先の名前が違う: $($real.FullName)" }
    $real
}
$exe = Get-Item "$TargetDir\release\koewa.exe"
$ortFiles = @(Resolve-Files "$TargetDir\release" $OrtDlls | ForEach-Object { Resolve-Link $_ })
$files = @($exe) + @(Get-Item "koewa.example.toml", "README.md") + @(Resolve-Files "$CudaPath\bin" $CudaDlls) + @(Resolve-Files $CudnnBin $CudnnDlls) + $ortFiles

# dist の koewa.exe が動いていれば閉じる（ウィンドウを閉じるのと同じ。選んだものの保存と llama-server の停止を待つ）
function Close-DistApp([string]$exePath) {
    $procs = @(Get-Process koewa -ErrorAction SilentlyContinue | Where-Object { $_.Path -eq $exePath })
    foreach ($p in $procs) {
        Write-Host "koewa.exe を閉じる（PID $($p.Id)）"
        # 強制終了すると koewa.exe が起こした llama-server が残る（GPU とポートを持ったまま）ので、先に子を控えておく
        $children = @(Get-CimInstance Win32_Process -Filter "ParentProcessId = $($p.Id)" -ErrorAction SilentlyContinue)
        [void]$p.CloseMainWindow()
        if (-not $p.WaitForExit($CloseTimeoutSec * 1000)) {
            Write-Warning "$CloseTimeoutSec 秒で閉じなかったので止める（PID $($p.Id)）"
            Stop-Process -Id $p.Id -Force
            $p.WaitForExit()
            foreach ($c in $children) {
                if (Get-Process -Id $c.ProcessId -ErrorAction SilentlyContinue) {
                    Write-Warning "残った子プロセスを止める: $($c.Name)（PID $($c.ProcessId)）"
                    Stop-Process -Id $c.ProcessId -Force -ErrorAction SilentlyContinue
                }
            }
        }
    }
}

# 起動のたびに koewa.log は作り直されるので、前のログを残す
function Save-PreviousLog([string]$dir) {
    $log = Join-Path $dir "koewa.log"
    if ((Test-Path $log) -and (Get-Item $log).Length -gt 0) {
        $kept = "$log.$(Get-Date -Format 'yyyyMMdd-HHmmss')-before-rebuild"
        Move-Item $log $kept
        Write-Host "前のログ: $(Split-Path -Leaf $kept)"
    }
}

# 大きさと更新日時が同じなら同じものとみなす（Copy-Item は更新日時を写すので、2 回目からは DLL を写さずに済む）
function Test-SameFile([System.IO.FileInfo]$src, [string]$dst) {
    if (-not (Test-Path $dst)) { return $false }
    $d = Get-Item $dst
    return $d.Length -eq $src.Length -and $d.LastWriteTimeUtc -eq $src.LastWriteTimeUtc
}

New-Item -ItemType Directory -Force $Dist | Out-Null
$distExe = Join-Path (Resolve-Path $Dist) "koewa.exe"
if ($Restart) {
    Close-DistApp $distExe
    Save-PreviousLog $Dist
}

# 上書きでコピーし、今回入れない古い DLL だけ消す（koewa.toml・koewa.ui.toml・data/ は残す）
$names = $files | ForEach-Object { $_.Name }
$copied = 0
foreach ($f in $files) {
    if (Test-SameFile $f (Join-Path $Dist $f.Name)) { continue }
    $copied++
    try {
        Copy-Item $f.FullName $Dist -Force
    } catch {
        # -Restart で閉じたあとなら、入れ替えが途中でも開き直しておく（閉じたままにしない）
        if ($Restart -and (Test-Path $distExe)) {
            Start-Process -FilePath $distExe -WorkingDirectory (Split-Path -Parent $distExe)
            Write-Warning "入れ替えの途中で失敗したので、dist の koewa.exe をそのまま起動した（古いものと新しいものが混ざっているかもしれない）"
        }
        throw "$($f.Name) を $Dist にコピーできない（koewa.exe が動いていれば閉じる）: $_"
    }
}
Get-ChildItem $Dist -Filter "*.dll" -File | Where-Object { $names -notcontains $_.Name } | ForEach-Object {
    Write-Host "古い DLL を消す: $($_.Name)"
    Remove-Item $_.FullName -Force
}

$size = (Get-ChildItem $Dist -File | Where-Object { $names -contains $_.Name } | Measure-Object Length -Sum).Sum / 1MB
Write-Host ("dist: {0}（{1:N0} MB）" -f (Resolve-Path $Dist), $size)
$files | Sort-Object Name | ForEach-Object { Write-Host ("  {0,-45} {1,8:N1} MB" -f $_.Name, ($_.Length / 1MB)) }
Write-Host "入れ替えたファイル: $copied 個（ほかは前と同じ）"
if ($Restart) {
    Start-Process -FilePath $distExe -WorkingDirectory (Split-Path -Parent $distExe)
    Write-Host "koewa.exe を起動した"
} else {
    Write-Host "koewa.example.toml を koewa.toml にコピーして重みのパスを書き、koewa.exe を開く"
}
