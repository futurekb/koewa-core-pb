# koewa-core

Irodori-TTS と LLM を使った、ローカル完結の日本語音声会話システムの Rust 実装です。
マイクで話しかけると、Whisper で文字起こしし、ローカル LLM が返答を考え、Irodori-TTS の声で読み上げます。
TTS 推論と Whisper 文字起こしは Candle で自前実装し、ターン制御・相づち・割り込み（エコー除去と声紋）・会話の記憶を持ちます。GUI アプリ（`app/`）と CLI の両方があります。

> このリポジトリは、プライベートリポジトリで開発中のプロジェクトの**公開スナップショット**です。不定期に最新の状態へ更新されます。

## クイックスタート（Windows）

前提ツール（下記）を入れたら、セットアップスクリプト1回で、モデルのダウンロードからビルド・動作確認まで終わります。

```powershell
git clone https://github.com/futurekb/koewa-core-pb.git
cd koewa-core-pb
powershell -ExecutionPolicy Bypass -File scripts\setup.ps1
```

終わったら `dist\koewa.exe` を開いて話しかけてください（cuDNN が無い環境では、最後に表示される `cargo run` のコマンドで起動します）。
途中で止まっても、同じコマンドを再実行すれば済んだ所は飛ばして続きから進みます。状態だけ見たいときは `-CheckOnly` を付けます。

自分の声（または同意のある人の声）で話させたい場合は、参照音声（モノラル16bit PCMのWAV、5〜30秒）を渡します。指定しない場合は Irodori-TTS 公式サンプルの声で試作用の声ファイルを作ります。

```powershell
powershell -ExecutionPolicy Bypass -File scripts\setup.ps1 -VoiceWav C:\path\to\myvoice.wav
```

### 前提ツール

| もの | 入手先・備考 |
| --- | --- |
| Windows 10/11、NVIDIA GPU | VRAM 12GB 推奨（検証環境は RTX 3060 12GB）。TTS・Whisper・LLM を同じ GPU に載せます |
| RAM | 32GB 以上推奨（既定の LLM は専門家の重み約14GB を RAM に置きます） |
| 空き容量 | 約25GB（モデル約4.3GB + LLM 約15.6GB + ビルド） |
| Rust（stable） | https://rustup.rs |
| Visual Studio の C++ ビルドツール | https://visualstudio.microsoft.com/ja/downloads/ の Build Tools で「C++ によるデスクトップ開発」 |
| CUDA ツールキット **12.x** | https://developer.nvidia.com/cuda-downloads （13系ではビルドできません） |
| cuDNN 9（CUDA 12版） | https://developer.nvidia.com/cudnn （任意。無いと TTS が少し遅くなります） |
| Python 3.10 以上 | https://www.python.org/downloads/ （DACVAE の重み変換にだけ使います） |
| Ollama | https://ollama.com/download （同梱の llama-server と LLM モデルの取得に使います） |
| Git | https://git-scm.com/download/win |

### セットアップがやること

1. 前提ツールの確認（足りなければ入手先を出して止まります）
2. モデルのダウンロード（`models/` 以下、サイズと SHA256 を検証、再開可能）
3. DACVAE の `weights.pth` を safetensors に変換（`tools/convert_dacvae.py`）
4. 参照音声から声ファイルを作成（`voices/*.speaker.safetensors`）
5. `koewa.toml` の作成
6. LLM モデルの取得（`ollama pull gemma4:26b-a4b-it-qat`）
7. GUI のビルド（cuDNN があれば `dist/` に DLL 込みでまとめます）
8. 動作確認（TTS で1文合成し、それを Whisper で文字起こし）

オプション: `-WithMemory`（記憶のベクトル化モデル ruri-v3-30m も入れる）、`-WithVoiceprint`（声紋モデルも入れる）、`-LlmModel <名前>`（LLM を変える）、`-SkipLlm` / `-SkipBuild` / `-SkipSmokeTest`、`-Force`（設定と声を作り直す）。

## 手でやる場合

セットアップを使わない場合の手順です。必要なモデルは次の5つ（任意2つ）です。

| 用途 | 配布元 | 置き場所の例 |
| --- | --- | --- |
| TTS 本体 | [Aratako/Irodori-TTS-500M-v3](https://huggingface.co/Aratako/Irodori-TTS-500M-v3) の `model.safetensors`（約2.0GB） | `models/irodori-tts-500m-v3/` |
| DACVAE コーデック | [Aratako/Semantic-DACVAE-Japanese-32dim](https://huggingface.co/Aratako/Semantic-DACVAE-Japanese-32dim) の `weights.pth`（約0.43GB）→ 変換 | `models/dacvae_decoder.safetensors` ほか |
| 文字起こし | [openai/whisper-large-v3-turbo](https://huggingface.co/openai/whisper-large-v3-turbo) の `config.json`・`model.safetensors`・`tokenizer.json`（約1.6GB） | `models/whisper-large-v3-turbo/` |
| TTS トークナイザ | [llm-jp/llm-jp-3-150m](https://huggingface.co/llm-jp/llm-jp-3-150m) の `tokenizer.json`・`tokenizer_config.json` | `models/llm-jp-3-150m/` |
| LLM | `ollama pull gemma4:26b-a4b-it-qat`（約15.6GB） | Ollama の置き場所 |
| （任意）記憶のベクトル化 | [cl-nagoya/ruri-v3-30m](https://huggingface.co/cl-nagoya/ruri-v3-30m) | `models/ruri-v3-30m/` |
| （任意）声紋 | [Wespeaker/wespeaker-voxceleb-resnet34-LM](https://huggingface.co/Wespeaker/wespeaker-voxceleb-resnet34-LM) の `voxceleb_resnet34_LM.onnx` | `models/wespeaker/` |

```powershell
# DACVAE の変換（torch と safetensors が要る。CPU 版でよい）
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch
python -m pip install safetensors numpy
python tools\convert_dacvae.py models\dacvae\weights.pth models

# 参照音声から声を作る（CPU で動く。参照はモノラル16bit PCMのWAV、最初の30秒を使う）
cargo run --release --example make_voice -- models\irodori-tts-500m-v3\model.safetensors models\dacvae_encoder.safetensors <参照.wav> voices\myvoice.speaker.safetensors

# 設定（見本をコピーしてパスを合わせる。相対パスは koewa.toml のあるフォルダ基準）
copy koewa.example.toml koewa.toml

# 動作確認: TTS 合成 → 文字起こし → LLM
cargo run --release --features cudnn --example synth_text -- models\irodori-tts-500m-v3\model.safetensors models\dacvae_decoder.safetensors models\llm-jp-3-150m voices\myvoice.speaker.safetensors "こんにちは" outputs\check.wav
cargo run --release --features cudnn --example transcribe -- models\whisper-large-v3-turbo outputs\check.wav
cargo run --release --example chat -- こんにちは

# 会話（GUI / CLI）
cargo run --release -p koewa --features cudnn -- --config koewa.toml
cargo run --release --features cudnn --example talk -- --config koewa.toml

# 配布フォルダ（dist/。exe と CUDA・cuDNN の DLL をまとめる）
powershell -ExecutionPolicy Bypass -File scripts\build_release.ps1
```

cuDNN が無い場合は `--features cudnn` を `--features cuda` に読み替えてください。
GPU が RTX 3060 以外の場合は、ビルド前に `CUDA_COMPUTE_CAP` をその GPU の Compute Capability（例: RTX 4070 なら `89`、`nvidia-smi --query-gpu=compute_cap --format=csv` で確認）に設定します。セットアップスクリプトは自動で設定します。

## 設定

`koewa.toml` にモデルのパスと、必要ならデバイス名・人格・振る舞いを書きます。全項目と既定値は [koewa.example.toml](koewa.example.toml) にコメント付きで載っています。
相対パスは `koewa.toml` のあるフォルダ基準です。画面で選んだマイク・スピーカー・声は設定ファイルの隣の `koewa.ui.toml` に残り（`koewa.toml` 自体は書き換えません）、履歴と記憶は設定ファイルの隣の `data/` に保存されます。

よく触るもの:

- `[llm] model` — Ollama のモデル名か `.gguf` のパス。小さいモデルに変えると RAM と速度の要求が下がります（返答の質は下がります）
- `[llm] cpu_moe_layers = 24` — VRAM 12GB で LLM を速くする（既定は専門家の全部を RAM に置き VRAM 約2.5GB、24 で約5.1GB）
- `[audio] mic / speaker` — デバイス名の一部。空なら Windows の既定。候補は `cargo run --release --example audio_check -- devices`
- `[profile] ai_name / personality / tone / user_call` — 人格
- `[memory] retrieval = "vector"` — 意味の近さで記憶を思い出す（ruri-v3-30m が要る）

## できること

- **TTS 推論**（`src/tts/`）: Irodori-TTS（`Aratako/Irodori-TTS-500M-v3`）の RF-DiT 本体・Euler サンプラー（independent CFG・sway・8ステップ）・DACVAE デコーダ（潜在 → 48kHz 波形）を Candle で実装。`model.safetensors` をそのまま読む
  - 文の正規化とトークン化（トークナイザは `llm-jp/llm-jp-3-150m`）、長さ（潜在フレーム数）の予測、声（`*.speaker.safetensors`）の読み込み、合成後の無音・名残の切り落としまでを含む
  - CUDA（`--features cuda` / `cudnn`）で動作。モデルは bf16、デコーダは fp32 が既定
  - 参照音声から声を作る `examples/make_voice.rs` もある（エンコーダの重みは `tools/convert_dacvae.py` が一緒に書き出す）
- **文字起こし**（`src/stt/`）: Whisper large-v3-turbo を Candle で実装。前処理（80Hz 高域通過・-20dBFS）・メル特徴・ビーム5＋温度でのやり直し・信頼度が低いときの2回目デコードまで含む
- **会話**（`src/turn/`・`src/conversation/`・`src/llm/`）: マイク → 発話の区切り → Whisper → 返答（llama-server / Ollama）→ TTS → スピーカー。割り込み・言い足し・幻覚の判定あり。TTS と LLM は同じ GPU で同時に生成しない（生成ロックで直列化）
- **エコー除去**（`src/audio/aec.rs`）: vendored した speexdsp 1.2.1（`vendor/speexdsp`）による AEC。鳴らした音との相関（GCC-PHAT）で遅延を推定し、クロックのずれも推定して打ち消す
- **声紋による割り込み確認**（`src/speaker/`）: 読み上げ中は、聞こえた声を声紋（Wespeaker ResNet34-LM を ONNX Runtime で実行）と比べて本人の声と分かってから止める。声紋は会話の中で自動で作られ、`voiceprint.json` に保存される
- **相づち**（`src/turn/backchannel.rs`）: 相手が言いかけで間を置いたときに「うん」「なるほど」などを鳴らす。LLM は使わない
- **履歴と記憶**（`src/storage/`・`src/llm/`）: 会話の往復を SQLite（`data/koewa.sqlite3`）に声ごとに保存。会話から「覚えていること」を自動で整理し、忘却曲線に沿って薄れさせ、意味の近さ（CPU 埋め込み、モデルは `cl-nagoya/ruri-v3-30m`）や概念の連想で思い出す。気分と相手との距離を持つ「心」、時間の流れ・体のリズムの演出、天気の注（Open-Meteo、API キー不要）も含む
- **会話の画面**（`app/`、クレート名 `koewa`）: eframe（OpenGL / glow）による Windows 向け GUI。マイク・スピーカー・声の選択、音量スライダー、履歴の表示など

## 構成

- `src/tts/` — Irodori-TTS 推論（モデル・サンプラー・コーデック・フロントエンド）
- `src/stt/` — Whisper 文字起こし、hotwords、幻覚の判定材料
- `src/turn/` — 発話の区切り、割り込み、相づち、チャンク分割
- `src/audio/` — 入出力、リサンプル、エコー除去、再生
- `src/speaker/` — 声紋（話者埋め込み）の照合
- `src/conversation/` — 会話の進行と GPU スケジューリング
- `src/llm/` — llama-server / Ollama 接続、プロンプト、記憶・心・連想
- `src/recall/` — 意味の近さ・連想による想起
- `src/storage/` — SQLite による履歴・記憶の保存
- `app/` — GUI アプリ（eframe）
- `examples/` — CLI の会話（talk）、声作り、文字起こし、各種チェック
- `scripts/` — セットアップ（`setup.ps1`）と配布フォルダ作成（`build_release.ps1`）
- `tools/` — 重みの変換（`convert_dacvae.py`）や計測のための Python スクリプト
- `vendor/speexdsp/` — エコー除去に使う SpeexDSP 1.2.1

## 困ったとき

| 症状 | 確かめること |
| --- | --- |
| 「モデルのファイルが足りない」で止まる | 表示されたパスにファイルがあるか。`scripts\setup.ps1` を再実行すると足りないものだけ取得します |
| ビルドで `nvcc` が見つからない／CUDA の版で止まる | CUDA ツールキット **12.x** が入っているか。`CUDA_PATH` が 12.x を指しているか |
| ビルドで `cudnn` が見つからない | cuDNN 9（CUDA 12版）を入れるか、`--features cuda` でビルドする |
| `link.exe` が無いと言われる | Visual Studio の C++ ビルドツール（「C++ によるデスクトップ開発」）を入れる |
| 起動直後に DLL が無いと言われる | `dist\koewa.exe` を使う（DLL 同梱）。`target\release\koewa.exe` を直接開くと CUDA・cuDNN の DLL が PATH に要ります |
| LLM の準備で止まる／遅い | 初回はモデル読み込みに数十秒かかります。`ollama list` にモデルがあるか、RAM が足りているか。ログは `%TEMP%\koewa-llama-server-8092.log` |
| 声が作れない | 参照音声がモノラル16bit PCMのWAVか（ステレオや mp3 は不可）。5〜30秒、雑音の少ないもの |
| マイク・スピーカーが違う | `cargo run --release --example audio_check -- devices` で名前を見て、`koewa.toml` の `[audio]` に名前の一部を書く |
| 自分の声で割り込めない／AI の声で止まる | ヘッドホンだと安定します。スピーカーではエコー除去と声紋（`-WithVoiceprint`）が効きます |
| VRAM が足りない | `[llm] cpu_moe_layers` を空（全部 RAM）にする、LLM を小さいモデルにする、他アプリの GPU 使用を止める |

## 性能（実測、RTX 3060）

TTS（bf16・8ステップ・デコーダ fp32）:

| 条件 | 3.32秒の音声 | RTF | VRAM |
| --- | --- | --- | --- |
| `--features cuda` | 345 ms | 0.104 | 2252 MiB |
| `--features cudnn` | 260 ms | 0.078 | 1949 MiB |

- 文字起こし: 台本読み110文（563秒）で文字誤り率 3.85%、1文の中央値 320ms、VRAM は約2.5GB
- 返答（llama-server、gemma4:26b-a4b-it-qat）: 2ターン目以降の最初の断片まで約0.9秒（プロンプトを先読みすると約0.3秒）、生成は約28トークン/秒

## ライセンス

- このリポジトリの本体コードは [PolyForm Noncommercial License 1.0.0](LICENSE) です。個人利用・研究・趣味などの非商用目的では、改変や再配布も含めて自由に使えます。商用利用はできません（商用利用したい場合は作者に相談してください）
- 第三者コンポーネントのライセンスは [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md) に一覧しています。同梱の SpeexDSP については `vendor/speexdsp/COPYING` が全文です
- モデルの重みはこのリポジトリに含まれません。各モデルの配布条件（Irodori-TTS の倫理条項を含む）に従ってください。声の複製は本人の同意がある場合だけにしてください
