# koewa-core

Irodori-TTS と LLM を使った音声会話システムの Rust 実装です。
TTS 推論と Whisper 文字起こしを Candle で自前実装し、ターン制御・相づち・割り込み（エコー除去と声紋）・記憶を持つ会話モードと、その GUI アプリを含みます。

> このリポジトリは、プライベートリポジトリで開発中のプロジェクトの**公開スナップショット**です。不定期に最新の状態へ更新されます。

## できること

- **TTS 推論**（`src/tts/`）: Irodori-TTS（`Aratako/Irodori-TTS-500M-v3`）の RF-DiT 本体・Euler サンプラー（independent CFG・sway・8ステップ）・DACVAE デコーダ（潜在 → 48kHz 波形）を Candle で実装。`model.safetensors` をそのまま読む
  - 文の正規化とトークン化（トークナイザは `llm-jp/llm-jp-3-150m` の tokenizer.json）、長さ（潜在フレーム数）の予測、声（`*.speaker.safetensors`）の読み込み、合成後の無音・名残の切り落としまでを含む
  - CUDA（`--features cuda` / `cudnn`）で動作。モデルは bf16、デコーダは fp32 が既定
  - 参照音声（モノラル 16bit PCM の WAV、最初の30秒）から声を作る `examples/make_voice.rs` もある（DACVAE エンコーダの重みは `tools/export_dacvae_encoder.py` で書き出す）
- **文字起こし**（`src/stt/`）: Whisper large-v3-turbo（`openai/whisper-large-v3-turbo` の HF 形式）を Candle で実装。前処理（80Hz 高域通過・-20dBFS）・メル特徴・ビーム5＋温度でのやり直し・信頼度が低いときの2回目デコードまで含む
- **会話**（`src/turn/`・`src/conversation/`・`src/llm/`）: マイク → 発話の区切り → Whisper → 返答（llama-server / Ollama）→ TTS → スピーカー、という流れの音声会話。割り込み・言い足し・幻覚の判定あり。TTS と LLM は同じ GPU で同時に生成しない（生成ロックで直列化）
- **エコー除去**（`src/audio/aec.rs`）: vendored した speexdsp 1.2.1（`vendor/speexdsp`、`build.rs` が `cc` でビルド）による AEC。鳴らした音との相関（GCC-PHAT）で遅延を推定し、クロックのずれも推定して打ち消す。16kHz・10ms フレームで処理し、足す遅延はふだん最大10ms＋処理時間
- **声紋による割り込み確認**（`src/speaker/`）: 読み上げ中は、聞こえた声を声紋（Wespeaker ResNet34-LM を ONNX Runtime で実行）と比べて本人の声と分かってから止める。声紋は会話の中で自動で作られ、`voiceprint.json`（256次元ベクトル、音そのものは残さない）に保存される
- **相づち**（`src/turn/backchannel.rs`）: 相手が言いかけで間を置いたときに「うん」「なるほど」などを鳴らす。種類は文字列の規則で選び、LLM は使わない。前から4秒以上あけ、1ターンに3回まで
- **履歴と記憶**（`src/storage/`・`src/llm/`）: 会話の往復を SQLite（`data/koewa.sqlite3`）に声ごとに保存。会話から「覚えていること」を自動で整理し、忘却曲線に沿って薄れさせ、意味の近さ（CPU 埋め込み、モデルは `cl-nagoya/ruri-v3-30m`）や概念の連想で思い出す。気分と相手との距離を持つ「心」（`src/llm/psyche.rs`）、時間の流れ・体のリズム（眠気・空腹）の演出、天気の注（Open-Meteo、API キー不要）も含む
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
- `tools/` — 重みの書き出しや計測のための Python スクリプト
- `vendor/speexdsp/` — エコー除去に使う SpeexDSP 1.2.1

## 必要なもの

- Windows、NVIDIA GPU（検証環境は RTX 3060 12GB）
- Rust（edition 2024 対応）
- Visual Studio の C++ ビルドツール
- CUDA ツールキット 12.x（`--features cuda` の場合）。`--features cudnn` には cuDNN 9（CUDA 12 版）も
- llama-server（Ollama に同梱のもの）または Ollama
- モデルの重み（このリポジトリには含まれない）: Irodori-TTS 本体と DACVAE デコーダ、Whisper large-v3-turbo、llm-jp-3-150m のトークナイザ、ruri-v3-30m（記憶のベクトル化を使う場合）、Wespeaker の声紋モデル（声紋を使う場合）

## ビルドと実行

会話の画面（GUI）:

```powershell
cargo run --release -p koewa --features cudnn -- --config koewa.toml
```

会話（CLI）:

```powershell
cargo run --release --features cudnn --example talk -- --config koewa.toml
```

配布フォルダ（dist/）の作成:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\build_release.ps1
```

## 設定

`koewa.example.toml` を `koewa.toml` にコピーし、重みのパスとデバイス名を書く。設定ファイルは `--config` で指定するか、exe の隣か今のフォルダから読まれる。
画面で選んだマイク・スピーカー・声は、設定ファイルの隣の `koewa.ui.toml` に残る（`koewa.toml` 自体は書き換えない）。履歴と記憶は、設定ファイルの隣の `data/` に保存される。

## 性能（実測、RTX 3060）

TTS（bf16・8ステップ・デコーダ fp32）:

| 条件 | 3.32秒の音声 | RTF | VRAM |
| --- | --- | --- | --- |
| `--features cuda` | 345 ms | 0.104 | 2252 MiB |
| `--features cudnn` | 260 ms | 0.078 | 1949 MiB |

- 文字起こし: 台本読み110文（563秒）で文字誤り率 3.85%、1文の中央値 320ms、VRAM は約2.5GB
- 返答（llama-server、gemma4:26b-a4b-it-qat）: 2ターン目以降の最初の断片まで約0.9秒（プロンプトを先読みすると約0.3秒）、生成は約28トークン/秒

## ライセンス

- このリポジトリの本体コードには、現時点でライセンスファイルを設定していません（著作権は作者に留保されます）
- 第三者コンポーネントのライセンスは [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md) に一覧しています。同梱の SpeexDSP については `vendor/speexdsp/COPYING` が全文です
