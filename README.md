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
- **履歴と記憶**（`src/storage/`・`src/llm/`）: 会話の往復を SQLite（`data/koewa.sqlite3`）に声ごとに保存。会話から「覚えていること」を自動で整理し、忘却曲線に沿って薄れさせ、意味の近さ（CPU 埋め込み、モデルは `cl-nagoya/ruri-v3-30m`）や概念の連想で思い出す。気分と相手との距離を持つ「心」（`src/llm/psyche.rs`）、時間の流れ・体
...[truncated 4399 chars]