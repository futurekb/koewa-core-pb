# koewa-core

Koewa Voice の会話モードを中心にした Rust 版。Python 版の [koewa-suite](https://github.com/futurekb/koewa-suite) は
別に開発を続けていて、こちらはそれを参考に作る別物（コードの共有はしない）。

## 確かめ方（完了と言う前に実行して出力を見せる）

```bash
cargo test -q
cargo clippy -q --all-targets
CUDA_COMPUTE_CAP=86 cargo clippy -q --features cuda --all-targets   # CUDA を触ったとき（nvcc が要る。GPU は要らない）
```

TTS の移植は PyTorch 版との一致で確かめる（重みが要るのでテストには入れていない）。手順は tools/dump_*_ref.py と examples/check_*.rs の冒頭コメント。
移植した部品を変えたら、差の最大値を PR の「テスト」に書く。

## 約束ごと

- 重み（`*.safetensors`・`*.pth`）と生成した音声（`outputs/`）はコミットしない。
- TTS と LLM を同じ GPU で同時に生成させない（同時だと短い句が 0.3 秒 → 4〜11 秒になった。koewa-suite の計測）。
  GPU の割り当ては1か所（スケジューラ）で決める。
- ユーザの記憶・履歴を書き換える変更は、移行前にバックアップを残す。
- API キーのファイルは読まない・出力しない。
- 音・遅延・会話の振る舞いはテストで分からない。計測値か、実機で確かめる項目を PR に書く。未確認なら「実機未検証」と明記する。

## 作業の流れ

- `main` から branch → PR（base は常に `main`）。マージはユーザ。
- PR を出す前にレビュー（新しいコンテキストのサブエージェントか `/code-review`）。指摘は「直す」か「理由を書いて見送る」。
- PR 本文には、変更・テスト・リスクと戻し方・実機で確かめること、を書く。

## 非目標

- 学習（推論だけを移植する）。
- 量子化。
