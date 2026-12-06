# koewa-core

Koewa Voice の会話モードを中心にした Rust 版（作りかけ）。

## いまできること

- Irodori-TTS（`Aratako/Irodori-TTS-500M-v3`）の推論を candle で行う
  - `src/tts/model.rs`: RF-DiT 本体（`model.safetensors` をそのまま読む）
  - `src/tts/sampler.rs`: Euler サンプラー（independent CFG・sway・8ステップ。koewa-suite の既定と同じ）
  - `src/tts/codec.rs`: DACVAE デコーダ（潜在 → 48kHz の波形）

  - `src/tts/frontend.rs`: 文の正規化とトークン化（トークナイザは `llm-jp/llm-jp-3-150m` の tokenizer.json）
  - `src/tts/duration.rs`: 長さ（潜在のフレーム数）の予測
  - `src/tts/voice.rs`: 声（koewa-suite の `voices/*.speaker.safetensors`）の読み込み
  - `src/tts/postprocess.rs`: 前後の無音・名残の切り落とし
  - `src/tts/synth.rs`: 文と声から波形まで

- CUDA（`--features cuda`）で動かせる。モデルは bf16、デコーダは fp32 が既定（koewa-suite と同じ）
- 文字起こし（Whisper large-v3-turbo、`src/stt/`）。下の「文字起こし（Whisper）」を参照

- 参照音声（WAV）から声を作る（`examples/make_voice.rs`、`src/tts/reference.rs`。下の「参照音声から声を作る」）

## 参照音声から声を作る

参照音声はモノラル 16 bit PCM の WAV（最初の 30 秒を使う。ほかの形式は ffmpeg などで変える）。CPU で動く。

```powershell
# 1. エンコーダの重みを書き出す（1 回だけ。koewa-suite の Python 環境で）
python -I tools/export_dacvae_encoder.py <koewa-suite> weights.pth dacvae_encoder.safetensors
# 2. 声を作る（できた声は画面の「声」で選ぶフォルダに置く。同じ名前があれば上書きしない）
cargo run --release --example make_voice -- <model.safetensors> dacvae_encoder.safetensors 参照.wav 名前.speaker.safetensors
```

PyTorch 版との一致は、1 の引数に `参照.wav <model.safetensors> ref.safetensors` を足して参照を書き、2 に `--check ref.safetensors` を付ける。
前処理（リサンプル・音量の正規化）と潜在の差は、12.5 秒の音声で 48kHz のとき潜在の最大 7e-5、44.1kHz のとき最大 2e-3（平均 6e-5。リサンプルの丸めをエンコーダが広げる）。

```powershell
# 文と声から WAV を作る（Python は要らない）
cargo run --release --features cudnn --example synth_text -- `
    <model.safetensors> outputs\dacvae_decoder.safetensors <llm-jp-3-150m のスナップショットのフォルダ> `
    <koewa-suite>\voices\<声>.speaker.safetensors "こんにちは。今日はいい天気ですね。" outputs\text.wav
```

初期ノイズは自前の乱数で作るので、同じシードでも koewa-suite とは別のテイクになる（声質は同じ）。

## 文字起こし（Whisper）

`src/stt/` で Whisper（`openai/whisper-large-v3-turbo` の HF 形式）を動かす。前処理（80 Hz の高域通過・-20 dBFS）、
メル、デコードの手順（ビーム 5・温度でのやり直し・時刻の規則・信頼度が低いときの 2 回目）は koewa-suite（faster-whisper）に合わせてある。
Silero VAD と幻覚の判定は無い（幻覚の判定は会話の側で行う）。

```powershell
# 1 つの WAV か、manifest（1 行 1 つの {"audio": ..., "text": 正解}）をまとめて
cargo run --release --features cudnn --example transcribe -- --out rs.jsonl <whisper-large-v3-turbo のスナップショットのフォルダ> <wav | manifest.jsonl>
# faster-whisper で同じ条件の結果を作って、文字誤り率を並べる（koewa-suite の環境で）
python -I tools/eval_stt_ref.py <koewa-suite> manifest.jsonl fw.jsonl
python -I tools/stt_cer.py fw.jsonl rs.jsonl
# 前処理とメルの値が faster-whisper と同じかを確かめる
python -I tools/dump_stt_ref.py <koewa-suite> <16 kHz の wav> stt_ref.safetensors
cargo run --release --example check_stt_ref -- stt_ref.safetensors
```

RTX 3060・bf16・koewa-suite の台本読み 110 文（563 秒）で、文字誤り率 3.85%（faster-whisper の f16 は 3.99%）、
1 文の中央値 320 ms（同 366 ms）、VRAM は約 2.5 GB。bf16 が既定（CUDA の融合した演算が bf16 / f32 だけのため。f16 も動くが遅い）。

## 会話の画面（koewa.exe）

`app/`（クレート名 `koewa`）が画面。設定ファイル（`koewa.toml`）は `--config` か、exe の隣か、今のフォルダから読む。
画面で選んだマイク・スピーカー・声は、設定ファイルの隣の `koewa.ui.toml` に残す（`koewa.toml` は書き換えない）。ログは `koewa.log`。

```powershell
cargo run --release -p koewa --features cudnn -- --config koewa.toml
```

![会話の画面](docs/images/koewa-app.png)

- フォントは Yu Gothic UI（無ければ Meiryo UI）を名前で探して読み込む。中国語のフォントは使わない
- 描画は OpenGL（glow）。eframe の既定の wgpu は、windows の版がぶつかってビルドできなかった

### exe と配布のフォルダ（dist/）

```powershell
powershell -ExecutionPolicy Bypass -File scripts\build_release.ps1   # -CudaPath・-CudnnPath・-ComputeCap・-Dist・-TargetDir で変えられる
```

- ビルドに要るもの: Visual Studio の C++ ビルドツール、CUDA ツールキット 12.x、cuDNN 9（CUDA 12 版）。vcvars はスクリプトが読み込む
- CUDA は `CUDA_PATH`（無ければ v12.4）、cuDNN は `CUDNN_PATH`（無ければ `C:\Program Files\NVIDIA\CUDNN` の中の CUDA 12 版）を使う。12 でなければ止まる。相対パスの引数はリポジトリから
- dist の DLL は上書きし、今回入れない古い DLL だけ消す（`koewa.toml`・`koewa.ui.toml`・`data/` は残す）
- `dist/` に koewa.exe、CUDA と cuDNN の DLL（約 1.6 GB）、`koewa.example.toml`、README を置く。PATH に CUDA が無い PC でも、この DLL で動く
- 動かす PC に要るもの: NVIDIA のドライバ、llama-server（Ollama に入っているもの）、重み（`koewa.toml` にパスを書く。DACVAE のデコーダは下の「PyTorch 版との一致を確かめる」の export_dacvae_decoder.py で作る）
- `koewa.example.toml` を exe の隣に `koewa.toml` としてコピーする。履歴は exe の隣の `data/` にできる
- koewa.exe のアイコンは `app/assets/koewa.ico`（`app/build.rs` が `embed-resource` で埋め込む。ウィンドウのアイコンは同じ絵の `koewa.png`）。絵を変えるときは `uv run --no-project --with pillow python tools/make_icon.py`
- 実行時に読み込まれないのは cudnn_adv64_9.dll（257 MB）だけだった（RTX 3060 で 1 往復）。念のため入れている
- DirectML.dll（18 MB）も入れる。声紋の ONNX Runtime（`ort` が静的にリンクする pyke 版）が起動時に読み込む

## 会話（CLI）

マイクで話しかけ、スピーカー（かヘッドホン）で返事を聞く。`koewa.example.toml` を `koewa.toml` にコピーして、重みのパスとデバイスの名前を書く。

```powershell
cargo run --release --features cudnn --example talk -- --config koewa.toml
```

- 流れ: マイク → 区切り（`src/turn/`）→ Whisper → 返答（gemma4・llama-server）→ TTS → スピーカー。割り込み・言い足し・幻覚の判定あり
- TTS と LLM は同じ GPU で同時に生成しない（`src/conversation/` の gen_lock）
- スピーカーで使うと、AI の声がマイクに回り込む。読み上げ中は割り込みのしきい値を回り込みの大きさに合わせて上げ、読み上げていた文をなぞった文字起こしは捨てる。ヘッドホンなら回り込みは無い

回り込みの除去（`src/audio/aec.rs`。koewa-suite には無い。Issue #33）:

- speexdsp 1.2.1 のエコー除去と残った回り込みの抑制（`vendor/speexdsp`。`build.rs` が `cc` でビルドする。libclang・cmake は要らない）。ノイズの抑制は 0 dB にして、雑音には手を付けない
- 鳴らした音（参照）とマイクの波形の相関（GCC-PHAT）で遅延を推定し、参照をそのぶん遅らせて渡す（Bluetooth のスピーカーは往復 359 ms）。推定できるまでは何もしない。参照に音がある時間で 30 秒ごとに推定し直す
- マイクとスピーカーのクロックのずれは、学んだフィルタのピークが動く速さから推定し、参照を読む速さで打ち消す（合成の音で 50 ppm のとき、追わないと 15 dB・追うと 22 dB 以上）
- 16 kHz・10 ms のフレームで処理する。足す遅延はふだん最大 10 ms と処理時間（1 フレーム 0.2 ms ほど）。参照が遅れて届くときは最大 100 ms 待ち、それでも来なければ揃え直す（マイクか参照の音が欠けたときも）。会話の終わりに処理時間と持ち越しをログに出す
- `[audio] aec = "auto"`（既定）: 出力の名前がヘッドホンらしければ切り、スピーカーなら入れる。`"on"`・`"off"`。読み上げ中のしきい値と文の照合（上）はそのまま残る

声紋で割り込みを確かめる（`src/speaker/`。Issue #120）:

- スピーカーだと、AI 自身の声の回り込みや配信の声でも割り込みになっていた。読み上げ中は、声と数えた音を 0.5 / 1.0 / 2.0 秒たまったところで声紋と比べ、本人の声と分かってから止める（しきい値 +0.35 / +0.30 / +0.28。`spikes/speaker` の計測で、実際の割り込み 7 件は 1.0 秒までに全部確定し、回り込みと配信の 449 窓はどれも確定しなかった）。2.0 秒でも本人と分からなければ、その区間では止めない
- 確定までが 0.3 秒から 0.5〜1.0 秒になる。鳴らしていない間・声紋がまだ無い間・ヘッドホンのときは、これまでどおり 0.3 秒で確定する
- 声紋は、AI が黙っている間に始まり声と分かったターン（声 1 秒以上）から自動で作る。5 ターンでできあがり、最新 30 ターンの平均を使う。できてからは、声紋と合わないターン（一致 +0.35 未満）は入れない。保存のフォルダの `voiceprint.json`（ターンごとの 256 次元のベクトル。音は残さない）に残す。作り直すときはこのファイルを消す
- モデルは [Wespeaker/wespeaker-voxceleb-resnet34-LM](https://huggingface.co/Wespeaker/wespeaker-voxceleb-resnet34-LM) の `voxceleb_resnet34_LM.onnx` を ONNX Runtime（`ort`。CPU・4 スレッド）で動かす。`[models] speaker_model` にパスを書く。照合 1 回は 0.5 / 1.0 / 2.0 秒の声で 6 / 14 / 23 ms
- `[talk] voiceprint = "auto"`（既定）: 出力の名前がヘッドホンらしくなければ確かめる。`"on"`・`"off"`
- 照合のたびに「声紋: 割り込みかもしれない声 0.5 秒・一致 +0.42（しきい値 +0.35）→ 本人の声」のようにログに出す

相づち（`src/turn/backchannel.rs`。koewa-suite の `backchannel_policy.py` の、相手の話の間で鳴らす部分）:

- 相手が言いかけで間を置いたとき（間 0.65 秒以上・確定まで 0.6 秒以上残る）に、「うん」「なるほど」「確かに」「んー」「あ、そっちか」を鳴らす。前から 4 秒以上あけ、1 ターンに 3 回まで。問いかけには鳴らさない
- 種類は文字列の規則で選ぶ（言い直し・考え中・同意を誘う・新しい話・それ以外）。LLM は使わない
- 音は始めてから、誰も話さず返答も無いときに 1 つずつ合成しておく（8 個）。返答が無く、何も鳴っていないときだけ鳴らし、確定したら・相手が話し続けたら止める
- `[talk] backchannel = "auto"`（既定）: 出力の名前にヘッドホン・Headphones などが入っていれば鳴らし、スピーカーならログに残すだけ（音がマイクに回り込んで文字起こしに混ざるため）。`"on"` で常に鳴らす・`"log"` で記録だけ・`"off"` で切る
- `"on"` でスピーカーから鳴らすと、相づちの音が相手の区間に混ざって文字起こしに「うん」が入ることがある。鳴っている間（と余韻）は、開始のしきい値 + `echo_margin_db` を超えた声だけを声と数える
- 移していないもの: 推定器と声の高さ（「うん？」）、笑い・ため息の検出、意味の分類、話している最中に重ねる相づち、相手の声の大きさに合わせた音量

```powershell
# koewa-suite と比べる（判定の種類と理由、クリップを縮める・無音を削る処理。重みは要らない）
python -I tools/dump_backchannel_ref.py <koewa-suite> backchannel_ref.json [--turns talk_turns.jsonl]
cargo run --release --example check_backchannel -- backchannel_ref.json
```

## 履歴と記憶（`src/storage/`）

会話の往復は、設定ファイルの隣の `data/koewa.sqlite3` に声ごとに保存する。始めるときに、その声の人格・覚えていること・直近の 12 往復を読み込み、続きから話す。
保存の場所は `[storage] dir`、保存しないときは `save_history = false`。

会話から覚える（記憶の整理、`src/llm/memory.rs`。koewa-suite の `_glean_batch` と同じ指示と足し引き）:

- まだ整理していない往復が 4 往復たまり、相手が黙っているときに、同じ LLM に記録係を頼む（1 回 8 往復まで、日付をまたがない）。相手が話し始めたら取り消し、次の機会にやり直す
- 新しく覚えたことに日付の印を付け、古くなった項目を保管に回し、あらすじに書き足す。AI の発言だけが根拠のこと・秘密らしいことは覚えない（出来事とあらすじは、相手が言った語が AI だけが言った語の 2 倍以上あれば覚える。長く残る基本情報は、AI だけの語が 1 つでもあれば覚えない。この判定で落ちる候補は、落とす前に同じ LLM に「相手が話したことか」を確かめ、そうなら覚える。koewa-suite より緩いので、下の記憶の比較はここで差が出ることがある）
- その日に初めて記憶を書き換える前に `koewa.sqlite3.bak-YYYYMMDD-memory` を残す
- 記憶の強さと薄れ方（`src/llm/forgetting.rs`・`src/storage/strength.rs`。#105 Stage 3）:
  - 覚えていることの数に上限は無く、消さない。古くなった・間違いだと分かった項目は `facts.archived_at` を付けて保管し、普段の注にも思い出しにも出さない
  - 覚えていることは忘却曲線に沿って薄れる（思い出しやすさ = exp(−経過日数 ÷ 安定度)。安定度は 20 日、感情の強い話ほど長い。最大 +300 日。気持ちの強さは、その話をした相手の発言の言葉で決める）
  - 話に関係して注に入った・相手がまた話したら強める（日を空けるほど大きく。同じ日のうちは強めない。新しい順の埋め草で入ったものは数えない）
  - 普段の注の候補は、はっきり覚えているもの（思い出しやすさ 0.3 以上）と頼まれた記憶だけ。薄れたものは、手がかりがはっきり重なったときだけ「うろ覚え」として 1 件出す（bigram: 2 文字組が 3 つ以上重なる。vector: 意味の近さ 0.4 以上か、連想の点 0.5 以上）
  - 基本情報も保存の上限は無い。依頼と記録係には新しい方から 30 件を見せる
  - あらすじ（依頼に入れるのは 600 文字まで）に書き足した文は、月ごとの章（`summary_entries`）にも残す。vector なら、今のあらすじから溢れた昔の章も意味が近いとき（0.35 以上）に 1 件添える
  - 表は DB の版 6（版 5 から移す前に `koewa.sqlite3.bak-YYYYMMDD-schema-v5` を残す）。移すときは今ある覚えていることを「今覚えた」とみなし（いきなり薄れない）、今のあらすじを移した月の章にする
- 聞き違いを記憶で強めない（`src/storage/hearing.rs`。DB の版 7。版 6 から移す前に `koewa.sqlite3.bak-YYYYMMDD-schema-v6` を残す）:
  - 往復ごとに、文字起こしがあいまいだった語（Whisper のトークンの確率 0.3 未満。1 発話 3 語まで）を `heard_unsure` に残す
  - あいまいにしか聞こえていない語は、概念にも関係にもしない（その往復では出てきたと数えない）。名前（AI の名前・相手の名前と呼び方）にもしない。その語を含む記憶は、話に出ても・また聞いても強めず、気持ちの強さも付けない
  - 聞き違いの訂正を拾う: 前の発言であいまいだった語を AI が聞き返し（語の少し後ろに「？」）、相手が否定したら（「違う」「いや、」「X じゃなくて Y」）、`misheard` に記録する。その語は概念にせず、連想にも使わず、その語を含む記憶も強めない。聞き返していないときの「ラーメンじゃなくてうどん」は訂正とみなさない
  - 訂正のあとで、はっきり聞き取れた発言に違う日に 2 回出てきたら、聞き違いの扱いをやめる（本当にその語を話している）
  - 覚えた語彙を文字起こしの語彙（hotwords）に渡すときは、`Store::confirmed_word`（はっきり聞き取れた発言に違う日に 2 回以上・聞き違いでない）を通った語だけにする（聞き違いが聞き違いを呼ぶ循環を作らない）
  - 版 7 より前の往復は、あいまいな語の記録が無いので、はっきり聞き取れたものとして数える
- 語彙の成長（`src/storage/vocabulary.rs`・`src/llm/mirror.rs`。DB の版 8。版 7 から移す前に `koewa.sqlite3.bak-YYYYMMDD-schema-v7` を残す。#105 Stage 4）:
  - 概念の取り出しのときに、固有名詞か（`concepts.proper`。LLM の見立てを ±3 の票で数える）と、相手の口癖（`user_phrases`。はっきり聞こえた相手の発言にそのまま出てきたものだけ）も書かせる
  - 文字起こしの語彙: 起動のときに、手書きの語彙（無ければ名前から作る語彙）の後ろへ、覚えた語を足す（16 語・全体 100 文字まで。手書きは削らない）。
    先に、聞き違いを訂正して相手が言い直した語（言い直しもあいまいなら覚えない）。次に、固有名詞の概念を出てきた往復の多い順に、`confirmed_word` を通った言い方だけ。
    `[stt] learn_hotwords = false` で足さない。`[stt] hotwords = ""` のときも足さない
  - 言い直し: 聞き違いの扱いの間は、聞き違いの言い方を言い直した語の概念の別名として連想に使う（DB の別名には書かない）。相手の発言にその語が出たら「前は〜の聞き違いだった」と注で伝える
  - 話し方: 同じものに言い方が 2 つ以上あり、相手が 1 つをほかより多く（2 往復以上）使うなら、それを相手の呼び方とする（「お母さん」→「おかん」。へりくだった家族の言い方「母」「父」などは寄せない）。
    相手がその話をしたときだけ、同じ呼び方をする注を添える。AI が違う呼び方をしたら次の 1 回だけ直す注を添える。口癖は、違う日に 2 回はっきり聞いたものを、相手が使ったときだけ「合わせてよい」と添える。`[talk] mirror_words = false` で切る
- llama-server は枠を 2 つにして（VRAM 約 +0.5 GB）、記憶の整理を別の枠で走らせる。会話の読んだ所は追い出さない
- 覚えたことはシステムプロンプトに入るので、書き換えたら会話の依頼を先読みし直す（約 3,300 トークン・6〜8 秒）。その間に話しかけると、返答はそれを待つ。待たせにくいように、静かな状態が 10 秒続いてから入れる
- 切るときは `[talk] remember = false`

```powershell
# koewa-suite と比べる（依頼の文面と、答えを当てはめた後の記憶。LLM は呼ばない）
python -I tools/dump_memory_ref.py <koewa-suite> memory_ref.json
cargo run --example check_memory -- memory_ref.json
```

心（`src/llm/psyche.rs`、`[talk] mood`、既定 true。koewa-suite の psyche.py の気分と絆の部分）:

- 気分（快・不快と高ぶり）と相手との距離（親密度・信頼）を、声ごとに DB の `psyche` 表に持つ（版 3。版 2 から移す前に `koewa.sqlite3.bak-YYYYMMDD-schema-v2` を残す）。保存した状態が読めなければ、上書きする前に `.bak-YYYYMMDD-psyche-unreadable` を残して初めから
- 相手の発言を聞いた瞬間に、文字列の規則で反応する（ひどいこと・突き放し・好き・褒め・お礼・笑い・元気がない・謝る。相手に向けた言葉か・否定かも見る）。言い足しでは、前のターンで反応した出来事を数え直さない
- 気分は 25 分で半分だけ、気質で決まるふだんの気分へ戻る。親密度は 1 日に 6 までしか育たず、嫌なことでは大きく下がる。謝られたら、傷ついた分を許しやすさに応じて戻す
- 依頼ごとに、いまの内面（気分ときっかけ・距離感・笑い上戸・冗談の頻度）を注で添える。koewa-core だけ: 体のリズムの眠気で高ぶりを下げてから気分の言い方を決める
- 振り返り（`[talk] reflect`、既定 true。`mood` と `remember` が要る）: 記憶の整理が済んだら、同じ往復を記憶の枠の LLM に読ませる（koewa-suite と同じ指示と例）。その会話の気持ちと理由で気分を少し寄せ、距離の変化で親密度・信頼を動かし、心に残った出来事・内輪ネタと、AI 自身が言った好き嫌いを覚える（会話に出てこない好みは採らない。好みは 1 回ではひっくり返らない）。相手が話し始めたら止め、次の機会に初めから頼み直す（5 回まで）
- 話題に関係する自分の好き嫌いと思い出を注に添える（意見を一貫させ、前の話を覚えている）。思い出は忘却曲線に沿って薄れ（感情が強いほど長く残る）、ぼやけたものは手がかりがはっきり重なったときだけ「うろ覚え」として出す。返答の依頼で思い出すと定着する（日を空けるほど大きく。先読みでは数えない）
- 相手が笑った・褒めた・好きと言った・お礼を言ったら、直前の自分の返答を話し方の実例として取っておき（40 件まで）、3 件を口調の手本に添える。koewa-suite は口調のずれも見て選ぶが、まだ移していないので、長さ（4〜80 文字）と遮られていないことだけを見る
- 「！」の読み方（koewa-core だけ）: 2 文以上の返答と分けて合成する返答は、全部の「！」を「。」と読む（一部の文だけ声の調子が上がるため）。一文だけの返答は「！」のまま読む
- 話し方をそろえる（`src/llm/persona_guard.rs`、`[talk] persona_guard`、既定 true。koewa-suite の移植）: 一人称の言い間違いを読み上げる前に直す。タメ口のキャラが敬語・アシスタント口調・3 文超になったら、次の 1 回だけ「いつもの話し方に戻す」と添える。ずれた返答は話し方の実例に取らない
- まだ移していないもの: koewa-suite の内面（talk_psyche）の取り込み

意味の近さで思い出す（`src/recall/`、`[memory] retrieval = "vector"`、既定は `"bigram"`。#105 Stage 1）:

- 覚えていることと往復を、CPU の 1 スレッドでベクトルにする（`cl-nagoya/ruri-v3-30m`、`[models] embedding_dir`。1 件約 12 ms、常駐 +260 MB。GPU は使わない）
- 相手の発言が確定したら問いをベクトルにし（約 12 ms。返答の依頼を作るまでの処理と重ねる）、覚えていることを意味の近い順に選ぶ。言い換え（「にゃんこ」→「猫を飼っている」）でも思い出す。履歴の窓の外の昔の往復も 2 件まで添える（覚えていることの枠 12 件に数える）。`recall_wait_ms` に間に合わなければ、その回は bigram で選ぶ
- 類似度は、全件の平均を引いてからの cos（どの問いにも同じ短い記憶が 1 位に来るのを防ぐ）
- ベクトルは DB の `embeddings` 表に置く派生データ（版 4。版 3 から移す前に `koewa.sqlite3.bak-YYYYMMDD-schema-v3` を残す）。モデルを替えれば作り直し、本体が消えればベクトルも消す。秘密らしい往復はベクトルにせず、添えもしない
- まだベクトルの無いものは、会話が止まっている間（返答・読み上げ・聞き取り・記憶の整理をしていない間）だけ 1 件ずつ作る（今の 1,000 往復ほどで約 25 秒）
- 形は後から sqlite-vec の `vec0` に移せるようにしてある（f32 のリトルエンディアンの BLOB。検索は `recall::index::VectorIndex` の差し替え口の中だけ）

```powershell
# 本物の重みと DB で確かめる（DB は書き換えるので、必ず写しを渡す）
cargo run --release --example check_recall -- <ruri-v3-30m のフォルダ> <DB の写し> <声> "最近ちょっと疲れてる" "今日なに食べたっけ"
```

```powershell
# 薄れ方と「うろ覚え」・昔のあらすじを、実データの写しで見る（覚えた時を age_days 日前にずらす。DB は書き換えるので必ず写しを渡す）
cargo run --release --example check_strength -- <ruri-v3-30m のフォルダ> <DB の写し> <声> 60 "アイス食べたいな"
```

連想する（`[memory] associate = true`、既定 false。`retrieval = "vector"` が要る。#105 Stage 2）:

- 会話の合間（記憶の整理と同じ、相手も AI も黙っている間）に、記憶の枠の LLM が 8 往復ずつ、人・ペット・場所・もの・話題・出来事・気持ちの概念と、そのあいだの関係を取り出す（`src/llm/concepts.rs`。gemma4 26B で 1 回約 6 秒）。相手が話し始めたら止め、次の機会に初めから頼み直す。今までの往復も新しい方から順に取り出す
- 相手の発言に出てこない概念・会話に出てこない別名は入れない。秘密らしい往復は LLM に見せず、秘密らしい言葉は概念にも関係にもしない。本人・AI 自身の名前は概念にしない
- 同じものの言い方の違い（「母」「お母さん」）は、LLM が出す別名と表記の正規化（カタカナとひらがな・全角と半角）でまとめる。ベクトルの近さではまとめない（ruri-v3-30m では「母–父」0.917 が「母–おふくろ」0.863 より近い）。まとめても消さず、`concepts.merged_into` で残った方を指し、`concept_merges` に記録する。戻すときは `merged_into` を NULL に戻す
- 関係は一度で確定しない。一緒に出るたびに強める（1 回目 0.4、2 回目 0.64…）。同じ往復に出た概念どうしにも弱い関係を付ける
- 相手の発言に出てきた概念と、意味の近さで思い出した往復の概念から、関係に沿って 2 段まで連想を広げる（`src/recall/graph.rs`。1 回 1 ms 未満）。広がった概念が出てくる覚えていることを上位に混ぜ、昔の往復を 1 件と、つながり（「桜 → 母 → 静岡」）を 2 本まで添える（覚えていることの枠 12 件に数える）。毎回は添えず、3 回に 1 回まで。同じ往復は続けて添えない
- 表は DB の版 5（`concepts`・`concept_aliases`・`relations`・`concept_mentions`・`concept_scans`・`concept_merges`。版 4 から移す前に `koewa.sqlite3.bak-YYYYMMDD-schema-v4` を残す）。`associate = false` に戻せば、取り出しも連想もしない（表は残る）

```powershell
# テストセット（examples/data/associate_eval.json。人工の会話）で、連想なしとありを比べる（Ollama が要る。DB は新しく作る）
cargo run --release --example check_associate -- eval <ruri-v3-30m のフォルダ> <新しく作る DB> gemma4:26b-a4b-it-qat
# 実データの写しで、新しい方から 160 往復の概念を取り出して連想を見る
cargo run --release --example check_associate -- real <ruri-v3-30m のフォルダ> <DB の写し> <声> gemma4:26b-a4b-it-qat 160 "マイクの調子が悪い"
```

koewa-suite の記憶と履歴は、読み取りだけで取り込める（koewa-suite と、会話中の koewa を閉じてから実行する）。

```powershell
cargo run --release --example import_suite -- C:\code\<koewa-suite> --config koewa.toml
# exe から: koewa.exe --import-suite C:\code\<koewa-suite>（結果はメッセージボックスに出る）
```

- 元のファイルは開かない。使うものだけ（`data/talk/talk_history.sqlite3`・`talk_memory.sqlite3` とその -wal・-shm、`settings/companions/*.json`、`settings/user_profile.json`）を `data/import/<日時>/` にコピーし、コピーを読む。API キーのファイルには触れない
- 取り込む前に、こちらの DB が空でなければ `koewa.sqlite3.bak-YYYYMMDD-import` を残す。何度取り込んでもよい（往復は重ならず、人格・覚えていることは koewa-suite の今の内容に置き換わる）
- 人格は取り込んだものを使い、`koewa.toml` の `[profile]` に書いた項目だけ上書きする
- 移さないもの: 内面（talk_psyche）・声の基準・埋め込み。「覚えといて」と頼まれた記憶は、v1 では覚えていることと一緒に、関係するものを選んで添える

## 返答（llama-server / Ollama）

`src/llm/` で返答を頼む。既定は llama-server（gemma4:26b-a4b-it-qat）。
Ollama に付いてくる `llama-server.exe` を起動し、MoE の専門家を RAM に置く（`--cpu-moe`）。VRAM は約 2.5 GB で、TTS・Whisper と同じ GPU に載る。
Ollama で同じモデルを動かすと 9.5 GB 使い、載らなかった。
プロンプト（人格・話し方のルール・音声で話すときのルール・日時・覚えていること・履歴の窓）は koewa-suite の `voice_suite/remote/companion.py` と同じ文言。
取り消すと接続を切り、サーバの生成も止まる。

```powershell
# 会話を順に続けて、最初の断片までの時間を出す（--prefill で先読み、--cancel-after-ms で取り消しも試せる）
cargo run --release --example chat -- --prefill "ただいまー、今日めっちゃ疲れた" "晩ごはん何にしようかな"
cargo run --release --example chat -- --backend ollama --model elyza-jp:8b "ただいまー"
# プロンプトの文言が koewa-suite と 1 文字も違わないかを確かめる
python -I tools/dump_prompt_ref.py <koewa-suite> prompt_ref.json
cargo run --example check_prompt -- prompt_ref.json
```

RTX 3060・i7-12700F・DDR4 48 GB で、llama-server の準備 7 秒、2 ターン目以降の最初の断片は約 0.9 秒、先読みすると約 0.3 秒。速さは 1 秒あたり約 28 トークン。

- プロンプトの最後に、koewa-core だけの「短い返事」のルール（一文、長くても二文。名前で毎回呼ばない）を足す。`[talk] short_replies = false` で、koewa-suite と同じプロンプトに戻る
- あらすじと相手の基本情報は、システムプロンプトから出して、その直後（履歴の前）に別のメッセージで置く（`[talk] memory_before_history`、既定 true）。記憶を書き換えたときに、システムプロンプトの読み直しが要らない。false で koewa-suite と同じ並び
- 時間の流れ（`src/llm/timeline.rs`、`[talk] time_sense`、既定 true。koewa-core だけ）: 保存した往復の日時から、前回の会話はいつか・今回の会話はいつからか・前のやりとりから何分空いたかを、依頼ごとに注で添える。30 分以上空いたら別の会話とみなし、履歴の境目に「（ここまでは 11/26（木）の夜の会話。ここからは 11/29 の朝の、新しい会話）」の印を置く（日付は今回の会話の始まりから見た言い方なので、会話の間は変わらず、依頼の読み直しは増えない）。2 日以上空いたときの最初の返事では「久しぶり」と触れさせる
- 体のリズム（`src/llm/body.rs`、`[body]`、既定 on。koewa-core だけ）: 眠気・空腹・話し疲れを時刻と今回の会話の長さから決め、いちばん強いもの（0.5 以上）を注で伝える（同じ種類は 20 分に 1 回）。空腹と話し疲れは koewa-suite の needs.py と同じ。眠気は人の睡眠の二過程モデルにした: 起きてから溜まる睡眠圧と、起きる 3.5 時間前がいちばん眠い体内時計、昼食のあとの山、起きた直後の寝ぼけ。`sleep_hour`（既定 0.5 = 0:30）を過ぎてから話しかけると「起こされた」寝ぼけ、寝る前から話し続けると夜更かしで眠くなる。とても眠いときは話し方も眠そうにする。寝ている時間は空腹を伝えない。ごはんの時刻（7:30・12:30・19:00）と言い方（「お昼のあと」「夜が遅くなって」）は昼に起きている人のものなので、昼に寝るような時刻にすると言い方が合わない
- 天気（`src/llm/weather.rs`、`[weather]`、既定 off。取り方は koewa-suite の weather.py と同じ）: [Open-Meteo](https://open-meteo.com)（API キー不要）から今の天気と 1 時間ごと・1 日ごとの予報を取り、話している時刻に合わせた注にする。「今の天気」は今からこの先 2 時間、「今日のこの後」と「明日」は雨や雪が降るか（何時ごろか）と、服装を決めるための最高・最低・体感の気温。夜中（5 時より前）の「明日」は、寝て起きたあとの日（暦の上では今日）にする。外に送るのは設定した緯度・経度だけ（小数 2 桁に丸める）。会話を始めたときに取り始め、30 分ごとに裏で取り直す（返答は通信を待たない。取れなければ 5 分後にもう一度。3 時間より古い天気は添えない）。`latitude`・`longitude` が無い・範囲外なら、設定を読むときにエラーにする
- 一日の区切り（`src/llm/timeline.rs`、koewa-core だけ）: 朝 5 時より前は前の日が「今日」。時刻の注（昨日・今日・明日の日付を添える）、前回の会話の言い方、記憶と出来事の日付、天気の「明日」、自分の一日で共通。寝たかどうかは見ない。保存済みの記憶の日付は書き換えない
- 自分の一日（`src/llm/own_day.rs`、`[talk] own_day`、既定 true。mood が要る。koewa-suite の own_day.py を移した）: 日（朝 5 時で変わる。koewa-suite は 4 時）ごとに 1 回、空き時間に LLM が朝・昼・夕方・夜の過ごし方を一文ずつ書き、心（psyche）の JSON に 3 日分取っておく。依頼には、その時刻までに過ぎた部分と前の日を「自分の過ごし方」として履歴の前に置く（変わるのは 7・12・17・20 時と書いたときだけ）。koewa-core だけ、「何か話して」と頼まれたらここから小さな出来事を話す、と注に足した
- 聞き返し（`src/stt/uncertain.rs`、`[talk] ask_back`、既定 true。koewa-core だけ）: Whisper が低い確率で選んだトークンを文字に戻し、前後の漢字・カタカナ・英数字までを 1 語にする（ひらがなだけの語は除く。1 発話で 3 語まで）。確率 0.1 未満の語があれば、返答の依頼に「聞き取りがあいまいだった。話に合わなければ『〇〇って言った？』と聞き返す」と注で添える。koewa-suite の会話の録音 523 発話で、0.1 未満の語は 15 語中 12 語が本当に聞き違いだった（拾ったのは発話の約 3%）。0.3 未満の語と確率はログに「聞き取りがあいまいな語」として出る（しきい値の見直し用）
- `[talk] own_views` のとき、「できないこと」のルールも入れる: ネットで調べられないので「調べてみるね」と言わない。注に無い天気・ニュースなどは当て推量で言わず、知らないと言う
- 会話を始めると、Whisper・TTS を読み込んでいる間に、システムプロンプトと読み込んだ履歴（約 3,300 トークン、6 秒）を先に読ませる。最初の返答の依頼が長く、先読みしないと最初の音まで 9 秒かかった
- `[llm] cpu_moe_layers` で、MoE の専門家を CPU に置く層の数を決められる（空なら全部）。RTX 3060 での実測（依頼 1,382 トークン）:

| CPU に置く層 | 生成（トークン/秒） | 依頼の処理（トークン/秒） | llama-server の VRAM | 起動 |
| --- | --- | --- | --- | --- |
| 全部（既定） | 21.2 | 531 | 2.6 GB | 23 秒 |
| 28 | 22.5 | 578 | 3.4 GB | 10 秒 |
| 24 | 24.6 | 671 | 5.1 GB | 8 秒 |
| 20 | 28.0 | 763 | 6.7 GB | 8 秒 |

12 GB の GPU では 24 が上限の目安（会話中の VRAM のピークが 10.6 GB）。20 以下は Whisper・TTS と合わせて載らない。

## PyTorch 版との一致を確かめる

参照用の Python 環境（torch・dacvae・transformers）と koewa-suite のチェックアウトが要る。

```bash
# 1. デコーダの重みを書き出す（weight_norm を畳み込んで safetensors に）
python -I tools/export_dacvae_decoder.py <koewa-suite> weights.pth dacvae_decoder.safetensors
# 2. 部品ごとの一致（ランダムな入力）
python -I tools/dump_rfdit_ref.py <koewa-suite> model.safetensors rfdit_ref.safetensors
python -I tools/export_dacvae_decoder.py <koewa-suite> weights.pth dacvae_decoder.safetensors rfdit_ref.safetensors
cargo run --release --example check_rfdit -- model.safetensors rfdit_ref.safetensors dacvae_decoder.safetensors
# 3. 文と参照音声で端から端まで（WAV を書く）
python -I tools/dump_e2e_ref.py <koewa-suite> model.safetensors weights.pth ref.wav "文" e2e_ref.safetensors python.wav
cargo run --release --example synth_e2e -- model.safetensors dacvae_decoder.safetensors e2e_ref.safetensors rust.wav
# 4. 正規化・トークン化・長さの予測（約 30 文。ID とフレーム数は完全一致するはず）
python -I tools/dump_frontend_ref.py <koewa-suite> model.safetensors weights.pth <声>.speaker.safetensors frontend_ref.json frontend_ref.safetensors
cargo run --release --example check_frontend -- model.safetensors dacvae_decoder.safetensors <tokenizer のフォルダ> <声>.speaker.safetensors frontend_ref.json frontend_ref.safetensors
# 5. 声紋のモデル（Python: kaldi-native-fbank と onnxruntime。koewa-suite は要らない）
uv run --no-project --with onnxruntime --with kaldi-native-fbank --with numpy --with soundfile --with scipy --with safetensors python -I tools/dump_speaker_ref.py voxceleb_resnet34_LM.onnx in.wav speaker_ref.safetensors
cargo run --release --example check_speaker -- voxceleb_resnet34_LM.onnx speaker_ref.safetensors
```

## RTX 3060（Windows）で速度と VRAM を測る

要るもの: [CUDA Toolkit 12.x](https://developer.nvidia.com/cuda-downloads)、Visual Studio Build Tools（C++）、Rust。

- CUDA Toolkit は部品だけ入れる。インストーラを全部入りの silent で走らせると、同梱のドライバ・ShadowPlay の置き換えで失敗することがある（0xe0e00000）。
  `cuda_12.4.1_551.78_windows.exe -s nvcc_12.4 cudart_12.4 cublas_12.4 cublas_dev_12.4 curand_12.4 curand_dev_12.4 nvrtc_12.4 nvrtc_dev_12.4 visual_studio_integration_12.4 -n`
- ビルドは VS の `vcvars64.bat` を通したシェルで行う（nvcc が `cl.exe` を使う）。
  VS 2022 17.10 以降の MSVC は CUDA 12.4 の対応範囲より新しいので `$env:NVCC_APPEND_FLAGS="-allow-unsupported-compiler -Xcompiler=/MD"` にする。
  `-Xcompiler=/MD` は、candle-kernels の libmoe.a を onnxruntime.lib（声紋）と同じ動的な CRT にそろえるため（無いと exe のリンクで LNK2038）
- `--features cudnn` にするとデコードがさらに速い（下の表）。[cuDNN 9.21](https://developer.download.nvidia.com/compute/cudnn/redist/cudnn/windows-x86_64/)（candle 0.9.2 の cudarc が 9.21 の API を使う）の
  cuda12 のアーカイブを展開し、`CUDNN_PATH` と `CUDNN_LIB` にそのフォルダ、`PATH` に `bin\x64` を足す。

RTX 3060・8 ステップ・デコーダ fp32 での計測（5 回の中央値。2026-11-28）。
VRAM は実行中の nvidia-smi の使用量の、実行前からの増分の最大（CUDA の確保分を含む）。cudnn の行の時間は PR #5（デコーダ）のあとに測り直した値、
VRAM と cuda の行はその前の値。PR #5 からは、合成で使った VRAM を `release_gpu_memory` を呼ぶまで持ったままにする。

3.32 秒の音声（「こんにちは。今日はいい天気ですね。」）:

| | サンプリング | デコード | 計 | RTF | VRAM |
| --- | --- | --- | --- | --- | --- |
| `--features cuda` f32 | 281 ms | 170 ms | 465 ms | 0.140 | 3133 MiB |
| `--features cuda` bf16 | 167 ms | 170 ms | 345 ms | 0.104 | 2252 MiB |
| `--features cudnn` f32 | 273 ms | 78 ms | 368 ms | 0.111 | 2775 MiB |
| `--features cudnn` bf16 | 174 ms | 79 ms | 260 ms | 0.078 | 1949 MiB |
| 参考: koewa-suite（PyTorch）bf16 | 241 ms | 62 ms | 約 325 ms | 約 0.10 | – |

13.4 秒の音声（4 文）:

| | サンプリング | デコード | 計 | RTF | VRAM |
| --- | --- | --- | --- | --- | --- |
| `--features cuda` f32 | 854 ms | 689 ms | 1555 ms | 0.116 | 5662 MiB |
| `--features cuda` bf16 | 422 ms | 676 ms | 1107 ms | 0.083 | 4756 MiB |
| `--features cudnn` f32 | 826 ms | 293 ms | 1143 ms | 0.085 | 4274 MiB |
| `--features cudnn` bf16 | 423 ms | 299 ms | 726 ms | 0.054 | 3423 MiB |
| 参考: koewa-suite（PyTorch）fp32 | 839 ms | 264 ms | 1103 ms | 0.082 | 4536 MiB |
| 参考: koewa-suite（PyTorch）bf16 | 405 ms | 267 ms | 672 ms | 0.050 | 3505 MiB |

```powershell
# 1. koewa-suite の環境で参照の入力を作る（重みは HF のキャッシュにあるものを指す）
cd <koewa-suite>
$env:PYTHONUTF8=1
uv run --no-sync python -m pip install transformers  # 入っていなければ
uv run --no-sync python <koewa-core>\tools\export_dacvae_decoder.py . <weights.pth> <koewa-core>\outputs\dacvae_decoder.safetensors
uv run --no-sync python <koewa-core>\tools\dump_e2e_ref.py . <model.safetensors> <weights.pth> <参照.wav> "こんにちは。今日はいい天気ですね。" <koewa-core>\outputs\e2e_ref.safetensors <koewa-core>\outputs\python.wav

# 2. CUDA 版をビルドして測る（3060 は compute capability 8.6）
cd <koewa-core>
$env:CUDA_COMPUTE_CAP=86
cargo run --release --features cuda --example bench_tts -- --device cuda --dtype bf16 --runs 5 `
    <model.safetensors> outputs\dacvae_decoder.safetensors outputs\e2e_ref.safetensors outputs\bench.wav
# 一致の確認は --dtype f32。差の平均が 1e-5 台なら正しい。最大は参照音声によって 1e-4〜1e-3 台になる
# （cache/bench/talk_turns の音声では CPU 8.1e-4・CUDA 2.5e-3、平均はどちらも 2e-5 程度）
```

出るもの: 段ごとの時間（条件・サンプリング・デコード）、RTF（音声1秒あたりの生成時間）、読み込み前後と合成後の VRAM。
VRAM は他のプロセスの分も含む（nvidia-smi と同じ見え方）。
