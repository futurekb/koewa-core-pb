//! 返答を作る LLM。既定は llama-server（gemma4 26B の専門家を RAM に置き、VRAM を約 2.5 GB に抑える）。
//! - chat: 依頼の型と、サーバの違いを隠すトレイト（ChatBackend）
//! - http: 手元のサーバとの HTTP と取り消し
//! - llama・llama_server: llama-server への依頼（先読みあり）と、起動・停止
//! - ollama: Ollama への依頼
//! - prompt: システムプロンプトと依頼のメッセージ（koewa-suite の companion.py から）
//! - marks: 返答に付く感情の印（[[fear]]／[[sad]]。emotion_marks.py の移植）
//! - memory: 記憶の整理（会話から覚える。companion.py の _glean_batch から）
//! - concepts: 概念と関係の取り出し（連想のネットワーク。koewa-core だけ。#105 Stage 2）
//! - mirror: 相手の呼び方・口癖に寄せる注（覚えた語彙から。koewa-core だけ。#105 Stage 4）
//! - forgetting: 記憶の強さと薄れ方（忘却曲線。psyche の思い出と facts で共有。#105 Stage 3）
//! - body: 体のリズム（眠気・空腹・話し疲れ。needs.py を土台に、眠気を二過程モデルに。koewa-core だけ）
//! - psyche: 心（気質・気分・相手との距離。psyche.py の気分と絆の部分）
//! - timeline: 時間の流れの注（前回の会話はいつか・今回の会話はいつからか。koewa-core だけ）
pub mod body;
pub mod chat;
pub mod concepts;
pub mod forgetting;
pub mod http;
pub mod llama;
pub mod llama_server;
pub mod marks;
pub mod memory;
pub mod mirror;
pub mod ollama;
pub mod own_day;
pub mod persona_guard;
pub mod prompt;
pub mod psyche;
pub mod timeline;
pub mod weather;
