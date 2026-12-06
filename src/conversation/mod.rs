//! 会話モード: マイク → 区切り → Whisper → LLM → TTS → スピーカー。
//! - talk: 会話の制御（マイクとスピーカーを持つスレッド）
//! - gpu: Whisper と TTS を持つスレッド
//! - llm: 返答と先読みを頼むスレッド
//! - text: 返答の文を読み上げ向けに整える
//!
//! TTS と LLM は同じ鍵（gen_lock）を取らないと生成できない（同じ GPU で同時に生成させない）。
pub mod gpu;
pub mod llm;
pub mod talk;
pub mod text;
