//! 会話のターン: マイクの音の区切り、言い終わりの判定、ターンの状態、割り込みの判定、返答の分け方。
//! どれも koewa-suite の規則を移したもので、音のデバイス・GPU・スレッドは持たない（時刻と音を渡すだけ）。
pub mod backchannel;
pub mod barge;
pub mod chunking;
pub mod endpoint;
pub mod manager;
pub mod prosody;
pub mod segmenter;
