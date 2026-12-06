//! 文字起こし（Whisper。large-v3-turbo を想定）。faster-whisper を使う koewa-suite と同じ前処理・デコードの手順にする。
//! - preprocess: 高域通過と音量をそろえる
//! - mel: 対数メルスペクトログラム
//! - whisper: モデル（エンコーダ・デコーダ）
//! - tokens: トークン化と特殊トークン
//! - decode: 1 つの窓のデコード（ビームサーチ・温度でのやり直し）
//! - transcribe: 発話 1 つの文字起こし（窓を進める・信頼度・2 回目）
//! - hallucination: 幻覚（無音の上の決まり文句など）の判定
//! - hotwords: 語彙（人格の名前と相手の呼び名）と、その書き写しの判定
//! - uncertain: 聞き取りがあいまいな語（トークンの確率が低い所）
pub mod decode;
pub mod hallucination;
pub mod hotwords;
pub mod mel;
pub mod preprocess;
pub mod tokens;
pub mod transcribe;
pub mod uncertain;
pub mod whisper;
