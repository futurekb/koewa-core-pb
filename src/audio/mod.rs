//! 音声の入出力: マイク・スピーカー（cpal）、回り込みの除去、WAV の読み書き、サンプルレートの変換。
pub mod aec;
pub mod devices;
pub mod input;
pub mod level;
pub mod output;
pub mod resample;
pub mod stretch;
pub mod wav;
