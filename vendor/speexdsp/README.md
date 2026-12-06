# speexdsp（一部）

回り込みの除去（`src/audio/aec.rs`）に使う、SpeexDSP のエコー除去と前処理だけを取り込んだもの。`build.rs` が `cc` でビルドする。

- 版: SpeexDSP 1.2.1
- 取得元: https://downloads.xiph.org/releases/speex/speexdsp-1.2.1.tar.gz
- SHA-256（tar.gz）: `8c777343e4a6399569c72abc38a95b24db56882c83dbdb6c6424a5f4aeb54d3d`（公式の SHA256SUMS.txt と一致）
- ライセンス: BSD（`COPYING`）

取り込んだファイルは手を入れていない。`include/speex/speexdsp_config_types.h` だけは、configure が作るものの代わりに手で書いた。
浮動小数点・FFT は smallft（win32/config.h と同じ既定）でビルドする。
