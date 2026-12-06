//! speexdsp（vendor/speexdsp）のエコー除去と前処理をビルドする。libclang・cmake は使わず、cc で直接コンパイルする。

use std::path::Path;

/// ビルドする C のソース（vendor/speexdsp/libspeexdsp の中）
const SOURCES: &[&str] = &["mdf.c", "preprocess.c", "fftwrap.c", "smallft.c", "filterbank.c"];

fn main() {
    let root = Path::new("vendor/speexdsp");
    let lib = root.join("libspeexdsp");
    let mut build = cc::Build::new();
    build
        .include(root.join("include"))
        .include(&lib)
        // win32/config.h と同じ既定: 浮動小数点・smallft
        .define("FLOATING_POINT", None)
        .define("USE_SMALLFT", None)
        .define("EXPORT", Some(""))
        .warnings(false);
    for s in SOURCES {
        build.file(lib.join(s));
    }
    build.compile("speexdsp");
    println!("cargo:rerun-if-changed=vendor/speexdsp");
    println!("cargo:rerun-if-changed=build.rs");
}
