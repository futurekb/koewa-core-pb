//! Embeds the app icon (assets/koewa.ico) into koewa.exe on Windows.

fn main() {
    println!("cargo:rerun-if-changed=koewa.rc");
    println!("cargo:rerun-if-changed=assets/koewa.ico");
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("windows") {
        embed_resource::compile("koewa.rc", embed_resource::NONE).manifest_required().expect("koewa.rc をリソースに入れられない（rc.exe が要る）");
    }
}
