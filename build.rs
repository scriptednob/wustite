//! Cargo build-script hook for embedding Wustite's Windows executable icon.
//!
//! Windows targets need the `.ico` file compiled into the executable's resources;
//! other targets skip this step. Configure this file as the package build script,
//! then run `cargo build --release` to embed `assets/wustite.ico`.

fn main() {
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("windows") {
        let mut res = winres::WindowsResource::new();
        res.set_icon("assets/wustite.ico");
        res.compile().expect("failed to embed Windows icon");
    }
}
