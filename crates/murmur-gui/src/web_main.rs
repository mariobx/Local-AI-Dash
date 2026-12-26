#![forbid(unsafe_code)]

//! Entry point of the browser build, served by `murmurd` at `/app/`.

#[cfg(target_arch = "wasm32")]
extern crate rust_glass_web as rust_glass;

#[cfg(target_arch = "wasm32")]
fn main() -> Result<(), String> {
    use murmur_core::AppConfig;
    use murmur_gui::{MurmurApp, platform};
    use rust_glass::{Options, run};

    console_error_panic_hook::set_once();
    let origin = platform::page_origin().ok_or("the page has no address")?;
    let app = MurmurApp::connected_to(AppConfig::default(), origin);
    // Browsers have no system fonts, so the page brings its own.
    let fonts = [
        &include_bytes!("../assets/fonts/DejaVuSans.ttf")[..],
        include_bytes!("../assets/fonts/DejaVuSans-Bold.ttf"),
        include_bytes!("../assets/fonts/DejaVuSansMono.ttf"),
        include_bytes!("../assets/fonts/DejaVuSansMono-Bold.ttf"),
    ];
    let options = Options {
        title: "Murmur".into(),
        fonts: fonts.iter().map(|f| f.to_vec()).collect(),
        ..Default::default()
    };
    run(options, app)
}

#[cfg(not(target_arch = "wasm32"))]
fn main() {
    eprintln!("murmur-web only runs in a browser; build it with scripts/build-web.sh");
}
