#![forbid(unsafe_code)]

#[cfg(target_arch = "wasm32")]
extern crate rust_glass_web as rust_glass;

pub mod app;
pub mod brands;
pub mod charts;
#[cfg(not(target_arch = "wasm32"))]
pub mod cli;
pub mod client;
pub mod fleet_strip;
pub mod platform;
pub mod tabs;
pub mod theme;
pub mod wizard;

pub use app::MurmurApp;
pub use brands::{BrandIconKey, BrandTextureAtlas};
pub use client::{ClientCommand, DaemonClientHandle, LiveDataState, NodeTarget};
pub use theme::AccentPreset;
pub use wizard::decode_murmur_logo_rgba;
