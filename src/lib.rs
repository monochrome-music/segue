pub mod align;
pub mod analysis;
pub mod dsp;
pub mod ffi;
pub mod features;
pub mod key;
pub mod loudness;
pub mod plan;
pub mod render;
pub mod resample;
pub mod rhythm;
pub mod serial;
pub mod stretch;
pub mod structure;
pub mod util;

#[cfg(not(target_arch = "wasm32"))]
pub mod sim;
#[cfg(not(target_arch = "wasm32"))]
pub mod synth;
#[cfg(not(target_arch = "wasm32"))]
pub mod wav;

pub use analysis::{Analysis, Analyzer, ANALYSIS_VERSION};
