//! Text to speech with Qwen3-TTS: text in, .wav out.

#[cfg(any(feature = "cuda", feature = "gpu"))]
mod app;

#[cfg(any(feature = "cuda", feature = "gpu"))]
fn main() -> anyhow::Result<()> {
    app::main()
}

#[cfg(not(any(feature = "cuda", feature = "gpu")))]
fn main() {
    eprintln!("amafloat-tts needs a CUDA or Vulkan build");
    std::process::exit(1);
}
