//! GPT-SoVITS v2/v2ProPlus 仅推理服务（Rust + ONNX Runtime）
use std::sync::{Arc, Mutex};

use gpt_sovits_rs::api::{router, AppState};
use gpt_sovits_rs::ar::ArModel;
use gpt_sovits_rs::frontend::FrontendClient;
use gpt_sovits_rs::sovits::SoVitsDecoder;

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    env_logger::init();
    let ar = Arc::new(Mutex::new(ArModel::new(
        "../REFACTOR_ASSETS/onnx/ar_prompt.onnx",
        "../REFACTOR_ASSETS/onnx/ar_step.onnx",
        512, 16, 1024,
    )?));
    let sovits = Arc::new(Mutex::new(SoVitsDecoder::new(
        "../REFACTOR_ASSETS/onnx/sovits_decode.onnx",
    )?));
    let state = AppState {
        frontend: FrontendClient::new("http://127.0.0.1:9881"),
        ar,
        sovits,
        ref_cache: std::sync::Arc::new(std::sync::Mutex::new(std::collections::HashMap::new())),
        model_dir: String::new(),
    };
    let app = router(state);
    let addr = "127.0.0.1:9880";
    println!("gpt_sovits_rs listening on http://{addr}");
    let listener = tokio::net::TcpListener::bind(&addr).await?;
    axum::serve(listener, app).await?;
    Ok(())
}
