//! GPT-SoVITS v2/v2ProPlus 仅推理服务（Rust + ONNX Runtime）
//! 用法: gpt_sovits_rs.exe [v2|v2ProPlus]
use std::sync::{Arc, Mutex};

use gpt_sovits_rs::api::{router, AppState};
use gpt_sovits_rs::ar::ArModel;
use gpt_sovits_rs::frontend::FrontendClient;
use gpt_sovits_rs::sovits::SoVitsDecoder;

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    env_logger::init();
    let version = std::env::args().nth(1).unwrap_or_else(|| "v2ProPlus".to_string());
    let (ar_dir, sovits_file) = if version == "v2" {
        ("../REFACTOR_ASSETS/onnx_v2", "../REFACTOR_ASSETS/onnx/sovits_decode_v2.onnx")
    } else {
        ("../REFACTOR_ASSETS/onnx", "../REFACTOR_ASSETS/onnx/sovits_decode.onnx")
    };
    println!("loading version={version} ar_dir={ar_dir} sovits={sovits_file}");
    let ar = Arc::new(Mutex::new(ArModel::new(
        &format!("{ar_dir}/ar_prompt.onnx"),
        &format!("{ar_dir}/ar_step.onnx"),
        512, 16, 1024,
    )?));
    let sovits = Arc::new(Mutex::new(SoVitsDecoder::new(sovits_file)?));
    // Rust 参考特征模型（hubert+extract_latent+eres2net ONNX；仅 v2ProPlus）
    let ref_model = if version == "v2ProPlus" {
        Some(Arc::new(Mutex::new(
            gpt_sovits_rs::ref_feat::RefFeatureModel::new("../REFACTOR_ASSETS/onnx")?,
        )))
    } else {
        None
    };
    let state = AppState {
        frontend: FrontendClient::new("http://127.0.0.1:9881"),
        ar,
        sovits,
        ref_cache: std::sync::Arc::new(std::sync::Mutex::new(std::collections::HashMap::new())),
        prompt_cache: std::sync::Arc::new(std::sync::Mutex::new(std::collections::HashMap::new())),
        model_dir: String::new(),
        version: version.clone(),
        ref_model,
    };
    let app = router(state);
    let addr = "127.0.0.1:9880";
    println!("gpt_sovits_rs listening on http://{addr} (version={version})");
    let listener = tokio::net::TcpListener::bind(&addr).await?;
    axum::serve(listener, app).await?;
    Ok(())
}
