//! GPT-SoVITS v2/v2ProPlus 仅推理服务（Rust + ONNX Runtime）
//! 用法:
//!   gpt_sovits_rs.exe [v2|v2ProPlus] [--models-dir <dir>]
//!   --models-dir: 模型根目录（默认 "models"，即工作区布局）。release 包可用它指向外部模型目录，
//!                 例如: gpt_sovits_rs.exe v2ProPlus --models-dir E:\path\to\models
//! 并发推理靠模型会话池（TTS_INSTANCES 控制实例数，默认 2，范围 1..=4）
use std::sync::{Arc, Mutex};

use gpt_sovits_rs::api::{router, AppState};
use gpt_sovits_rs::ar::ArModel;
use gpt_sovits_rs::frontend::FrontendClient;
use gpt_sovits_rs::pool::ModelPool;
use gpt_sovits_rs::sovits::SoVitsDecoder;

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    env_logger::init();
    let args: Vec<String> = std::env::args().skip(1).collect();
    // 解析 [version] / --models-dir <dir> / --verbose <0|1|2|3>
    let mut version = "v2ProPlus".to_string();
    let mut models_dir = "models".to_string();
    let mut verbose = 0u8;
    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--models-dir" | "-m" => {
                i += 1;
                if i < args.len() {
                    models_dir = args[i].trim_end_matches(['/', '\\']).to_string();
                }
            }
            s if s.starts_with("--models-dir=") => {
                models_dir = s.trim_start_matches("--models-dir=").trim_end_matches(['/', '\\']).to_string();
            }
            "--verbose" | "-v" => {
                i += 1;
                if i < args.len() {
                    verbose = args[i].parse().unwrap_or(0);
                }
            }
            s if s.starts_with("--verbose=") => {
                verbose = s.trim_start_matches("--verbose=").parse().unwrap_or(0);
            }
            s if !s.starts_with("--") => {
                version = s.to_string();
            }
            _ => {}
        }
        i += 1;
    }
    gpt_sovits_rs::debug_log::set_log_level(verbose.clamp(0, 3));
    if verbose > 0 {
        println!("debug log level: {verbose}");
    }
    let onnx_dir = format!("{models_dir}/onnx");
    let onnx_v2_dir = format!("{models_dir}/onnx_v2");
    let n_inst: usize = std::env::var("TTS_INSTANCES")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(2)
        .clamp(1, 4);
    let (ar_dir, sovits_file) = if version == "v2" {
        (onnx_v2_dir.clone(), format!("{onnx_dir}/sovits_decode_v2.onnx"))
    } else {
        (onnx_dir.clone(), format!("{onnx_dir}/sovits_decode.onnx"))
    };
    // P0：KV 原生布局（AR_MODEL_NKV=1 时用 ar_step_nkv.onnx，prompt 保持 3D，Rust 边界转换）
    // P3：fused attention（AR_MODEL_P3=1 时用 ar_step_p3.onnx，固定 MAXL KV + custom op）
    let nkv = std::env::var("AR_MODEL_NKV").map(|v| v == "1").unwrap_or(false);
    let p3 = std::env::var("AR_MODEL_P3").map(|v| v == "1").unwrap_or(false);
    let step_file = if p3 {
        format!("{ar_dir}/ar_step_p3.onnx")
    } else if nkv {
        format!("{ar_dir}/ar_step_nkv.onnx")
    } else {
        format!("{ar_dir}/ar_step.onnx")
    };
    println!("loading version={version} models_dir={models_dir} ar_dir={ar_dir} sovits={sovits_file} instances={n_inst} nkv={nkv} p3={p3}");
    let mut ars = Vec::with_capacity(n_inst);
    for _ in 0..n_inst {
        ars.push(ArModel::new(
            &format!("{ar_dir}/ar_prompt.onnx"),
            &step_file,
            512, 16, 1024,
        )?);
    }
    let ar = Arc::new(ModelPool::new(ars));
    let mut sovs = Vec::with_capacity(n_inst);
    for _ in 0..n_inst {
        sovs.push(SoVitsDecoder::new(&sovits_file)?);
    }
    let sovits = Arc::new(ModelPool::new(sovs));
    // P5：启动预热 —— ORT 首次 run 会做图优化/arena/kernel 选择（实测首段 SoVITS 3184→~1400ms，
    // AR 首段 1201→~400ms），把一次性初始化移到启动阶段，避免第一个请求被拖慢。
    // 注意：main 已在 tokio runtime 内，不能用 block_on(acquire)，用同步 for_each_sync。
    {
        let t0 = std::time::Instant::now();
        let mut n_ar = 0usize;
        let mut n_sov = 0usize;
        ar.for_each_sync(|m| { if m.warmup().is_ok() { n_ar += 1; } });
        sovits.for_each_sync(|m| { if m.warmup().is_ok() { n_sov += 1; } });
        println!("warmup done: ar={n_ar} sovits={n_sov} in {:.1}s", t0.elapsed().as_secs_f64());
    }
    // Rust 参考特征模型（hubert+extract_latent+eres2net ONNX；仅 v2ProPlus）
    let ref_model = if version == "v2ProPlus" {
        Some(Arc::new(Mutex::new(
            gpt_sovits_rs::ref_feat::RefFeatureModel::new(&onnx_dir)?,
        )))
    } else {
        None
    };
    // Rust 文本特征模型（BERT ONNX + jieba + G2PW）
    let text_model: Option<Arc<gpt_sovits_rs::text_model::TextModel>> = if version.contains("v2ProPlus") || version.contains("v2pro") {
        match gpt_sovits_rs::text_model::TextModel::load(
            &format!("{models_dir}/g2pw"),
            &format!("{models_dir}/jieba_export"),
            &format!("{models_dir}/tokenizer/tokenizer.json"),
            &format!("{onnx_dir}/bert_zh.onnx"),
        ) {
            Ok(tm) => Some(Arc::new(tm)),
            Err(e) => { println!("text model load fail: {e}"); None }
        }
    } else { None };

    let state = AppState {
        frontend: FrontendClient::new("http://127.0.0.1:9881"),
        ar,
        sovits,
        ref_cache: std::sync::Arc::new(std::sync::Mutex::new(gpt_sovits_rs::lru::LruCache::new(64))),
        prompt_cache: std::sync::Arc::new(std::sync::Mutex::new(gpt_sovits_rs::lru::LruCache::new(64))),
        model_dir: models_dir.clone(),
        version: version.clone(),
        verbose,
        ref_model,
        text_model,
    };
    if !version.contains("v2ProPlus") && !version.contains("v2pro") {
        println!("警告: 文本特征 Rust 化仅支持 v2ProPlus; {version} 使用 Python /text");
    }
    let app = router(state);
    let addr = "127.0.0.1:9880";
    println!("gpt_sovits_rs listening on http://{addr} (version={version})");
    let listener = tokio::net::TcpListener::bind(&addr).await?;
    axum::serve(listener, app).await?;
    Ok(())
}
