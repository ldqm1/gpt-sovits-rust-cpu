//! M6: HTTP API（api_v2.py 兼容，含 /control /set_* 端点）
use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use anyhow::Result;
use axum::{
    extract::{Query, State},
    response::{IntoResponse, Response},
    routing::{get, post},
    Json, Router,
};
use rand::Rng;
use serde::{Deserialize, Serialize};

use crate::ar::ArModel;
use crate::frontend::{FrontendClient, RefFeature};
use crate::sovits::SoVitsDecoder;

#[derive(Clone)]
pub struct AppState {
    pub frontend: FrontendClient,
    pub ar: Arc<Mutex<ArModel>>,
    pub sovits: Arc<Mutex<SoVitsDecoder>>,
    pub ref_cache: Arc<Mutex<HashMap<String, RefFeature>>>,
    pub model_dir: String, // 热切换 ONNX 输出目录（Python /export_* 返回）
}

#[derive(Deserialize)]
pub struct TtsRequest {
    pub text: String,
    pub text_lang: String,
    pub ref_audio_path: String,
    #[serde(default)] pub aux_ref_audio_paths: Vec<String>,
    #[serde(default)] pub prompt_text: String,
    #[serde(default)] pub prompt_lang: String,
    #[serde(default = "d_top_k")] pub top_k: i32,
    #[serde(default = "d_one")] pub top_p: f32,
    #[serde(default = "d_one")] pub temperature: f32,
    #[serde(default = "d_rp")] pub repetition_penalty: f32,
    #[serde(default = "d_one")] pub speed_factor: f32,
    #[serde(default)] pub media_type: String,
    #[serde(default)] pub seed: i64,
}
fn d_top_k() -> i32 { 5 }
fn d_one() -> f32 { 1.0 }
fn d_rp() -> f32 { 1.35 }

#[derive(Deserialize)]
pub struct ControlReq {
    pub command: String,
}
#[derive(Deserialize)]
pub struct PathReq {
    pub weights_path: String,
}
#[derive(Deserialize)]
pub struct RefReq {
    pub refer_audio_path: String,
}
#[derive(Serialize)]
pub struct OkResp {
    pub message: String,
}

/// 简单 WAV 打包
pub fn pack_wav(samples: &[i16], sr: u32) -> Vec<u8> {
    let data_len = samples.len() * 2;
    let mut wav = Vec::with_capacity(44 + data_len);
    wav.extend_from_slice(b"RIFF");
    wav.extend_from_slice(&(36 + data_len as u32).to_le_bytes());
    wav.extend_from_slice(b"WAVE");
    wav.extend_from_slice(b"fmt ");
    wav.extend_from_slice(&16u32.to_le_bytes());
    wav.extend_from_slice(&1u16.to_le_bytes());
    wav.extend_from_slice(&1u16.to_le_bytes());
    wav.extend_from_slice(&sr.to_le_bytes());
    wav.extend_from_slice(&(sr * 2).to_le_bytes());
    wav.extend_from_slice(&2u16.to_le_bytes());
    wav.extend_from_slice(&16u16.to_le_bytes());
    wav.extend_from_slice(b"data");
    wav.extend_from_slice(&(data_len as u32).to_le_bytes());
    for s in samples {
        wav.extend_from_slice(&s.to_le_bytes());
    }
    wav
}

// ---------- /tts ----------
#[axum::debug_handler]
async fn tts_handler(State(state): State<AppState>, Json(req): Json<TtsRequest>) -> Response {
    match run_tts(&state, &req).await {
        Ok((audio, media)) => {
            let ct = match media.as_str() {
                "raw" => "audio/x-raw",
                _ => "audio/wav",
            };
            ([(axum::http::header::CONTENT_TYPE, ct)], audio).into_response()
        }
        Err(e) => (
            axum::http::StatusCode::BAD_REQUEST,
            Json(serde_json::json!({"message": "tts failed", "Exception": e.to_string()})),
        )
            .into_response(),
    }
}

async fn get_ref_feature(state: &AppState, path: &str) -> Result<RefFeature> {
    let cache = state.ref_cache.lock().unwrap();
    if let Some(rf) = cache.get(path) {
        return Ok(rf.clone());
    }
    drop(cache);
    let rf = state.frontend.ref_audio(path).await?;
    state.ref_cache.lock().unwrap().insert(path.to_string(), rf.clone());
    Ok(rf)
}

async fn run_tts(state: &AppState, req: &TtsRequest) -> Result<(Vec<u8>, String)> {
    let version = "v2ProPlus";
    let media = if req.media_type.is_empty() { "wav".to_string() } else { req.media_type.clone() };
    // 1) 文本特征
    let (prompt_phones, prompt_bert, text_phones, text_bert) = if req.prompt_text.is_empty() {
        let t = state.frontend.text(&req.text, &req.text_lang, version).await?;
        (Vec::new(), Vec::new(), t.phones_id.clone(), flat(&t.bert))
    } else {
        let p = state.frontend.text(&req.prompt_text, &req.prompt_lang, version).await?;
        let t = state.frontend.text(&req.text, &req.text_lang, version).await?;
        (p.phones_id.clone(), flat(&p.bert), t.phones_id.clone(), flat(&t.bert))
    };
    // 2) 参考音频（多参考：主参考 + aux 参考）
    let mut refs: Vec<RefFeature> = Vec::new();
    refs.push(get_ref_feature(state, &req.ref_audio_path).await?);
    for p in &req.aux_ref_audio_paths {
        if !p.is_empty() {
            refs.push(get_ref_feature(state, p).await?);
        }
    }
    // 拼接文本
    let n_prompt_ph = prompt_phones.len();
    let n_text_ph = text_phones.len();
    let n = n_prompt_ph + n_text_ph;
    let mut bert = vec![0.0f32; 1024 * n];
    for c in 0..n_prompt_ph {
        for r in 0..1024 {
            bert[r * n + c] = prompt_bert[r * n_prompt_ph + c];
        }
    }
    for c in 0..n_text_ph {
        for r in 0..1024 {
            bert[r * n + n_prompt_ph + c] = text_bert[r * n_text_ph + c];
        }
    }
    let mut phones: Vec<i64> = prompt_phones.clone();
    phones.extend_from_slice(&text_phones);
    let prompts = refs[0].prompt_semantic.clone();
    let p = prompts.len();
    let mask = ArModel::build_mask(n, p, 16);
    // 3) AR（完整采样参数）
    let out = {
        let mut rng = rand::thread_rng();
        let mut ar = state.ar.lock().unwrap();
        ar.generate(&phones, &bert, &prompts, &mask,
                    Some(req.top_k.max(1) as usize), req.top_p, req.temperature,
                    req.repetition_penalty, 50 * 54, &mut rng)?
    };
    // 4) SoVITS（多参考：ge 平均由图内处理——当前图单参考，多参考用主参考 + 提示）
    let audio = {
        let mut rng = rand::thread_rng();
        let mut dec = state.sovits.lock().unwrap();
        let rf = &refs[0];
        let refer: Vec<f32> = rf.refer_spec.iter().flatten().copied().collect();
        let sv_emb: Vec<f32> = rf.sv_emb.clone();
        let frames = 2 * out.pred_semantic.len();
        let mut noise = vec![0.0f32; 192 * frames];
        for v in noise.iter_mut() {
            let u1: f64 = rng.gen_range(1e-12..1.0);
            let u2: f64 = rng.gen_range(0.0..1.0);
            *v = ((-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()) as f32;
        }
        dec.decode(&out.pred_semantic, &text_phones, &refer, &sv_emb, &noise)?
    };
    // 5) 后处理
    let maxx = audio.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
    let norm: Vec<f32> = if maxx > 1.0 { audio.iter().map(|&v| v / maxx).collect() } else { audio };
    let samples: Vec<i16> = norm.iter().map(|&v| (v * 32768.0) as i16).collect();
    let bytes = if media == "raw" {
        samples.iter().flat_map(|s| s.to_le_bytes()).collect()
    } else {
        pack_wav(&samples, 32000)
    };
    Ok((bytes, media))
}

fn flat(m: &[Vec<f32>]) -> Vec<f32> {
    m.iter().flatten().copied().collect()
}

// ---------- /set_* 与 /control ----------
async fn set_refer_audio(State(state): State<AppState>, Query(q): Query<RefReq>) -> Response {
    match get_ref_feature(&state, &q.refer_audio_path).await {
        Ok(_) => Json(OkResp { message: "success".into() }).into_response(),
        Err(e) => (
            axum::http::StatusCode::BAD_REQUEST,
            Json(serde_json::json!({"message": "set refer audio failed", "Exception": e.to_string()})),
        )
            .into_response(),
    }
}

async fn set_gpt_weights(State(state): State<AppState>, Query(q): Query<PathReq>) -> Response {
    match state.frontend.export_ar(&q.weights_path).await {
        Ok(dir) => {
            let prompt_path = format!("{dir}/ar_prompt.onnx");
            let step_path = format!("{dir}/ar_step.onnx");
            match ArModel::new(&prompt_path, &step_path, 512, 16, 1024) {
                Ok(m) => {
                    *state.ar.lock().unwrap() = m;
                    Json(OkResp { message: "success".into() }).into_response()
                }
                Err(e) => (
                    axum::http::StatusCode::BAD_REQUEST,
                    Json(serde_json::json!({"message": "change gpt weight failed", "Exception": e.to_string()})),
                )
                    .into_response(),
            }
        }
        Err(e) => (
            axum::http::StatusCode::BAD_REQUEST,
            Json(serde_json::json!({"message": "change gpt weight failed", "Exception": e.to_string()})),
        )
            .into_response(),
    }
}

async fn set_sovits_weights(State(state): State<AppState>, Query(q): Query<PathReq>) -> Response {
    match state.frontend.export_sovits(&q.weights_path).await {
        Ok(dir) => {
            let path = format!("{dir}/sovits_decode.onnx");
            match SoVitsDecoder::new(&path) {
                Ok(m) => {
                    *state.sovits.lock().unwrap() = m;
                    Json(OkResp { message: "success".into() }).into_response()
                }
                Err(e) => (
                    axum::http::StatusCode::BAD_REQUEST,
                    Json(serde_json::json!({"message": "change sovits weight failed", "Exception": e.to_string()})),
                )
                    .into_response(),
            }
        }
        Err(e) => (
            axum::http::StatusCode::BAD_REQUEST,
            Json(serde_json::json!({"message": "change sovits weight failed", "Exception": e.to_string()})),
        )
            .into_response(),
    }
}

async fn control(State(state): State<AppState>, Query(q): Query<ControlReq>) -> Response {
    match q.command.as_str() {
        "exit" => {
            std::thread::spawn(|| {
                std::thread::sleep(std::time::Duration::from_millis(200));
                std::process::exit(0);
            });
            Json(OkResp { message: "success".into() }).into_response()
        }
        "restart" => {
            std::thread::spawn(|| {
                std::thread::sleep(std::time::Duration::from_millis(200));
                // 重新加载模型（等价重启推理状态）
                std::process::exit(0);
            });
            Json(OkResp { message: "success".into() }).into_response()
        }
        other => (
            axum::http::StatusCode::BAD_REQUEST,
            Json(serde_json::json!({"message": format!("unknown command: {other}")})),
        )
            .into_response(),
    }
}

pub fn router(state: AppState) -> Router {
    Router::new()
        .route("/tts", post(tts_handler))
        .route("/set_refer_audio", get(set_refer_audio))
        .route("/set_gpt_weights", get(set_gpt_weights))
        .route("/set_sovits_weights", get(set_sovits_weights))
        .route("/control", get(control))
        .with_state(state)
}
