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
    pub prompt_cache: Arc<Mutex<HashMap<String, (Vec<i64>, Vec<f32>)>>>, // prompt_text+lang+version -> (phones, bert flat)
    pub model_dir: String, // 热切换 ONNX 输出目录（Python /export_* 返回）
    pub version: String, // v2 / v2ProPlus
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
    #[serde(default)] pub streaming_mode: bool,
    #[serde(default = "d_batch")] pub batch_size: i32,
    #[serde(default = "d_cut5")] pub text_split_method: String,
}
fn d_batch() -> i32 { 1 }
fn d_cut5() -> String { "cut5".to_string() }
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


/// 文本切分（cut5 简化版：按标点切段）
fn split_text_cut5(text: &str) -> Vec<String> {
    let punds: &[char] = &['，', '。', '？', '！', '、', '：', '…', ',', '.', ';', '?', '!'];
    let chars: Vec<char> = text.chars().collect();
    let mut segs = Vec::new();
    let mut cur = String::new();
    for (i, &c) in chars.iter().enumerate() {
        cur.push(c);
        let is_dot_num = c == '.'
            && i > 0
            && i + 1 < chars.len()
            && chars[i - 1].is_ascii_digit()
            && chars[i + 1].is_ascii_digit();
        if punds.contains(&c) && !is_dot_num {
            if !cur.trim().is_empty() {
                segs.push(cur.clone());
            }
            cur.clear();
        }
    }
    if !cur.trim().is_empty() {
        segs.push(cur);
    }
    segs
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

/// 调 ffmpeg 将 PCM s16le 转码（aac/ogg），等价 api_v2.pack_aac/pack_ogg
fn transcode_ffmpeg(samples: &[i16], sr: u32, codec_args: &[&str]) -> anyhow::Result<Vec<u8>> {
    use std::io::Write;
    use std::process::{Command, Stdio};
    let mut pcm = Vec::with_capacity(samples.len() * 2);
    for s in samples {
        pcm.extend_from_slice(&s.to_le_bytes());
    }
    let ffmpeg = if std::process::Command::new("ffmpeg").arg("-version").output().map(|o| o.status.success()).unwrap_or(false) {
        "ffmpeg".to_string()
    } else {
        "../runtime/ffmpeg.exe".to_string()
    };
    let mut child = Command::new(ffmpeg)
        .args(["-f", "s16le", "-ar", &sr.to_string(), "-ac", "1", "-i", "pipe:0", "-vn"])
        .args(codec_args)
        .arg("pipe:1")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| anyhow::anyhow!("ffmpeg spawn: {e}"))?;
    // 写 stdin 在独立线程，避免与 stdout 读取死锁
    let mut stdin = child.stdin.take().ok_or_else(|| anyhow::anyhow!("no stdin"))?;
    let writer = std::thread::spawn(move || {
        let _ = stdin.write_all(&pcm);
        let _ = stdin.flush();
    });
    let out = child.wait_with_output()?;
    writer.join().map_err(|_| anyhow::anyhow!("stdin thread join failed"))?;
    anyhow::ensure!(out.status.success(), "ffmpeg failed: {}", String::from_utf8_lossy(&out.stderr));
    Ok(out.stdout)
}

// ---------- /tts ----------
#[axum::debug_handler]
async fn tts_handler(State(state): State<AppState>, Json(req): Json<TtsRequest>) -> Response {
    if req.streaming_mode {
        run_tts_streaming_handler(&state, &req).await
    } else {
        run_tts_handler(&state, &req).await
    }
}

async fn tts_get_handler(State(state): State<AppState>, Query(req): Query<TtsRequest>) -> Response {
    run_tts_handler(&state, &req).await
}

async fn run_tts_streaming_handler(state: &AppState, req: &TtsRequest) -> Response {
    if req.text.is_empty() {
        return (
            axum::http::StatusCode::BAD_REQUEST,
            Json(serde_json::json!({"message": "text is required"})),
        )
            .into_response();
    }
    if req.ref_audio_path.is_empty() {
        return (
            axum::http::StatusCode::BAD_REQUEST,
            Json(serde_json::json!({"message": "ref_audio_path is required"})),
        )
            .into_response();
    }
    match run_tts(state, req).await {
        Ok((audio_bytes, media)) => {
            // wav：第一个块发完整 header，后续块发 PCM；其余格式整体分块
            let (header, data) = if media == "wav" && audio_bytes.len() > 44 {
                (Some(audio_bytes[..44].to_vec()), audio_bytes[44..].to_vec())
            } else {
                (None, audio_bytes)
            };
            let ct = "audio/wav";
            let (tx, rx) = tokio::sync::mpsc::channel::<std::result::Result<axum::body::Bytes, std::io::Error>>(32);
            tokio::spawn(async move {
                if let Some(h) = header {
                    if tx.send(Ok(axum::body::Bytes::from(h))).await.is_err() { return; }
                }
                const CHUNK: usize = 6400; // 100ms @ 32kHz mono 16bit
                for c in data.chunks(CHUNK) {
                    if tx.send(Ok(axum::body::Bytes::copy_from_slice(c))).await.is_err() { return; }
                }
            });
            let stream = tokio_stream::wrappers::ReceiverStream::new(rx);
            ([(axum::http::header::CONTENT_TYPE, ct)], axum::body::Body::from_stream(stream)).into_response()
        }
        Err(e) => (
            axum::http::StatusCode::BAD_REQUEST,
            Json(serde_json::json!({"message": "tts failed", "Exception": e.to_string()})),
        )
            .into_response(),
    }
}

async fn run_tts_handler(state: &AppState, req: &TtsRequest) -> Response {
    if req.text.is_empty() {
        return (
            axum::http::StatusCode::BAD_REQUEST,
            Json(serde_json::json!({"message": "text is required"})),
        )
            .into_response();
    }
    if req.ref_audio_path.is_empty() {
        return (
            axum::http::StatusCode::BAD_REQUEST,
            Json(serde_json::json!({"message": "ref_audio_path is required"})),
        )
            .into_response();
    }
    match run_tts(state, req).await {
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

async fn get_ref_feature(state: &AppState, path: &str, version: &str) -> Result<RefFeature> {
    let key = format!("{version}:{path}");
    {
        let cache = state.ref_cache.lock().unwrap();
        if let Some(rf) = cache.get(&key) {
            return Ok(rf.clone());
        }
    } // guard 在此释放
    let rf = state.frontend.ref_audio(path, version).await?;
    state.ref_cache.lock().unwrap().insert(key, rf.clone());
    Ok(rf)
}

/// 合成单段文本：文本特征 -> AR -> SoVITS -> float 音频
async fn synthesize_segment(
    state: &AppState,
    req: &TtsRequest,
    seg_text: &str,
    refs: &[RefFeature],
    version: &str,
) -> Result<Vec<f32>> {
    let t0 = std::time::Instant::now();
    // 1) 文本特征（prompt 特征按 prompt_text+lang+version 缓存，避免每次请求重复算 BERT）
    let (prompt_phones, prompt_bert, text_phones, text_bert) = if req.prompt_text.is_empty() {
        let t = state.frontend.text(seg_text, &req.text_lang, version).await?;
        (Vec::new(), Vec::new(), t.phones_id.clone(), flat(&t.bert))
    } else {
        let pkey = format!("{}|{}|{}", req.prompt_text, req.prompt_lang, version);
        let cached = {
            let pc = state.prompt_cache.lock().unwrap();
            pc.get(&pkey).cloned()
        };
        let (pp, pb) = match cached {
            Some(v) => v,
            None => {
                let p = state.frontend.text(&req.prompt_text, &req.prompt_lang, version).await?;
                let v = (p.phones_id.clone(), flat(&p.bert));
                state.prompt_cache.lock().unwrap().insert(pkey, v.clone());
                v
            }
        };
        let t = state.frontend.text(seg_text, &req.text_lang, version).await?;
        (pp, pb, t.phones_id.clone(), flat(&t.bert))
    };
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
    let t_text = t0.elapsed().as_millis();
    let mut phones: Vec<i64> = prompt_phones.clone();
    phones.extend_from_slice(&text_phones);
    let prompts = refs[0].prompt_semantic.clone();
    let p = prompts.len();
    let mask = ArModel::build_mask(n, p, 16);
    // 2) AR
    let out = {
        let mut rng = rand::thread_rng();
        let mut ar = state.ar.lock().unwrap();
        ar.generate(&phones, &bert, &prompts, &mask,
                    Some(req.top_k.max(1) as usize), req.top_p, req.temperature,
                    req.repetition_penalty, 50 * 54, &mut rng)?
    };
    let t_ar = t0.elapsed().as_millis();
    // 3) SoVITS
    let speed = req.speed_factor;
    let mut rng = rand::thread_rng();
    let mut dec = state.sovits.lock().unwrap();
    let frames = if (speed - 1.0).abs() < 1e-6 {
        2 * out.pred_semantic.len()
    } else {
        dec.speed_target_frames(out.pred_semantic.len(), speed)
    };
    let mut noise = vec![0.0f32; 192 * frames];
    for v in noise.iter_mut() {
        let u1: f64 = rng.gen_range(1e-12..1.0);
        let u2: f64 = rng.gen_range(0.0..1.0);
        *v = ((-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()) as f32;
    }
    let audio = if refs.len() > 1 {
        let refs_data: Vec<(Vec<f32>, Vec<f32>)> = refs
            .iter()
            .map(|rf| {
                let r: Vec<f32> = rf.refer_spec.iter().flatten().copied().collect();
                (r, rf.sv_emb.clone())
            })
            .collect();
        let r_slices: Vec<(&[f32], &[f32])> = refs_data
            .iter()
            .map(|(a, b)| (a.as_slice(), b.as_slice()))
            .collect();
        dec.decode_multiref(&out.pred_semantic, &text_phones, &r_slices, &noise, speed)?
    } else {
        let rf = &refs[0];
        let refer: Vec<f32> = rf.refer_spec.iter().flatten().copied().collect();
        let sv_emb: Vec<f32> = rf.sv_emb.clone();
        if (speed - 1.0).abs() < 1e-6 {
            dec.decode(&out.pred_semantic, &text_phones, &refer, &sv_emb, &noise)?
        } else {
            dec.decode_speed(&out.pred_semantic, &text_phones, &refer, &sv_emb, &noise, speed)?
        }
    };
    let t_sovits = t0.elapsed().as_millis();
    eprintln!("[PERF] seg={} tokens={} text={}ms ar={}ms sovits={}ms total={}ms",
        seg_text.chars().count(), out.pred_semantic.len(), t_text, t_ar - t_text, t_sovits - t_ar, t_sovits);
    Ok(audio)
}

async fn run_tts(state: &AppState, req: &TtsRequest) -> Result<(Vec<u8>, String)> {
    let version = state.version.as_str();
    let media = if req.media_type.is_empty() { "wav".to_string() } else { req.media_type.clone() };
    // 参考音频（多参考：主参考 + aux 参考）
    let mut refs: Vec<RefFeature> = Vec::new();
    refs.push(get_ref_feature(state, &req.ref_audio_path, &state.version).await?);
    for p in &req.aux_ref_audio_paths {
        if !p.is_empty() {
            refs.push(get_ref_feature(state, p, &state.version).await?);
        }
    }
    // 文本切分（与 api_v2.py 一致：text_split_method 默认 cut5，非 cut0 时始终切分）
    let segments: Vec<String> = if req.text_split_method != "cut0" {
        split_text_cut5(&req.text)
    } else {
        vec![req.text.clone()]
    };
    if segments.is_empty() {
        anyhow::bail!("text split produced no segments");
    }
    let t_start = std::time::Instant::now();
    // 逐段合成并拼接
    let mut audio: Vec<f32> = Vec::new();
    for seg in &segments {
        let a = synthesize_segment(state, req, seg, &refs, version).await?;
        audio.extend_from_slice(&a);
    }
    let t_synth = t_start.elapsed().as_millis();
    // 后处理
    let maxx = audio.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
    let norm: Vec<f32> = if maxx > 1.0 { audio.iter().map(|&v| v / maxx).collect() } else { audio };
    let samples: Vec<i16> = norm.iter().map(|&v| (v * 32768.0) as i16).collect();
    let bytes = match media.as_str() {
        "raw" => samples.iter().flat_map(|s| s.to_le_bytes()).collect(),
        "aac" => transcode_ffmpeg(&samples, 32000, &["-c:a", "aac", "-b:a", "192k", "-f", "adts"])?,
        "ogg" => transcode_ffmpeg(&samples, 32000, &["-c:a", "libvorbis", "-q:a", "4", "-f", "ogg"])?,
        _ => pack_wav(&samples, 32000),
    };
    let t_post = t_start.elapsed().as_millis() - t_synth;
    let t_all = t_start.elapsed().as_millis();
    eprintln!("[PERF] request: segments={} synth={}ms post={}ms total={}ms audio_samples={}",
        segments.len(), t_synth, t_post, t_all, norm.len());
    Ok((bytes, media))
}

fn flat(m: &[Vec<f32>]) -> Vec<f32> {
    m.iter().flatten().copied().collect()
}

// ---------- /set_* 与 /control ----------
async fn set_refer_audio(State(state): State<AppState>, Query(q): Query<RefReq>) -> Response {
    match get_ref_feature(&state, &q.refer_audio_path, &state.version).await {
        Ok(_) => Json(OkResp { message: "success".into() }).into_response(),
        Err(e) => (
            axum::http::StatusCode::BAD_REQUEST,
            Json(serde_json::json!({"message": "set refer audio failed", "Exception": e.to_string()})),
        )
            .into_response(),
    }
}

async fn set_gpt_weights(State(state): State<AppState>, Query(q): Query<PathReq>) -> Response {
    if q.weights_path.is_empty() {
        return (
            axum::http::StatusCode::BAD_REQUEST,
            Json(serde_json::json!({"message": "gpt weight path is required"})),
        )
            .into_response();
    }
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
    if q.weights_path.is_empty() {
        return (
            axum::http::StatusCode::BAD_REQUEST,
            Json(serde_json::json!({"message": "sovits weight path is required"})),
        )
            .into_response();
    }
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
        other => Json(serde_json::json!({"message": format!("unknown command: {other}")})).into_response(),
    }
}

pub fn router(state: AppState) -> Router {
    Router::new()
        .route("/tts", get(tts_get_handler).post(tts_handler))
        .route("/set_refer_audio", get(set_refer_audio))
        .route("/set_gpt_weights", get(set_gpt_weights))
        .route("/set_sovits_weights", get(set_sovits_weights))
        .route("/control", get(control))
        .with_state(state)
}
