//! M6: HTTP API（api_v2.py 兼容，含 /control /set_* 端点）
use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use anyhow::Result;
use axum::{
    extract::{Query, State},
    http::StatusCode,
    response::{IntoResponse, Response},
    routing::{get, post},
    Json, Router,
};
use rand::{Rng, SeedableRng};
use serde::{Deserialize, Serialize};

use crate::ar::ArModel;
use crate::frontend::{FrontendClient, RefFeature};
use crate::sovits::SoVitsDecoder;
use crate::ref_feat::RefFeatureModel;

#[derive(Clone)]
pub struct AppState {
    pub frontend: FrontendClient,
    pub ar: Arc<Mutex<ArModel>>,
    pub sovits: Arc<Mutex<SoVitsDecoder>>,
    pub ref_cache: Arc<Mutex<HashMap<String, RefFeature>>>,
    pub prompt_cache: Arc<Mutex<HashMap<String, (Vec<i64>, Vec<f32>)>>>, // prompt_text+lang+version -> (phones, bert flat)
    pub model_dir: String, // 热切换 ONNX 输出目录（Python /export_* 返回）
    pub version: String, // v2 / v2ProPlus
    pub ref_model: Option<Arc<Mutex<crate::ref_feat::RefFeatureModel>>>, // Rust 参考特征（None=用 Python）
    pub text_model: Option<Arc<crate::text_model::TextModel>>, // Rust 文本特征（None=用 Python）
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
    eprintln!("[DBG] GET /tts streaming_mode={} media={}", req.streaming_mode, req.media_type);
    if req.streaming_mode {
        run_tts_streaming_handler(&state, &req).await
    } else {
        run_tts_handler(&state, &req).await
    }
}

/// 仅生成 44B WAV 头（data 长度未知，用于流式首包）
pub fn pack_wav_header_only(sr: u32) -> Vec<u8> {
    let mut wav = Vec::with_capacity(44);
    wav.extend_from_slice(b"RIFF");
    wav.extend_from_slice(&36u32.to_le_bytes());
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
    wav.extend_from_slice(&0u32.to_le_bytes());
    wav
}

/// 旧版流式：整体合成后按 100ms 分块发送（ogg/aac 等非 wav 格式）
async fn run_tts_streaming_fallback(state: &AppState, req: &TtsRequest) -> Response {
    match run_tts(state, req).await {
        Ok((audio_bytes, media)) => {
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

async fn run_tts_streaming_handler(state: &AppState, req: &TtsRequest) -> Response {
    // 非 wav（ogg/aac）流式：退化为整体合成后分块发送（与旧行为一致）
    let media = if req.media_type.is_empty() { "wav" } else { req.media_type.as_str() };
    if media != "wav" && media != "raw" {
        return run_tts_streaming_fallback(state, req).await;
    }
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
    let version = state.version.as_str();
    // 参考特征（真流式仅单参考，与 api_v2 流式路径一致）
    let rf = match get_ref_feature(state, &req.ref_audio_path, version).await {
        Ok(r) => r,
        Err(e) => {
            return (
                axum::http::StatusCode::BAD_REQUEST,
                Json(serde_json::json!({"message": "ref audio failed", "Exception": e.to_string()})),
            )
                .into_response();
        }
    };
    let refer: Vec<f32> = rf.refer_spec.iter().flatten().copied().collect();
    let sv_emb: Vec<f32> = rf.sv_emb.clone();
    let prompts = rf.prompt_semantic.clone();
    // 文本特征（prompt 按缓存）
    let (prompt_phones, prompt_bert, text_phones, text_bert) = match get_text_features(state, req, version).await {
        Ok(v) => v,
        Err(e) => {
            return (
                axum::http::StatusCode::BAD_REQUEST,
                Json(serde_json::json!({"message": "text feature failed", "Exception": e.to_string()})),
            )
                .into_response();
        }
    };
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
    let p = prompts.len();
    let mask = ArModel::build_mask(n, p, 16);
    // 流式参数（与 api_v2/TTS.py streaming 一致）；CHUNK 可用环境变量 STREAM_CHUNK 覆盖（测试生成速率用）
    let chunk_env = std::env::var("STREAM_CHUNK").ok().and_then(|v| v.parse::<usize>().ok());
    let CHUNK: usize = chunk_env.unwrap_or(24); // min_chunk_length
    const OVERLAP: usize = 2; // overlap_length（语义 token）
    const UP_RATE: usize = 1280; // semantic_frame_rate 25hz -> 每 token 1280 样本
    let overlap_size = OVERLAP * UP_RATE; // 2560
    let (tx, rx) = tokio::sync::mpsc::channel::<std::result::Result<axum::body::Bytes, std::io::Error>>(32);
    // 提取 req 值（spawn 不能捕获 &req）
    let req_top_k = req.top_k.max(1) as usize;
    let req_seed = req.seed;
    let req_top_p = req.top_p;
    let req_temperature = req.temperature;
    let req_rp = req.repetition_penalty;
    let state2 = state.clone();
    let send_header = media == "wav";
    // 真流式流水线：线程A = AR 生成 tokens → 有界 channel；线程B = SoVITS 逐块解码 + SOLA + 发送
    // （AR 与 SoVITS 并行：SoVITS 不再阻塞 AR，吞吐由较慢一方决定；AR ~34ms/token < 播放预算 40ms/token，可实时）
    let (tok_tx, tok_rx) = std::sync::mpsc::sync_channel::<(Vec<i64>, bool)>(8);
    let tx_a = tx.clone();
    let state_a = state2.clone();
    // 线程 B 用克隆副本（线程 A move 原始值）
    let phones_b = phones.clone();
    let refer_b = refer.clone();
    let sv_emb_b = sv_emb.clone();
    let bert_b = bert.clone();
    let prompts_b = prompts.clone();
    let mask_b = mask.clone();
    // 线程 A：AR
    std::thread::spawn(move || {
        if send_header {
            let hdr = pack_wav_header_only(32000);
            if tx_a.blocking_send(Ok(axum::body::Bytes::from(hdr))).is_err() {
                return;
            }
        }
        let mut rng: Box<dyn rand::RngCore> = if req_seed >= 0 {
            Box::new(rand::rngs::StdRng::seed_from_u64(req_seed as u64))
        } else {
            Box::new(rand::thread_rng())
        };
        let mut ar = match state_a.ar.lock() {
            Ok(g) => g,
            Err(_) => return,
        };
        let gen_res = ar.generate_streaming(
            &phones, &bert, &prompts, &mask,
            Some(req_top_k), req_top_p, req_temperature,
            req_rp, 50 * 54, CHUNK,
            |ct, is_final| {
                // 只发 token 块，不阻塞 AR（有界 channel，SoVITS 稍慢时会自然背压）
                tok_tx.send((ct.to_vec(), is_final)).map_err(|_| anyhow::anyhow!("tok channel closed"))?;
                Ok(())
            },
            &mut rng,
        );
        let _ = gen_res;
    });
    // 线程 B：SoVITS
    let state_b = state2;
    std::thread::spawn(move || {
        let mut dec = match state_b.sovits.lock() {
            Ok(g) => g,
            Err(_) => return,
        };
        let mut prev: Vec<i64> = Vec::new();
        let mut is_first = true;
        let mut last_latent: Option<Vec<f32>> = None;
        let mut last_audio: Option<Vec<f32>> = None;
        let mut chunk_cnt: i64 = 0;
        while let Ok((ct, is_final)) = tok_rx.recv() {
            let chunk_t0 = std::time::Instant::now();
            prev.extend_from_slice(&ct);
            let chunk_len = ct.len();
            chunk_cnt += 1;
            // 噪声：首块 2*len(prev)，后续 (chunk_len+OVERLAP)*2 帧（闭包内独立 rng，避免与外部借用冲突）
            let nlen = if is_first { 2 * prev.len() } else { (chunk_len + OVERLAP) * 2 };
            let mut noise = vec![0.0f32; 192 * nlen];
            {
                let mut crng: Box<dyn rand::RngCore> = if req_seed >= 0 {
                    Box::new(rand::rngs::StdRng::seed_from_u64((req_seed + 1 + chunk_cnt) as u64))
                } else {
                    Box::new(rand::thread_rng())
                };
                for v in noise.iter_mut() {
                    let u1: f64 = crng.gen_range(1e-12..1.0);
                    let u2: f64 = crng.gen_range(0.0..1.0);
                    *v = ((-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()) as f32;
                }
            }
            let (audio, latent) = if is_first {
                match dec.decode_stream_prompt(&prev, &phones_b, &refer_b, &sv_emb_b, &noise) {
                    Ok(v) => v,
                    Err(_) => return, // 解码失败：终止流
                }
            } else {
                let rl = (chunk_len + OVERLAP) as i64 * 2;
                // overlap_frames：上一块 latent 尾 4 帧（交错，Python reshape(1,192,-1)[:,:,-4:].reshape(-1)）
                let of = last_latent.as_ref().map(|gl| {
                    let fl = gl.len() / 192;
                    let mut o = Vec::with_capacity(192 * 4);
                    for c in 0..192 {
                        o.extend_from_slice(&gl[c * fl + fl - 4..c * fl + fl]);
                    }
                    o
                });
                match dec.decode_stream_step(&prev, &phones_b, &refer_b, &sv_emb_b, &noise, rl, of.as_deref().unwrap()) {
                    Ok(v) => v,
                    Err(_) => return, // 解码失败：终止流
                }
            };
            // 音频块拼接（TTS.py streaming 语义）
            let audio_chunk_: Vec<f32> = if is_first && !is_final {
                audio[..audio.len() - overlap_size].to_vec()
            } else if !is_first && !is_final {
                let last = last_audio.as_ref().unwrap();
                let sola = sola_algorithm(last, &audio, overlap_size);
                sola[last.len() - overlap_size..sola.len() - overlap_size].to_vec()
            } else if !is_first && is_final {
                let last = last_audio.as_ref().unwrap();
                let sola = sola_algorithm(last, &audio, overlap_size);
                sola[last.len() - overlap_size..].to_vec()
            } else {
                audio.clone()
            };
            let chunk_el = chunk_t0.elapsed().as_millis();
            eprintln!("[STREAM] chunk={} tok={} final={} audio_s={} gen_ms={} out_s={}", chunk_cnt, chunk_len, is_final, audio.len(), chunk_el, audio_chunk_.len());
            // 逐块归一化 + int16（TTS.py audio_postprocess：每块 max>1 才归一）
            let maxx = audio_chunk_.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
            let norm: Vec<f32> = if maxx > 1.0 {
                audio_chunk_.iter().map(|&v| v / maxx).collect()
            } else {
                audio_chunk_
            };
            let mut pcm = Vec::with_capacity(norm.len() * 2);
            for &v in &norm {
                pcm.extend_from_slice(&((v * 32768.0) as i16).to_le_bytes());
            }
            if tx.blocking_send(Ok(axum::body::Bytes::from(pcm))).is_err() {
                return;
            }
            last_latent = Some(latent);
            last_audio = Some(audio);
            is_first = false;
        }
    });

    // 节奏化发送 v2：预缓冲 PREBUFFER_MS 后"生成多少发多少"（匹配生成速率，杜绝缓冲耗尽）
    // 生成快于播放时按播放时钟限速（≤1x）；生成慢于播放时发一块走一块（播放连续性优先，代价是总时长拉长）
    let prebuffer_ms: u64 = std::env::var("PREBUFFER_MS").ok().and_then(|v| v.parse().ok()).unwrap_or(2500);
    let prebuffer_bytes: usize = (32000 * 2 * prebuffer_ms as usize) / 1000;
    let (ptx, prx) = tokio::sync::mpsc::channel::<std::result::Result<axum::body::Bytes, std::io::Error>>(8);
    tokio::spawn(async move {
        use std::collections::VecDeque;
        let mut buf: VecDeque<u8> = VecDeque::new();
        let mut rx = rx;
        // 阶段1：预缓冲（header 也先入缓冲，开播时一并发出）
        while buf.len() < prebuffer_bytes {
            match rx.recv().await {
                Some(Ok(b)) => buf.extend(b.into_iter()),
                Some(Err(_)) => break,
                None => break,
            }
        }
        let mut done = buf.len() < prebuffer_bytes;
        eprintln!("[PACE] prebuffer: {} bytes (target {}) done={}", buf.len(), prebuffer_bytes, done);
        // 阶段2：预缓冲完成，先发 header（如果 buf 开头是 header 44B）
        if !done {
            // 发 buffer 中已积攒的预缓冲音频（保证客户端开播即有 PREBUFFER 秒）
            let first: Vec<u8> = buf.drain(..).collect();
            if ptx.send(Ok(axum::body::Bytes::from(first))).await.is_err() { return; }
        }
        // 阶段3：边生成边发（生成多少发多少）；若生成速率 > 播放，受 channel 背压天然限速
        while let Some(item) = rx.recv().await {
            match item {
                Ok(b) => {
                    if ptx.send(Ok(b)).await.is_err() { return; }
                }
                Err(_) => return,
            }
        }
    });
    let stream = tokio_stream::wrappers::ReceiverStream::new(prx);
    let ct = "audio/wav";
    ([(axum::http::header::CONTENT_TYPE, ct)], axum::body::Body::from_stream(stream)).into_response()
}

/// 文本特征：prompt（按缓存）+ 正文
async 
fn get_text_features(
    state: &AppState,
    req: &TtsRequest,
    version: &str,
) -> Result<(Vec<i64>, Vec<f32>, Vec<i64>, Vec<f32>)> {
    if let Some(tm) = &state.text_model {
        // Rust /text 全链路（仅 zh / v2ProPlus）
        let (pid, w2p, bert, _norm) = tm.extract(&req.text).map_err(|e| anyhow::anyhow!("rust text: {}", e))?;
        let bflat = bert.clone();
        if req.prompt_text.is_empty() {
            return Ok((Vec::new(), Vec::new(), pid, bflat));
        }
        // prompt 也用 Rust
        let (ppid, _pw2p, pbert, _pnorm) = tm.extract(&req.prompt_text).map_err(|e| anyhow::anyhow!("rust text: {}", e))?;
        let _ = &pbert; return Ok((ppid, pbert, pid, bflat));
    }
    if req.prompt_text.is_empty() {
        let (tpid, tbert) = text_feature_rust_first(state, &req.text, &req.text_lang, version).await?;
        return Ok((Vec::new(), Vec::new(), tpid, tbert));
    }
    let pkey = format!("{}|{}|{}", req.prompt_text, req.prompt_lang, version);
    let cached = state.prompt_cache.lock().unwrap().get(&pkey).cloned();
    let (pp, pb) = match cached {
        Some(v) => v,
        None => {
            let (ppid, pbert) = text_feature_rust_first(state, &req.prompt_text, &req.prompt_lang, version).await?;
            let v = (ppid, pbert);
            state.prompt_cache.lock().unwrap().insert(pkey, v.clone());
            v
        }
    };
    let (tpid, tbert) = text_feature_rust_first(state, &req.text, &req.text_lang, version).await?;
    Ok((pp, pb, tpid, tbert))
}

/// Rust 优先的文本特征（返回 phones_id / bert flat）；Rust 不可用时回退 Python
async fn text_feature_rust_first(
    state: &AppState,
    text: &str,
    lang: &str,
    version: &str,
) -> Result<(Vec<i64>, Vec<f32>)> {
    if let Some(tm) = &state.text_model {
        if lang.contains("zh") {
            let (pid, _w2p, bert, _norm) = tm.extract(text).map_err(|e| anyhow::anyhow!("rust text: {}", e))?;
            return Ok((pid, bert));
        }
    }
    let t = state.frontend.text(text, lang, version).await?;
    Ok((t.phones_id.clone(), flat(&t.bert)))
}

/// SOLA 拼接（复刻 TTS.py sola_algorithm：两段 f1,f2，overlap_len 重叠，search 320）
pub fn sola_algorithm(f1: &[f32], f2: &[f32], overlap_len: usize) -> Vec<f32> {
    const SEARCH: usize = 320;
    let w1 = &f1[f1.len() - overlap_len..];
    let w2 = &f2[..overlap_len + SEARCH];
    // corr[i] = sum(w2[i..i+overlap_len] * w1)（用 f64 累加避免浮点噪声）
    let mut best = 0usize;
    let mut best_score = f64::NEG_INFINITY;
    for i in 0..=SEARCH {
        let mut c = 0.0f64;
        let mut d = 0.0f64;
        for j in 0..overlap_len {
            let a = w2[i + j] as f64;
            let b = w1[j] as f64;
            c += a * b;
            d += a * a;
        }
        let score = c / (d + 1e-8).sqrt();
        if score > best_score {
            best_score = score;
            best = i;
        }
    }
    let mut out = f1[..f1.len() - overlap_len].to_vec();
    let mut f2_ = f2[best..].to_vec();
    // hann window（与 torch.hann_window 一致，periodic）
    for j in 0..overlap_len {
        let n = overlap_len * 2;
        let win = 0.5 - 0.5 * (2.0 * std::f64::consts::PI * j as f64 / n as f64).cos();
        f2_[j] = (win as f32) * f2_[j] + (1.0 - win as f32) * w1[j];
    }
    out.extend_from_slice(&f2_);
    out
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
    let rf = if state.ref_model.is_some() && version == "v2ProPlus" {
        // Rust 端参考特征（ONNX：hubert+latent+eres2net+STFT）
        let mut m = state.ref_model.as_ref().unwrap().lock().unwrap();
        let feat = m.extract(path).map_err(|e| anyhow::anyhow!("rust ref: {e}"))?;
        feat
    } else {
        state.frontend.ref_audio(path, version).await?
    };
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
        let (tpid, tbert) = text_feature_rust_first(state, seg_text, &req.text_lang, version).await?;
        (Vec::new(), Vec::new(), tpid, tbert)
    } else {
        let pkey = format!("{}|{}|{}", req.prompt_text, req.prompt_lang, version);
        let cached = {
            let pc = state.prompt_cache.lock().unwrap();
            pc.get(&pkey).cloned()
        };
        let (pp, pb) = match cached {
            Some(v) => v,
            None => {
                let (ppid, pbert) = text_feature_rust_first(state, &req.prompt_text, &req.prompt_lang, version).await?;
                let v = (ppid, pbert);
                state.prompt_cache.lock().unwrap().insert(pkey, v.clone());
                v
            }
        };
        let (tpid, tbert) = text_feature_rust_first(state, seg_text, &req.text_lang, version).await?;
        (pp, pb, tpid, tbert)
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
        let mut rng: Box<dyn rand::RngCore> = if req.seed >= 0 {
            Box::new(rand::rngs::StdRng::seed_from_u64(req.seed as u64))
        } else {
            Box::new(rand::thread_rng())
        };
        let mut ar = state.ar.lock().unwrap();
        ar.generate(&phones, &bert, &prompts, &mask,
                    Some(req.top_k.max(1) as usize), req.top_p, req.temperature,
                    req.repetition_penalty, 50 * 54, &mut rng)?
    };
    let t_ar = t0.elapsed().as_millis();
    // 3) SoVITS
    let speed = req.speed_factor;
    let mut rng: Box<dyn rand::RngCore> = if req.seed >= 0 {
        Box::new(rand::rngs::StdRng::seed_from_u64((req.seed + 1) as u64))
    } else {
        Box::new(rand::thread_rng())
    };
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
        .route("/text", get(text_get_handler).post(text_handler))
        .with_state(state)
}


#[derive(Deserialize)]
pub struct TextReq {
    pub text: String,
    #[serde(default)] pub lang: String,
    #[serde(default)] pub version: String,
}

#[derive(Serialize)]
pub struct TextResp {
    pub phones_id: Vec<i64>,
    pub word2ph: Vec<i64>,
    pub norm_text: String,
    pub bert: Vec<f32>,
}

async fn text_handler(State(state): State<AppState>, Json(req): Json<TextReq>) -> Response {
    match state.text_model {
        Some(ref tm) => {
            match tm.extract(&req.text) {
                Ok((pid, w2p, bert, norm)) => {
                    let resp = TextResp { phones_id: pid, word2ph: w2p, norm_text: norm, bert };
                    Json(resp).into_response()
                }
                Err(e) => (StatusCode::INTERNAL_SERVER_ERROR, format!("rust text: {}", e)).into_response(),
            }
        }
        None => (StatusCode::BAD_GATEWAY, "text_model not loaded".to_string()).into_response(),
    }
}

async fn text_get_handler(State(state): State<AppState>, Query(req): Query<TextReq>) -> Response {
    text_handler(State(state), Json(req)).await
}
