//! M6: HTTP API（api_v2.py 兼容，含 /control /set_* 端点）
use std::collections::VecDeque;
use std::sync::{Arc, Mutex, OnceLock};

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
use crate::pool::ModelPool;
use crate::sovits::SoVitsDecoder;
use crate::ref_feat::RefFeatureModel;

#[derive(Clone)]
pub struct AppState {
    pub frontend: FrontendClient,
    // 模型会话池：ort rc.13 Session::run 需要 &mut，并发推理靠池内多实例独占租借
    pub ar: Arc<ModelPool<ArModel>>,
    pub sovits: Arc<ModelPool<SoVitsDecoder>>,
    pub ref_cache: Arc<Mutex<crate::lru::LruCache<Arc<RefFeature>>>>, // 容量上限防无限膨胀（LRU）
    pub prompt_cache: Arc<Mutex<crate::lru::LruCache<Arc<(Vec<i64>, Vec<f32>)>>>>, // prompt_text+lang+version -> (phones, bert flat)；容量受限
    pub model_dir: String, // 热切换 ONNX 输出目录（Python /export_* 返回）
    pub version: String, // v2 / v2ProPlus
    pub verbose: u8, // 重启用：重放 --verbose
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

/// ffmpeg 可执行路径（探测一次并缓存；避免每请求 spawn `ffmpeg -version`）
fn ffmpeg_bin() -> &'static str {
    static BIN: OnceLock<String> = OnceLock::new();
    BIN.get_or_init(|| {
        if std::process::Command::new("ffmpeg").arg("-version").output().map(|o| o.status.success()).unwrap_or(false) {
            "ffmpeg".to_string()
        } else {
            "../runtime/ffmpeg.exe".to_string()
        }
    })
}

/// 调 ffmpeg 将 PCM s16le 转码（aac/ogg），等价 api_v2.pack_aac/pack_ogg
fn transcode_ffmpeg(samples: &[i16], sr: u32, codec_args: &[&str]) -> anyhow::Result<Vec<u8>> {
    use std::io::Write;
    use std::process::{Command, Stdio};
    let mut pcm = Vec::with_capacity(samples.len() * 2);
    for s in samples {
        pcm.extend_from_slice(&s.to_le_bytes());
    }
    let ffmpeg = ffmpeg_bin();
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
/// 请求参数校验：非法 media_type / text_split_method / 空 lang 返回 400（而非静默降级）
fn validate_req(req: &TtsRequest) -> Result<()> {
    const MEDIA: [&str; 4] = ["wav", "raw", "aac", "ogg"];
    const SPLIT: [&str; 2] = ["cut5", "cut0"];
    if !MEDIA.contains(&req.media_type.as_str()) {
        anyhow::bail!("media_type 非法: {:?}（可选 wav/raw/aac/ogg）", req.media_type);
    }
    if !SPLIT.contains(&req.text_split_method.as_str()) {
        anyhow::bail!("text_split_method 非法: {:?}（可选 cut5/cut0）", req.text_split_method);
    }
    if req.text_lang.is_empty() {
        anyhow::bail!("text_lang 不能为空");
    }
    Ok(())
}

#[axum::debug_handler]
async fn tts_handler(State(state): State<AppState>, Json(req): Json<TtsRequest>) -> Response {
    crate::logd!(1, "[REQ] /tts streaming={} media={} text_len={} seed={} top_k={} top_p={} temp={} rp={} speed={}",
        req.streaming_mode, req.media_type, req.text.chars().count(), req.seed,
        req.top_k, req.top_p, req.temperature, req.repetition_penalty, req.speed_factor);
    crate::logd!(2, "[REQ] ref_audio_path={:?} prompt_text={:?} prompt_lang={:?} text_lang={:?} split={:?}",
        req.ref_audio_path, req.prompt_text, req.prompt_lang, req.text_lang, req.text_split_method);
    crate::logd!(2, "[REQ] text={:?}", req.text);
    if let Err(e) = validate_req(&req) {
        return (
            axum::http::StatusCode::BAD_REQUEST,
            Json(serde_json::json!({"message": "invalid request", "Exception": e.to_string()})),
        )
            .into_response();
    }
    if req.streaming_mode {
        run_tts_streaming_handler(&state, &req).await
    } else {
        run_tts_handler(&state, &req).await
    }
}

async fn tts_get_handler(State(state): State<AppState>, Query(req): Query<TtsRequest>) -> Response {
    crate::logd!(1, "[REQ] GET /tts streaming={} media={} text_len={}", req.streaming_mode, req.media_type, req.text.chars().count());
    if let Err(e) = validate_req(&req) {
        return (
            axum::http::StatusCode::BAD_REQUEST,
            Json(serde_json::json!({"message": "invalid request", "Exception": e.to_string()})),
        )
            .into_response();
    }
    if req.streaming_mode {
        run_tts_streaming_handler(&state, &req).await
    } else {
        run_tts_handler(&state, &req).await
    }
}

/// 仅生成 44B WAV 头（流式首包；data 长度未知）。
/// RIFF size 与 data size 均用 0xFFFFFFFF 占位 —— 规范允许"未知长度"，
/// 播放器会读到流结束（修复：之前 dataSize=0 被部分播放器判为空文件/1KB）。
pub fn pack_wav_header_only(sr: u32) -> Vec<u8> {
    let mut wav = Vec::with_capacity(44);
    wav.extend_from_slice(b"RIFF");
    wav.extend_from_slice(&0xFFFF_FFFFu32.to_le_bytes());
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
    wav.extend_from_slice(&0xFFFF_FFFFu32.to_le_bytes());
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
            eprintln!("[TEXT-FAIL] text={:?} lang={:?} error={e}", req.text, req.text_lang);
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
    let send_header = media == "wav";
    // 真流式流水线：线程A = AR 生成 tokens → 有界 channel；线程B = SoVITS 逐块解码 + SOLA + 发送
    // （AR 与 SoVITS 并行：SoVITS 不再阻塞 AR，吞吐由较慢一方决定；AR ~34ms/token < 播放预算 40ms/token，可实时）
    // 在 async 侧从模型池租借实例（跨整条流的持有；池 N=2 → 至多 2 条并发流）
    let ar_g = state.ar.acquire().await;
    let sov_g = state.sovits.acquire().await;
    let (tok_tx, tok_rx) = std::sync::mpsc::sync_channel::<(Vec<i64>, bool)>(8);
    let tx_a = tx.clone();
    // 线程 B 用克隆副本（线程 A move 原始值）
    let phones_b = phones.clone();
    let refer_b = refer.clone();
    let sv_emb_b = sv_emb.clone();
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
        // 最小长度保护（按请求传入，避免进程级 env 并发覆盖）：保证流式生成完整文本
        let min_len = 2 * n_text_ph;
        let mut ar = ar_g;
        let gen_res = ar.get_mut().generate_streaming(
            &phones, &bert, &prompts, &mask,
            Some(req_top_k), req_top_p, req_temperature,
            req_rp, 50 * 54, CHUNK, min_len,
            |ct, is_final| {
                // 只发 token 块，不阻塞 AR（有界 channel，SoVITS 稍慢时会自然背压）
                tok_tx.send((ct.to_vec(), is_final)).map_err(|_| anyhow::anyhow!("tok channel closed"))?;
                Ok(())
            },
            &mut rng,
        );
        // 流式 AR 错误必须到达客户端（此前 let _ 丢弃 → 截断音频无错误码）
        if let Err(e) = gen_res {
            crate::logd!(0, "[STREAM-ERR] AR 失败: {e}");
            let _ = tx_a.blocking_send(Err(std::io::Error::other(format!("AR generation failed: {e}"))));
        }
    });
    // 线程 B：SoVITS
    std::thread::spawn(move || {
        let stream_start0 = std::time::Instant::now();
        let mut dec = sov_g;
        let dec = dec.get_mut();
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
                    Err(e) => {
                        // 解码失败：把错误送达客户端（此前静默终止流 -> 截断音频无错误码）
                        crate::logd!(0, "[STREAM-ERR] stream_prompt 解码失败: {e}");
                        let _ = tx.blocking_send(Err(std::io::Error::other(format!("stream_prompt decode failed: {e}"))));
                        return;
                    }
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
                    Err(e) => {
                        crate::logd!(0, "[STREAM-ERR] stream_step 解码失败: {e}");
                        let _ = tx.blocking_send(Err(std::io::Error::other(format!("stream_step decode failed: {e}"))));
                        return;
                    }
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
            crate::logd!(2, "[STREAM] chunk={} tok={} final={} audio_s={} gen_ms={} out_s={}",
                chunk_cnt, chunk_len, is_final, audio.len(), chunk_el, audio_chunk_.len());
            crate::logd!(3, "[STREAM] chunk={} prev_codes={} rl={} first={} overlap={} 原始audio_s={} 拼接后={}",
                chunk_cnt, prev.len(), if is_first { 0 } else { (chunk_len + OVERLAP) as i64 * 2 },
                is_first, overlap_size, audio.len(), audio_chunk_.len());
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
        crate::logd!(1, "[PERF] stream done: chunks={} total_tokens={} 流式总耗时={:.0}ms",
            chunk_cnt, prev.len(), stream_start0.elapsed().as_secs_f64() * 1000.0);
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
                // 错误必须透传到客户端（HTTP 体流终止时携带；此前被 break 吞掉 → 客户端拿到 200+截断音频）
                Some(Err(e)) => {
                    let _ = ptx.send(Err(e)).await;
                    return;
                }
                None => break,
            }
        }
        let mut done = buf.len() < prebuffer_bytes;
        crate::logd!(2, "[PACE] prebuffer: {} bytes (target {}) done={}", buf.len(), prebuffer_bytes, done);
        // 阶段2：无论 prebuffer 是否攒满，缓冲内的内容都发给客户端：
        //   - done=false（攒满）→ 正常开播（header + 预缓冲音频）
        //   - done=true（流提前结束，短文本）→ 也 flush（否则短文本客户端收到空 200）
        if !buf.is_empty() {
            let first: Vec<u8> = buf.drain(..).collect();
            if ptx.send(Ok(axum::body::Bytes::from(first))).await.is_err() { return; }
        }
        // 阶段3：边生成边发（生成多少发多少）；若生成速率 > 播放，受 channel 背压天然限速
        while let Some(item) = rx.recv().await {
            match item {
                Ok(b) => {
                    if ptx.send(Ok(b)).await.is_err() { return; }
                }
                Err(e) => {
                    // 透传错误到客户端（体流以错误终止，客户端可见截断/失败而非静默 200）
                    let _ = ptx.send(Err(e)).await;
                    return;
                }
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
    let (ppb, tpid, tbert) = text_features_for(state, req, &req.text, version).await?;
    let (pp, pb) = match ppb {
        Some(a) => (a.0.clone(), a.1.clone()),
        None => (Vec::new(), Vec::new()),
    };
    Ok((pp, pb, tpid, tbert))
}

/// Rust 优先的文本特征（返回 phones_id / bert flat）；Rust 不可用时回退 Python。
/// Rust 提取在 spawn_blocking 中执行，避免阻塞 tokio worker。
async fn text_feature_rust_first(
    state: &AppState,
    text: &str,
    lang: &str,
    version: &str,
) -> Result<(Vec<i64>, Vec<f32>)> {
    eprintln!("[DBG] text_feature_rust_first: text_model={} lang={:?} version={:?}", state.text_model.is_some(), lang, version);
    if let Some(tm) = &state.text_model {
        if lang.contains("zh") {
            let tm = tm.clone();
            let text = text.to_string();
            let (pid, _w2p, bert, _norm) = tokio::task::spawn_blocking(move || tm.extract(&text))
                .await
                .map_err(|e| anyhow::anyhow!("text blocking join: {e}"))?
                .map_err(|e| anyhow::anyhow!("rust text: {e}"))?;
            return Ok((pid, bert));
        }
    }
    let t = state.frontend.text(text, lang, version).await?;
    Ok((t.phones_id.clone(), flat(&t.bert)))
}

/// 文本特征（prompt 走 Arc 缓存 + 双检，正文每次计算）。
/// 返回 (prompt 缓存值(Arc, 命中零拷贝), 正文 phones_id, 正文 bert flat)。
async fn text_features_for(
    state: &AppState,
    req: &TtsRequest,
    seg_text: &str,
    version: &str,
) -> Result<(Option<Arc<(Vec<i64>, Vec<f32>)>>, Vec<i64>, Vec<f32>)> {
    let (tpid, tbert) = text_feature_rust_first(state, seg_text, &req.text_lang, version).await?;
    if req.prompt_text.is_empty() {
        return Ok((None, tpid, tbert));
    }
    let pkey = format!("{}|{}|{}", req.prompt_text, req.prompt_lang, version);
    let cached = {
        let pc = state.prompt_cache.lock().unwrap();
        pc.get(&pkey).cloned()
    };
    let ppb = match cached {
        Some(v) => v,
        None => {
            let (ppid, pbert) = text_feature_rust_first(state, &req.prompt_text, &req.prompt_lang, version).await?;
            let arc = Arc::new((ppid, pbert));
            let mut pc = state.prompt_cache.lock().unwrap();
            pc.insert(pkey, arc.clone()); // 容量受限（FIFO 淘汰），防无限膨胀
            arc
        }
    };
    Ok((Some(ppb), tpid, tbert))
}

/// SOLA 拼接（复刻 TTS.py sola_algorithm：两段 f1,f2，overlap_len 重叠，search 320）
/// 321 路独立位移计分用 rayon 并行；argmax 顺序扫描保持"首个最大位移"语义与串行一致。
pub fn sola_algorithm(f1: &[f32], f2: &[f32], overlap_len: usize) -> Vec<f32> {
    use rayon::prelude::*;
    const SEARCH: usize = 320;
    let w1 = &f1[f1.len() - overlap_len..];
    let w2 = &f2[..overlap_len + SEARCH];
    // corr[i] = sum(w2[i..i+overlap_len] * w1)（用 f64 累加避免浮点噪声）
    let scores: Vec<f64> = (0..=SEARCH)
        .into_par_iter()
        .map(|i| {
            let mut c = 0.0f64;
            let mut d = 0.0f64;
            for j in 0..overlap_len {
                let a = w2[i + j] as f64;
                let b = w1[j] as f64;
                c += a * b;
                d += a * a;
            }
            c / (d + 1e-8).sqrt()
        })
        .collect();
    let mut best = 0usize;
    let mut best_score = f64::NEG_INFINITY;
    for (i, &score) in scores.iter().enumerate() {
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

async fn get_ref_feature(state: &AppState, path: &str, version: &str) -> Result<Arc<RefFeature>> {
    let key = format!("{version}:{path}");
    // 双检：先查缓存（Arc 值，命中仅引用计数）
    {
        let cache = state.ref_cache.lock().unwrap();
        if let Some(rf) = cache.get(&key) {
            return Ok(rf.clone());
        }
    }
    let rf = if state.ref_model.is_some() && version == "v2ProPlus" {
        // Rust 端参考特征（ONNX：hubert+latent+eres2net+STFT）——推理移出 tokio worker
        let m = state.ref_model.as_ref().unwrap().clone();
        let path = path.to_string();
        tokio::task::spawn_blocking(move || {
            let mut m = m.lock().unwrap();
            m.extract(&path).map_err(|e| anyhow::anyhow!("rust ref: {e}"))
        })
        .await
        .map_err(|e| anyhow::anyhow!("ref blocking join: {e}"))??
    } else {
        state.frontend.ref_audio(path, version).await?
    };
    let arc = Arc::new(rf);
    {
        let mut cache = state.ref_cache.lock().unwrap();
        cache.insert(key, arc.clone()); // LRU：容量超限自动淘汰最旧（防无限膨胀）
    }
    Ok(arc)
}

/// 单段文本特征预处理（供流水线使用）：文本特征 -> 拼接 bert/phones/mask
async fn segment_feature(
    state: &AppState,
    req: &TtsRequest,
    seg_text: &str,
    prompts: &[i64],
    version: &str,
) -> Result<SegmentFeat> {
    let (ppb, tpid, tbert) = text_features_for(state, req, seg_text, version).await?;
    let n_prompt_ph = ppb.as_ref().map(|a| a.0.len()).unwrap_or(0);
    let n_text_ph = tpid.len();
    let n = n_prompt_ph + n_text_ph;
    let mut bert = vec![0.0f32; 1024 * n];
    if let Some(a) = &ppb {
        for c in 0..n_prompt_ph {
            for r in 0..1024 {
                bert[r * n + c] = a.1[r * n_prompt_ph + c];
            }
        }
    }
    for c in 0..n_text_ph {
        for r in 0..1024 {
            bert[r * n + n_prompt_ph + c] = tbert[r * n_text_ph + c];
        }
    }
    let mut phones: Vec<i64> = ppb.as_ref().map(|a| a.0.clone()).unwrap_or_default();
    phones.extend_from_slice(&tpid);
    let p = prompts.len();
    let mask = ArModel::build_mask(n, p, 16);
    Ok(SegmentFeat { phones, text_phones: tpid, bert, prompts: prompts.to_vec(), mask })
}

#[derive(Clone)]
struct SegmentFeat {
    phones: Vec<i64>,
    text_phones: Vec<i64>,
    bert: Vec<f32>,
    prompts: Vec<i64>,
    mask: Vec<bool>,
}

/// 非流式 /tts：文本特征（async，Rust 提取在 spawn_blocking）→ 双线程流水线
/// （AR 段 i+1 ∥ SoVITS 段 i，各自从模型池租借实例）→ 拼接 → 后处理（转码移出 worker）。
async fn run_tts(state: &AppState, req: &TtsRequest) -> Result<(Vec<u8>, String)> {
    let version = state.version.as_str();
    let media = if req.media_type.is_empty() { "wav".to_string() } else { req.media_type.clone() };
    // 参考音频（多参考：主参考 + aux 参考；Arc 缓存命中零拷贝）
    let mut refs: Vec<Arc<RefFeature>> = Vec::new();
    let t_ref0 = std::time::Instant::now();
    match get_ref_feature(state, &req.ref_audio_path, &state.version).await {
        Ok(rf) => refs.push(rf),
        Err(e) => {
            eprintln!("[REF-FAIL] ref_audio_path={:?} error={e}", req.ref_audio_path);
            return Err(anyhow::anyhow!("ref feature failed for {:?}: {e}", req.ref_audio_path));
        }
    }
    for p in &req.aux_ref_audio_paths {
        if !p.is_empty() {
            match get_ref_feature(state, p, &state.version).await {
                Ok(rf) => refs.push(rf),
                Err(e) => {
                    eprintln!("[REF-FAIL] aux_ref_audio_path={:?} error={e}", p);
                    return Err(anyhow::anyhow!("aux ref feature failed for {:?}: {e}", p));
                }
            }
        }
    }
    crate::logd!(2, "[REF] {:?} prompt_semantic={} refer_spec_bins={} sv_emb={} 耗时={:.0}ms",
        req.ref_audio_path, refs[0].prompt_semantic.len(), refs[0].refer_spec.len(),
        refs[0].sv_emb.len(), t_ref0.elapsed().as_secs_f64() * 1000.0);
    // 文本切分（与 api_v2.py 一致：text_split_method 默认 cut5，非 cut0 时始终切分）
    let segments: Vec<String> = if req.text_split_method != "cut0" {
        split_text_cut5(&req.text)
    } else {
        vec![req.text.clone()]
    };
    if segments.is_empty() {
        anyhow::bail!("text split produced no segments");
    }
    crate::logd!(1, "[SPLIT] {} -> {} 段: {:?}", req.text.chars().count(), segments.len(),
        segments.iter().map(|s| s.chars().count()).collect::<Vec<_>>());
    let t_start = std::time::Instant::now();
    // 1) 逐段文本特征（async；Rust 提取在 spawn_blocking 中执行）
    let prompts = refs[0].prompt_semantic.clone();
    let mut feats: Vec<SegmentFeat> = Vec::with_capacity(segments.len());
    for seg in &segments {
        let t_seg = std::time::Instant::now();
        let ft = segment_feature(state, req, seg, &prompts, version).await?;
        crate::logd!(2, "[TEXT] seg {:?}: phones={} (prompt={}+text={}) bert={} 耗时={:.0}ms",
            seg, ft.phones.len(), ft.phones.len() - ft.text_phones.len(), ft.text_phones.len(),
            ft.bert.len() / 1024, t_seg.elapsed().as_secs_f64() * 1000.0);
        feats.push(ft);
    }
    let t_text_all = t_start.elapsed().as_millis();
    crate::logd!(1, "[TEXT] 全部分段文本特征完成: {}ms ({} 段)", t_text_all, segments.len());
    // 2) 双线程流水线：线程A 逐段 AR（池租借）→ 有界 channel；线程B 逐段 SoVITS（池租借）→ 拼接
    let seed = req.seed;
    let top_k = req.top_k.max(1) as usize;
    let top_p = req.top_p;
    let temp = req.temperature;
    let rp = req.repetition_penalty;
    let speed = req.speed_factor;
    let (code_tx, code_rx) = std::sync::mpsc::sync_channel::<std::result::Result<(Vec<i64>, usize), String>>(2);
    // async 侧从模型池租借 AR/SoVITS 实例（整请求持有；池 N=2 → 至多 2 请求并发推理）
    let ar_g = state.ar.acquire().await;
    let sov_g = state.sovits.acquire().await;
    let err_slot = Arc::new(Mutex::new(None::<String>));
    let feats_a = feats.clone();
    let err_a = err_slot.clone();
    let ar_thread = std::thread::spawn(move || {
        let mut ar = ar_g;
        for (idx, ft) in feats_a.iter().enumerate() {
            let mut rng: Box<dyn rand::RngCore> = if seed >= 0 {
                Box::new(rand::rngs::StdRng::seed_from_u64(seed as u64))
            } else {
                Box::new(rand::thread_rng())
            };
            let t_ar0 = std::time::Instant::now();
            // 最小长度保护（按请求传入，避免进程级 env 并发覆盖）：保证每段生成完整文本
            let min_len = 2 * ft.text_phones.len();
            let out = ar.get_mut().generate(
                &ft.phones, &ft.bert, &ft.prompts, &ft.mask,
                Some(top_k), top_p, temp, rp, 50 * 54, min_len, &mut rng,
            );
            match out {
                Ok(o) => {
                    crate::logd!(2, "[AR] seg[{idx}] tokens={} gen_len={} 耗时={:.0}ms ({:.1}ms/token)",
                        o.tokens.len(), o.gen_len,
                        t_ar0.elapsed().as_secs_f64() * 1000.0,
                        t_ar0.elapsed().as_secs_f64() * 1000.0 / o.tokens.len().max(1) as f64);
                    if code_tx.send(Ok((o.pred_semantic, idx))).is_err() { break; }
                }
                Err(e) => {
                    crate::logd!(0, "[AR] seg[{idx}] FAILED: {e}");
                    *err_a.lock().unwrap() = Some(format!("ar[{idx}]: {e}"));
                    let _ = code_tx.send(Err(format!("ar[{idx}]: {e}")));
                    break;
                }
            }
        }
    });
    let feats_b = feats;
    let refs_b = refs;
    let err_b = err_slot.clone();
    let sov_thread = std::thread::spawn(move || {
        let mut dec = sov_g;
        let dec = dec.get_mut();
        let mut audio: Vec<f32> = Vec::new();
        while let Ok(msg) = code_rx.recv() {
            let (codes, idx) = match msg {
                Ok(v) => v,
                Err(e) => { *err_b.lock().unwrap() = Some(e); break; }
            };
            let ft = &feats_b[idx];
            let mut rng: Box<dyn rand::RngCore> = if seed >= 0 {
                Box::new(rand::rngs::StdRng::seed_from_u64((seed + 1) as u64))
            } else {
                Box::new(rand::thread_rng())
            };
            let frames = if (speed - 1.0).abs() < 1e-6 {
                2 * codes.len()
            } else {
                dec.speed_target_frames(codes.len(), speed)
            };
            let mut noise = vec![0.0f32; 192 * frames];
            for v in noise.iter_mut() {
                let u1: f64 = rng.gen_range(1e-12..1.0);
                let u2: f64 = rng.gen_range(0.0..1.0);
                *v = ((-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()) as f32;
            }
            let t_sov0 = std::time::Instant::now();
            let seg_audio = if refs_b.len() > 1 {
                let refs_data: Vec<(Vec<f32>, Vec<f32>)> = refs_b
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
                dec.decode_multiref(&codes, &ft.text_phones, &r_slices, &noise, speed)
            } else {
                let rf = &refs_b[0];
                let refer: Vec<f32> = rf.refer_spec.iter().flatten().copied().collect();
                let sv_emb: Vec<f32> = rf.sv_emb.clone();
                if (speed - 1.0).abs() < 1e-6 {
                    dec.decode(&codes, &ft.text_phones, &refer, &sv_emb, &noise)
                } else {
                    dec.decode_speed(&codes, &ft.text_phones, &refer, &sv_emb, &noise, speed)
                }
            };
            match seg_audio {
                Ok(a) => {
                    crate::logd!(2, "[SoVITS] seg[{idx}] codes={} frames={} audio_samples={} 耗时={:.0}ms",
                        codes.len(), frames, a.len(), t_sov0.elapsed().as_secs_f64() * 1000.0);
                    audio.extend_from_slice(&a);
                }
                Err(e) => { crate::logd!(0, "[SoVITS] seg[{idx}] FAILED: {e}"); *err_b.lock().unwrap() = Some(format!("sovits[{idx}]: {e}")); break; }
            }
        }
        audio
    });
    let _ = ar_thread.join();
    let audio = sov_thread.join().map_err(|_| anyhow::anyhow!("sovits thread panicked"))?;
    if let Some(e) = err_slot.lock().unwrap().clone() {
        anyhow::bail!("{e}");
    }
    let t_synth = t_start.elapsed().as_millis();
    // 后处理
    let maxx = audio.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
    let norm: Vec<f32> = if maxx > 1.0 { audio.iter().map(|&v| v / maxx).collect() } else { audio };
    let samples: Vec<i16> = norm.iter().map(|&v| (v * 32768.0) as i16).collect();
    let bytes = match media.as_str() {
        "raw" => samples.iter().flat_map(|s| s.to_le_bytes()).collect(),
        "aac" => {
            let samples_c = samples;
            tokio::task::spawn_blocking(move || transcode_ffmpeg(&samples_c, 32000, &["-c:a", "aac", "-b:a", "192k", "-f", "adts"]))
                .await.map_err(|e| anyhow::anyhow!("transcode join: {e}"))??
        }
        "ogg" => {
            let samples_c = samples;
            tokio::task::spawn_blocking(move || transcode_ffmpeg(&samples_c, 32000, &["-c:a", "libvorbis", "-q:a", "4", "-f", "ogg"]))
                .await.map_err(|e| anyhow::anyhow!("transcode join: {e}"))??
        }
        _ => pack_wav(&samples, 32000),
    };
    let t_post = t_start.elapsed().as_millis() - t_synth;
    let t_all = t_start.elapsed().as_millis();
    crate::logd!(1, "[PERF] request: segments={} text_all={}ms synth={}ms post={}ms total={}ms audio_samples={} ({:.2}s@32k)",
        segments.len(), t_text_all, t_synth, t_post, t_all, norm.len(), norm.len() as f64 / 32000.0);
    Ok((bytes, media))
}

fn flat(m: &[Vec<f32>]) -> Vec<f32> {
    m.iter().flatten().copied().collect()
}

// ---------- /set_* 与 /control ----------
async fn set_refer_audio(State(state): State<AppState>, Query(q): Query<RefReq>) -> Response {
    match get_ref_feature(&state, &q.refer_audio_path, &state.version).await {
        Ok(rf) => {
            // 重新设置参考后清空缓存：旧 {version:path} 特征不再命中（避免参考被覆盖后仍用旧特征）
            state.ref_cache.lock().unwrap().clear();
            // 重新插入刚计算的参考（与旧键同路径则覆盖；不同路径则旧文件特征被淘汰）
            state.ref_cache.lock().unwrap().insert(format!("{}:{}", state.version, q.refer_audio_path), rf);
            Json(OkResp { message: "success".into() }).into_response()
        }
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
            // step 文件按当前模型变体选择（与 main.rs 一致：P3/NKV 优先级）
            let nkv = std::env::var("AR_MODEL_NKV").map(|v| v == "1").unwrap_or(false);
            let p3 = std::env::var("AR_MODEL_P3").map(|v| v == "1").unwrap_or(false);
            let step_path = if p3 {
                format!("{dir}/ar_step_p3.onnx")
            } else if nkv {
                format!("{dir}/ar_step_nkv.onnx")
            } else {
                format!("{dir}/ar_step.onnx")
            };
            let mut v = Vec::with_capacity(state.ar.capacity());
            for _ in 0..state.ar.capacity() {
                match ArModel::new(&prompt_path, &step_path, 512, 16, 1024) {
                    Ok(m) => v.push(m),
                    Err(e) => return (
                        axum::http::StatusCode::BAD_REQUEST,
                        Json(serde_json::json!({"message": "change gpt weight failed", "Exception": e.to_string()})),
                    )
                        .into_response(),
                }
            }
            state.ar.swap_all(v);
            Json(OkResp { message: "success".into() }).into_response()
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
            let mut v = Vec::with_capacity(state.sovits.capacity());
            for _ in 0..state.sovits.capacity() {
                match SoVitsDecoder::new(&path) {
                    Ok(m) => v.push(m),
                    Err(e) => return (
                        axum::http::StatusCode::BAD_REQUEST,
                        Json(serde_json::json!({"message": "change sovits weight failed", "Exception": e.to_string()})),
                    )
                        .into_response(),
                }
            }
            state.sovits.swap_all(v);
            Json(OkResp { message: "success".into() }).into_response()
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
            // 真正重载模型：以相同参数拉起新实例，当前进程退出（无人值守亦可恢复）
            let version = state.version.clone();
            let models_dir = state.model_dir.clone();
            let verbose = state.verbose;
            let restart_info = format!("restart initiated ({} {})", version, models_dir);
            std::thread::spawn(move || {
                std::thread::sleep(std::time::Duration::from_millis(200));
                let exe = std::env::current_exe().unwrap_or_default();
                let mut cmd = std::process::Command::new(&exe);
                cmd.arg(&version);
                if !models_dir.is_empty() && models_dir != "models" {
                    cmd.arg("--models-dir").arg(&models_dir);
                }
                if verbose > 0 {
                    cmd.arg("--verbose").arg(verbose.to_string());
                }
                // 让子进程继承工作目录与环境（模型相对路径/ORT_DYLIB_PATH 等一致）
                match cmd.spawn() {
                    Ok(_) => { std::process::exit(0); }
                    Err(e) => {
                        eprintln!("[restart] spawn failed: {e}");
                        std::process::exit(1);
                    }
                }
            });
            Json(OkResp { message: restart_info }).into_response()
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
            let tm = tm.clone();
            let text = req.text.clone();
            match tokio::task::spawn_blocking(move || tm.extract(&text)).await {
                Ok(Ok((pid, w2p, bert, norm))) => {
                    let resp = TextResp { phones_id: pid, word2ph: w2p, norm_text: norm, bert };
                    Json(resp).into_response()
                }
                Ok(Err(e)) => (StatusCode::INTERNAL_SERVER_ERROR, format!("rust text: {}", e)).into_response(),
                Err(e) => (StatusCode::INTERNAL_SERVER_ERROR, format!("text join: {e}")).into_response(),
            }
        }
        None => (StatusCode::BAD_GATEWAY, "text_model not loaded".to_string()).into_response(),
    }
}

async fn text_get_handler(State(state): State<AppState>, Query(req): Query<TextReq>) -> Response {
    text_handler(State(state), Json(req)).await
}
