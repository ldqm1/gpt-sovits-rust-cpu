//! P5 综合性能报告（非流式 + 流式，运行时长 + 各阶段分解）
//! 非流式：生产 cut5 分块 + prompt_text + 双线程流水线（AR∥SoVITS）→ 墙钟 critical path
//! 流式：generate_streaming(chunk=24) + decode_stream_prompt/step 逐块解码 + SOLA → 首音频延迟 + 总时长
//! 内存占用由外部 PowerShell 采样（测试打印 PID）。
//!
//! 运行：set RAYON_NUM_THREADS=4&& set AR_MODEL_P3=1&& set AR_THREADS=8&& set SOVITS_THREADS=4&&
//!        set ORT_DYLIB_PATH=...&& cargo test --release --test perf_report -- --nocapture

use std::io::Write;
use std::sync::mpsc;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use gpt_sovits_rs::api::pack_wav;
use gpt_sovits_rs::ar::ArModel;
use gpt_sovits_rs::ref_feat::RefFeatureModel;
use gpt_sovits_rs::sovits::SoVitsDecoder;
use gpt_sovits_rs::text_model::TextModel;
use rand::{Rng, SeedableRng};

const TEXT_NORMAL: &str = "你好，我今年25岁，住在北京。今天气温20摄氏度，我买了3个苹果花了5块钱。";
const PROMPT_TEXT: &str = "这里的街道那么漂亮，还有大大的圣诞树，言叶都是第一次见到呢";
const STREAM_CHUNK: usize = 24;
const OVERLAP: usize = 2;
const UP_RATE: usize = 1280;

fn split_cut5(text: &str) -> Vec<String> {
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
            if !cur.trim().is_empty() { segs.push(cur.clone()); }
            cur.clear();
        }
    }
    if !cur.trim().is_empty() { segs.push(cur); }
    segs
}

fn prod_noise(seed: u64, frames: usize) -> Vec<f32> {
    let mut nrng = rand::rngs::StdRng::seed_from_u64(seed);
    let mut noise = vec![0.0f32; 192 * frames];
    for v in noise.iter_mut() {
        let u1: f64 = nrng.gen_range(1e-12..1.0);
        let u2: f64 = nrng.gen_range(0.0..1.0);
        *v = ((-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()) as f32;
    }
    noise
}

/// 生产 SOLA 拼接（复刻 api.rs sola_algorithm）
fn sola_algorithm(f1: &[f32], f2: &[f32], overlap_len: usize) -> Vec<f32> {
    use rayon::prelude::*;
    const SEARCH: usize = 320;
    let w1 = &f1[f1.len() - overlap_len..];
    let w2 = &f2[..overlap_len + SEARCH];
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
        if score > best_score { best_score = score; best = i; }
    }
    let mut out = f1[..f1.len() - overlap_len].to_vec();
    let mut f2_ = f2[best..].to_vec();
    for j in 0..overlap_len {
        let n = overlap_len * 2;
        let win = 0.5 - 0.5 * (2.0 * std::f64::consts::PI * j as f64 / n as f64).cos();
        f2_[j] = (win as f32) * f2_[j] + (1.0 - win as f32) * w1[j];
    }
    out.extend_from_slice(&f2_);
    out
}

#[test]
fn perf_report() {
    println!("== 环境 ==");
    println!(
        "AR_THREADS={:?} SOVITS_THREADS={:?} RAYON_NUM_THREADS={:?} AR_MODEL_P3={:?}",
        std::env::var("AR_THREADS"), std::env::var("SOVITS_THREADS"),
        std::env::var("RAYON_NUM_THREADS"), std::env::var("AR_MODEL_P3"),
    );
    println!("PID={}", std::process::id()); // 供外部内存采样

    let dir = std::path::Path::new("target/perf_report");
    std::fs::create_dir_all(dir).unwrap();
    let csv_name = format!("perf_report_{}.csv", SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_millis()).unwrap_or(0));
    let csv_path = dir.join(&csv_name);
    let mut csv = std::fs::File::create(&csv_path).unwrap();
    writeln!(csv, "mode,phase,ms,note").unwrap();

    let ar_step_file = if std::env::var("AR_MODEL_P3").map(|v| v == "1").unwrap_or(false) {
        "models/onnx/ar_step_p3.onnx"
    } else {
        "models/onnx/ar_step.onnx"
    };
    let mut ar = ArModel::new("models/onnx/ar_prompt.onnx", ar_step_file, 512, 16, 1024).unwrap();
    let mut dec = SoVitsDecoder::new("models/onnx/sovits_decode.onnx").unwrap();
    let mut refm = RefFeatureModel::new("models/onnx").unwrap();
    let tm = TextModel::load("models/g2pw", "models/jieba_export", "models/tokenizer/tokenizer.json", "models/onnx/bert_zh.onnx").unwrap();

    // 启动预热（与生产 main.rs 一致）
    ar.warmup().unwrap();
    dec.warmup().unwrap();

    let t0 = Instant::now();
    let rf = refm.extract("testcases/ref_audio/ref_audio_48k_mono.wav").unwrap();
    let ref_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let prompts = rf.prompt_semantic.clone();
    let refer: Vec<f32> = rf.refer_spec.iter().flatten().copied().collect();
    let sv_emb = rf.sv_emb.clone();
    let (prompt_ph, _w2ph, prompt_bert, _norm) = tm.extract(PROMPT_TEXT).unwrap();
    println!("[报告] ref 特征 {ref_ms:.1} ms, prompt_text 音素 {}", prompt_ph.len());
    writeln!(csv, "common,ref_extract,{ref_ms:.1},cold_start_cached").unwrap();

    // ============ 非流式：生产 cut5 + 双线程流水线 ============
    println!("\n======== 非流式（生产 cut5 5 段 + AR∥SoVITS 流水线） ========");
    let segs = split_cut5(TEXT_NORMAL);
    let np = prompt_ph.len();
    struct Seg { phones: Vec<i64>, bert: Vec<f32>, text_ph: Vec<i64>, mask: Vec<bool> }
    let mut feats: Vec<Seg> = Vec::new();
    for s in &segs {
        let (text_ph, _w, text_bert, _n) = tm.extract(s).unwrap();
        let nt = text_ph.len();
        let mut phones = Vec::with_capacity(np + nt);
        phones.extend_from_slice(&prompt_ph);
        phones.extend_from_slice(&text_ph);
        let mut bert = vec![0.0f32; 1024 * (np + nt)];
        for c in 0..np { for r in 0..1024 { bert[r * (np + nt) + c] = prompt_bert[r * np + c]; } }
        for c in 0..nt { for r in 0..1024 { bert[r * (np + nt) + np + c] = text_bert[r * nt + c]; } }
        let mask = ArModel::build_mask(np + nt, prompts.len(), 16);
        feats.push(Seg { phones, bert, text_ph, mask });
    }
    let seed = 12345u64;
    let feats_arc = std::sync::Arc::new(feats);
    // 非流式线程用 clone（prompts/refer/sv_emb 原值留给流式段）
    let prompts_n = prompts.clone();
    let refer_n = refer.clone();
    let sv_emb_n = sv_emb.clone();
    let t_pipe = Instant::now();
    let (tx, rx) = mpsc::sync_channel::<std::result::Result<(Vec<i64>, usize), String>>(2);
    let ar_t = {
        let feats = feats_arc.clone();
        std::thread::spawn(move || {
            let mut ar = ar;
            for (idx, ft) in feats.iter().enumerate() {
                std::env::set_var("AR_MIN_LEN", (2 * ft.text_ph.len()).to_string());
                let mut rng = rand::rngs::StdRng::seed_from_u64(seed + idx as u64);
                let out = ar.generate(&ft.phones, &ft.bert, &prompts_n, &ft.mask, Some(5), 1.0, 1.0, 1.35, 50 * 54, &mut rng).unwrap();
                if tx.send(Ok((out.pred_semantic, idx))).is_err() { break; }
            }
        })
    };
    let sov_t = {
        let feats = feats_arc.clone();
        std::thread::spawn(move || {
            let mut dec = dec;
            let mut audio: Vec<f32> = Vec::new();
            while let Ok(msg) = rx.recv() {
                let (codes, idx) = msg.map_err(|_| ()).unwrap();
                let ft = &feats[idx];
                let noise = prod_noise(seed + 1 + idx as u64, 2 * codes.len());
                let a = dec.decode(&codes, &ft.text_ph, &refer_n, &sv_emb_n, &noise).unwrap();
                audio.extend_from_slice(&a);
            }
            audio
        })
    };
    let _ = ar_t.join();
    let audio_norm = sov_t.join().unwrap();
    let pipe_ms = t_pipe.elapsed().as_secs_f64() * 1000.0;
    let dur_norm = audio_norm.len() as f64 / 32000.0;
    println!("非流式流水线墙钟 = {pipe_ms:.1} ms → 成品 {dur_norm:.2}s 音频");
    writeln!(csv, "normal,pipeline_wall,{pipe_ms:.1},critical_path").unwrap();
    writeln!(csv, "normal,audio_seconds,{dur_norm:.3},32k_mono").unwrap();
    let maxx = audio_norm.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
    let pcm: Vec<i16> = audio_norm.iter().map(|&v| (v / maxx.max(1.0) * 32768.0) as i16).collect();
    let wav = pack_wav(&pcm, 32000);
    let p = dir.join("normal_voice.wav");
    std::fs::write(&p, &wav).unwrap();
    println!("已存: {}", p.display());

    // ============ 流式：generate_streaming + decode_stream_prompt/step + SOLA ============
    println!("\n======== 流式（chunk={STREAM_CHUNK}, overlap={OVERLAP}，生产真流式路径） ========");
    // 重建模型（上面 move 进线程了）
    let mut ar = ArModel::new("models/onnx/ar_prompt.onnx", ar_step_file, 512, 16, 1024).unwrap();
    let mut dec = SoVitsDecoder::new("models/onnx/sovits_decode.onnx").unwrap();
    ar.warmup().unwrap();
    dec.warmup().unwrap();
    // 单段流式（用流式文本，生产流式一般不分段，直接整句流式）
    let text_stream = "这是一段用于流式语音合成的测试文本，用来测量首个音频块的输出时间。";
    let (text_ph, _w, text_bert, _n) = tm.extract(text_stream).unwrap();
    let nt = text_ph.len();
    let mut phones = Vec::with_capacity(np + nt);
    phones.extend_from_slice(&prompt_ph);
    phones.extend_from_slice(&text_ph);
    let mut bert = vec![0.0f32; 1024 * (np + nt)];
    for c in 0..np { for r in 0..1024 { bert[r * (np + nt) + c] = prompt_bert[r * np + c]; } }
    for c in 0..nt { for r in 0..1024 { bert[r * (np + nt) + np + c] = text_bert[r * nt + c]; } }
    let mask = ArModel::build_mask(np + nt, prompts.len(), 16);
    std::env::set_var("AR_MIN_LEN", (2 * nt).to_string());

    // 线程A：AR streaming；线程B：SoVITS 逐块（与生产 run_tts_streaming_handler 一致）
    let (tok_tx, tok_rx) = mpsc::sync_channel::<(Vec<i64>, bool)>(8);
    let stream_start = Instant::now();
    // 记录每 chunk 的 AR 发送时刻（相对 stream_start）
    let ar_send_times: std::sync::Arc<std::sync::Mutex<Vec<f64>>> = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
    let ar_send_times2 = ar_send_times.clone();
    let ar_th = {
        let mut ar = ar;
        std::thread::spawn(move || {
            let mut rng = rand::rngs::StdRng::seed_from_u64(seed);
            ar.generate_streaming(
                &phones, &bert, &prompts, &mask, Some(5), 1.0, 1.0, 1.35, 50 * 54, STREAM_CHUNK,
                |ct, is_final| {
                    ar_send_times2.lock().unwrap().push(stream_start.elapsed().as_secs_f64() * 1000.0);
                    tok_tx.send((ct.to_vec(), is_final)).map_err(|_| anyhow::anyhow!("closed"))?;
                    Ok(())
                },
                &mut rng,
            ).unwrap();
        })
    };
    let sov_th = std::thread::spawn(move || {
        let mut dec = dec;
        let mut prev: Vec<i64> = Vec::new();
        let mut is_first = true;
        let mut last_latent: Option<Vec<f32>> = None;
        let mut last_audio: Option<Vec<f32>> = None;
        let mut chunk_cnt = 0usize;
        let mut first_audio_ms: Option<f64> = None;
        let mut chunk_times: Vec<f64> = Vec::new();
        let mut chunk_done: Vec<f64> = Vec::new();
        let mut all_audio: Vec<f32> = Vec::new();
        while let Ok((ct, is_final)) = tok_rx.recv() {
            let chunk_t0 = Instant::now();
            prev.extend_from_slice(&ct);
            let chunk_len = ct.len();
            chunk_cnt += 1;
            let nlen = if is_first { 2 * prev.len() } else { (chunk_len + OVERLAP) * 2 };
            let noise = prod_noise(seed + 1 + chunk_cnt as u64, nlen);
            let (audio, latent) = if is_first {
                dec.decode_stream_prompt(&prev, &text_ph, &refer, &sv_emb, &noise).unwrap()
            } else {
                let rl = (chunk_len + OVERLAP) as i64 * 2;
                let of = last_latent.as_ref().map(|gl| {
                    let fl = gl.len() / 192;
                    let mut o = Vec::with_capacity(192 * 4);
                    for c in 0..192 { o.extend_from_slice(&gl[c * fl + fl - 4..c * fl + fl]); }
                    o
                });
                dec.decode_stream_step(&prev, &text_ph, &refer, &sv_emb, &noise, rl, of.as_deref().unwrap()).unwrap()
            };
            let chunk_el = chunk_t0.elapsed().as_secs_f64() * 1000.0;
            chunk_times.push(chunk_el);
            chunk_done.push(stream_start.elapsed().as_secs_f64() * 1000.0);
            let audio_chunk = if is_first && !is_final {
                audio[..audio.len() - OVERLAP * UP_RATE].to_vec()
            } else if !is_first && !is_final {
                let last = last_audio.as_ref().unwrap();
                let sola = sola_algorithm(last, &audio, OVERLAP * UP_RATE);
                sola[last.len() - OVERLAP * UP_RATE..sola.len() - OVERLAP * UP_RATE].to_vec()
            } else if !is_first && is_final {
                let last = last_audio.as_ref().unwrap();
                let sola = sola_algorithm(last, &audio, OVERLAP * UP_RATE);
                sola[last.len() - OVERLAP * UP_RATE..].to_vec()
            } else {
                audio.clone()
            };
            if first_audio_ms.is_none() {
                first_audio_ms = Some(stream_start.elapsed().as_secs_f64() * 1000.0);
            }
            all_audio.extend_from_slice(&audio_chunk);
            last_latent = Some(latent);
            last_audio = Some(audio);
            is_first = false;
        }
        (all_audio, first_audio_ms, chunk_times, chunk_done)
    });
    let _ = ar_th.join();
    let (audio_stream, first_audio_ms, chunk_times, chunk_done) = sov_th.join().unwrap();
    let ar_send = ar_send_times.lock().unwrap().clone();
    let stream_wall = stream_start.elapsed().as_secs_f64() * 1000.0;
    let dur_stream = audio_stream.len() as f64 / 32000.0;
    println!("流式墙钟 = {stream_wall:.1} ms（首音频 {:.1} ms）", first_audio_ms.unwrap_or(0.0));
    println!("chunk 数 = {}", chunk_times.len());
    println!("== 逐 chunk 实时性分析（chunk=24 token → 播放预算 {STREAM_CHUNK}*1280/32000 = {} ms） ==", STREAM_CHUNK * UP_RATE as usize * 1000 / 32000);
    println!("  #  | AR到达ms | SoVITS完成ms | SoVITS耗时ms | 块间间隔ms | 预算{}ms 覆盖?", STREAM_CHUNK * UP_RATE as usize * 1000 / 32000);
    for i in 0..chunk_times.len() {
        let at = ar_send.get(i).copied().unwrap_or(0.0);
        let done = chunk_done[i];
        let el = chunk_times[i];
        let gap = if i == 0 { done } else { done - chunk_done[i - 1] };
        let budget = (STREAM_CHUNK as f64 * UP_RATE as f64) / 32000.0 * 1000.0;
        let cover = if gap <= budget { "✓" } else { "✗" };
        println!("  {i:2} | {at:9.0} | {done:11.0} | {el:8.0} | {gap:8.0} | {cover}");
    }
    let budget = (STREAM_CHUNK as f64 * UP_RATE as f64) / 32000.0 * 1000.0;
    let avg_gap = if chunk_times.len() > 1 { (chunk_done[chunk_times.len() - 1] - chunk_done[0]) / (chunk_times.len() - 1) as f64 } else { 0.0 };
    println!("平均块间间隔 {avg_gap:.0} ms vs 预算 {budget:.0} ms → 生成速率 {} 播放速率", if avg_gap <= budget { "≥" } else { "<" });
    println!("流式成品 {dur_stream:.2}s 音频");

    // ============ PREBUFFER 模拟：缓冲满才开始播放（1x 消费），找最小无卡顿预缓冲 ============
    // 每块音频时长（去重叠前）：chunk_i 的音频毫秒 = 该块 token 数 × 1280 / 32000 × 1000
    // 生产 prebuffer 按"累计音频字节 ≥ PREBUFFER_MS×64"触发播放
    println!("\n== PREBUFFER_MS 模拟（生产 pacing：缓冲满才开始播放，1x 消费） ==");
    // 先算每块累计音频时长（块音频 = chunk_len*UP_RATE 样本 → ms；首块去 overlap 用全量近似）
    // 从 chunk_done 推块长：非首块 = STREAM_CHUNK(+尾块)，首块也是 STREAM_CHUNK
    let mut cum_audio_ms = 0.0f64;
    let mut cum_audio: Vec<f64> = Vec::new();
    for i in 0..chunk_times.len() {
        let len = if i == chunk_times.len() - 1 { dur_stream * 1000.0 - cum_audio_ms } else { budget };
        cum_audio_ms += len;
        cum_audio.push(cum_audio_ms);
    }
    let total_ms = cum_audio_ms;
    println!("总音频 {total_ms:.0} ms, 各块累计音频 = {:?}", cum_audio.iter().map(|x| format!("{x:.0}")).collect::<Vec<_>>());
    for pb in [0u64, 500, 800, 1000, 1200, 1500, 1800, 2000, 2500] {
        // 播放开始时刻：首块完成后，累计音频 ≥ pb 的块完成时刻（生产按字节缓冲）
        let mut play_start = f64::MAX;
        for i in 0..chunk_times.len() {
            if cum_audio[i] >= pb as f64 {
                play_start = chunk_done[i];
                break;
            }
        }
        if play_start == f64::MAX { play_start = chunk_done[chunk_times.len() - 1]; }
        // 模拟 1x 播放：检查任意时刻 buffer = 累计到达音频 - 已播放音频 ≥ 0
        let mut min_buffer = f64::MAX;
        let mut underflow = false;
        for i in 0..chunk_times.len() {
            // 在该块完成时刻：累计到达 = cum_audio[i]，已播放 = max(0, (chunk_done[i] - play_start)/1000*32000/1280/... 简化为 ms)
            let consumed = if chunk_done[i] >= play_start { chunk_done[i] - play_start } else { 0.0 };
            let buf = cum_audio[i] - consumed;
            if buf < min_buffer { min_buffer = buf; }
            if buf < 0.0 { underflow = true; }
        }
        // 结尾：播放到最后一块音频所需的剩余时间也要覆盖
        let end_consumed = total_ms; // 播放完所需 = 总音频
        let buf_end = total_ms - (chunk_done[chunk_times.len() - 1] - play_start);
        if buf_end < 0.0 { underflow = true; }
        let first_audio_delay = play_start; // 从流开始到首块音频可播
        println!("  PREBUFFER={pb:>4}ms: 播放开始={play_start:6.0}ms（首音频延迟） 最小buffer={min_buffer:7.0}ms {}",
            if underflow { "✗ 会卡顿" } else { "✓ 全程流畅" });
        writeln!(csv, "prebuffer,{pb},{play_start:.0},{},\"min_buffer={min_buffer:.0}\"", if underflow { "stall" } else { "smooth" }).unwrap();
    }
    writeln!(csv, "stream,stream_wall,{stream_wall:.1},ar_stream+chunk_decode").unwrap();
    writeln!(csv, "stream,first_audio_ms,{:.1},chunk={STREAM_CHUNK}", first_audio_ms.unwrap_or(0.0)).unwrap();
    writeln!(csv, "stream,chunks,{},\"times={}\"", chunk_times.len(), chunk_times.iter().map(|x| format!("{x:.0}")).collect::<Vec<_>>().join(",")).unwrap();
    let avg_gap_csv = if chunk_times.len() > 1 { (chunk_done[chunk_times.len() - 1] - chunk_done[0]) / (chunk_times.len() - 1) as f64 } else { 0.0 };
    let budget = (STREAM_CHUNK as f64 * UP_RATE as f64) / 32000.0 * 1000.0;
    writeln!(csv, "stream,avg_chunk_interval,{avg_gap_csv:.1},budget={budget:.0}").unwrap();
    writeln!(csv, "stream,realtime_cover,{},\"avg_gap<=budget\"", if avg_gap_csv <= budget { "yes" } else { "no" }).unwrap();
    writeln!(csv, "stream,audio_seconds,{dur_stream:.3},32k_mono").unwrap();
    let maxx = audio_stream.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
    let pcm: Vec<i16> = audio_stream.iter().map(|&v| (v / maxx.max(1.0) * 32768.0) as i16).collect();
    let wav = pack_wav(&pcm, 32000);
    let p = dir.join("stream_voice.wav");
    std::fs::write(&p, &wav).unwrap();
    println!("已存: {}", p.display());

    println!("\n== CSV: {} ==", csv_path.display());
    println!("== PERF REPORT DONE ==");
}
