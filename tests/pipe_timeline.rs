//! P5.8 pipeline timeline：复刻生产双线程流水线（AR(i+1) ∥ SoVITS(i)）的真实墙钟，
//! 验证 critical path = max(AR, SoVITS) + 首段延迟，而非模块串行和。
//! 与 api.rs run_tts 结构一致：AR 线程逐段生成 → channel → SoVITS 线程逐段解码拼接。
//!
//! 运行：set RAYON_NUM_THREADS=4&& set AR_MODEL_P3=1&& set AR_THREADS=8&& set SOVITS_THREADS=8&&
//!        set ORT_DYLIB_PATH=...&& cargo test --release --test pipe_timeline -- --nocapture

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
    use rand::Rng;
    let mut nrng = rand::rngs::StdRng::seed_from_u64(seed);
    let mut noise = vec![0.0f32; 192 * frames];
    for v in noise.iter_mut() {
        let u1: f64 = nrng.gen_range(1e-12..1.0);
        let u2: f64 = nrng.gen_range(0.0..1.0);
        *v = ((-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()) as f32;
    }
    noise
}

#[test]
fn pipe_timeline() {
    println!("== 环境 ==");
    println!(
        "AR_THREADS={:?} SOVITS_THREADS={:?} RAYON_NUM_THREADS={:?} AR_MODEL_P3={:?}",
        std::env::var("AR_THREADS"), std::env::var("SOVITS_THREADS"),
        std::env::var("RAYON_NUM_THREADS"), std::env::var("AR_MODEL_P3"),
    );

    let dir = std::path::Path::new("target/tts_prod");
    std::fs::create_dir_all(dir).unwrap();
    let csv_name = format!("pipe_timeline_{}.csv", SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_millis()).unwrap_or(0));
    let csv_path = dir.join(&csv_name);
    let mut csv = std::fs::File::create(&csv_path).unwrap();
    writeln!(csv, "event,ms,note").unwrap();

    let ar_step_file = if std::env::var("AR_MODEL_P3").map(|v| v == "1").unwrap_or(false) {
        "models/onnx/ar_step_p3.onnx"
    } else {
        "models/onnx/ar_step.onnx"
    };
    // 双实例：AR 与 SoVITS 各自独立 session（生产从池租借）
    let mut ar = ArModel::new("models/onnx/ar_prompt.onnx", ar_step_file, 512, 16, 1024).unwrap();
    let mut dec = SoVitsDecoder::new("models/onnx/sovits_decode.onnx").unwrap();
    let mut refm = RefFeatureModel::new("models/onnx").unwrap();
    let tm = TextModel::load("models/g2pw", "models/jieba_export", "models/tokenizer/tokenizer.json", "models/onnx/bert_zh.onnx").unwrap();

    let t_req = Instant::now();
    let rf = refm.extract("testcases/ref_audio/ref_audio_48k_mono.wav").unwrap();
    let ref_ms = t_req.elapsed().as_secs_f64() * 1000.0;
    println!("[timeline] ref 特征: {ref_ms:.1} ms（生产有缓存，冷启动一次）");
    writeln!(csv, "ref_extract,{ref_ms:.1},cold_start").unwrap();

    // P5 启动预热：验证 warmup 消除首段初始化开销（生产在 main.rs 启动时预热）
    let tw = Instant::now();
    ar.warmup().unwrap();
    let ar_warm_ms = tw.elapsed().as_secs_f64() * 1000.0;
    let tw = Instant::now();
    dec.warmup().unwrap();
    let sov_warm_ms = tw.elapsed().as_secs_f64() * 1000.0;
    println!("[timeline] warmup: AR {ar_warm_ms:.1} ms, SoVITS {sov_warm_ms:.1} ms");
    writeln!(csv, "warmup_ar,{ar_warm_ms:.1},startup").unwrap();
    writeln!(csv, "warmup_sovits,{sov_warm_ms:.1},startup").unwrap();
    let prompts = rf.prompt_semantic.clone();
    let refer: Vec<f32> = rf.refer_spec.iter().flatten().copied().collect();
    let sv_emb = rf.sv_emb.clone();
    let (prompt_ph, _w2ph, prompt_bert, _norm) = tm.extract(PROMPT_TEXT).unwrap();

    // 每段特征预计算（生产逐段计算，这里预计算避免污染流水线计时；实际差异小）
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
    // 双线程流水线（与 run_tts 一致）：A=AR 逐段，B=SoVITS 逐段
    let t_pipe = Instant::now();
    let (tx, rx) = mpsc::sync_channel::<std::result::Result<(Vec<i64>, usize), String>>(2);
    let ar_t = {
        let feats = feats_arc.clone();
        std::thread::spawn(move || {
            let mut ar = ar;
            let mut ar_seg_times: Vec<f64> = Vec::new();
            for (idx, ft) in feats.iter().enumerate() {
                std::env::set_var("AR_MIN_LEN", (2 * ft.text_ph.len()).to_string());
                let mut rng = rand::rngs::StdRng::seed_from_u64(seed + idx as u64);
                let t0 = Instant::now();
                let out = ar.generate(&ft.phones, &ft.bert, &prompts, &ft.mask, Some(5), 1.0, 1.0, 1.35, 50 * 54, &mut rng).unwrap();
                ar_seg_times.push(t0.elapsed().as_secs_f64() * 1000.0);
                if tx.send(Ok((out.pred_semantic, idx))).is_err() { break; }
            }
            ar_seg_times
        })
    };
    let sov_t = {
        let feats = feats_arc.clone();
        std::thread::spawn(move || {
            let mut dec = dec;
            let mut audio: Vec<f32> = Vec::new();
            let mut sov_seg_times: Vec<f64> = Vec::new();
            while let Ok(msg) = rx.recv() {
                let (codes, idx) = msg.map_err(|_| ()).unwrap();
                let ft = &feats[idx];
                let mut rng = rand::rngs::StdRng::seed_from_u64(seed + 1 + idx as u64);
                let frames = 2 * codes.len();
                let mut noise = vec![0.0f32; 192 * frames];
                for v in noise.iter_mut() {
                    let u1: f64 = rng.gen_range(1e-12..1.0);
                    let u2: f64 = rng.gen_range(0.0..1.0);
                    *v = ((-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()) as f32;
                }
                let t0 = Instant::now();
                let a = dec.decode(&codes, &ft.text_ph, &refer, &sv_emb, &noise).unwrap();
                sov_seg_times.push(t0.elapsed().as_secs_f64() * 1000.0);
                audio.extend_from_slice(&a);
            }
            (audio, sov_seg_times)
        })
    };
    let ar_seg_times = ar_t.join().unwrap();
    let (audio, sov_seg_times) = sov_t.join().unwrap();
    let pipe_ms = t_pipe.elapsed().as_secs_f64() * 1000.0;

    println!("\n== 双线程流水线（{} 段） ==", segs.len());
    println!("AR 线程逐段: {:?}", ar_seg_times.iter().map(|x| format!("{x:.0}")).collect::<Vec<_>>());
    println!("SoVITS 线程逐段: {:?}", sov_seg_times.iter().map(|x| format!("{x:.0}")).collect::<Vec<_>>());
    let sum_ar: f64 = ar_seg_times.iter().sum();
    let sum_sov: f64 = sov_seg_times.iter().sum();
    println!("AR 合计 {:.0} ms, SoVITS 合计 {:.0} ms, 串行和 {:.0} ms", sum_ar, sum_sov, sum_ar + sum_sov);
    println!("== 流水线墙钟 = {pipe_ms:.1} ms（critical path） ==");
    println!("== 对比：串行和 = {:.1} ms → 流水线节省 {:.1}% ==", sum_ar + sum_sov, 100.0 * (1.0 - pipe_ms / (sum_ar + sum_sov)));
    writeln!(csv, "ar_sum,{sum_ar:.1},5 segments").unwrap();
    writeln!(csv, "sovits_sum,{sum_sov:.1},5 segments").unwrap();
    writeln!(csv, "serial_sum,{:.1},ar+sovits", sum_ar + sum_sov).unwrap();
    writeln!(csv, "pipeline_wall,{pipe_ms:.1},critical_path").unwrap();

    let maxx = audio.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
    let norm: Vec<f32> = if maxx > 1.0 { audio.iter().map(|&v| v / maxx).collect() } else { audio };
    let pcm: Vec<i16> = norm.iter().map(|&v| (v * 32768.0) as i16).collect();
    let wav = pack_wav(&pcm, 32000);
    let path = dir.join("pipe_timeline_voice.wav");
    std::fs::write(&path, &wav).unwrap();
    println!("成品: {}（{:.1}s 音频）", path.display(), pcm.len() as f64 / 32000.0);
    println!("CSV: {}", csv_path.display());
    println!("== DONE ==");
}
