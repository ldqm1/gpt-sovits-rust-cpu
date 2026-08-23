//! 分模块耗时剖析（生产路径）：参考特征 / 文本特征 / AR 生成 / SoVITS 解码 / 后处理，
//! 逐模块计时 + 占比，供识别优化空间。
//! 生产路径 = prompt_text（参考文本）+ cut5 分块 + AR_MIN_LEN 最小长度保护。
//!
//! 运行：set RAYON_NUM_THREADS=4&& set AR_MODEL_P3=1&& set AR_THREADS=8&& set SOVITS_THREADS=8&&
//!        set ORT_DYLIB_PATH=...&& cargo test --release --test module_prof -- --nocapture

use std::io::Write;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use gpt_sovits_rs::api::pack_wav;
use gpt_sovits_rs::ar::ArModel;
use gpt_sovits_rs::ref_feat::RefFeatureModel;
use gpt_sovits_rs::sovits::SoVitsDecoder;
use gpt_sovits_rs::text_model::TextModel;
use rand::SeedableRng;

const TEXT_NORMAL: &str = "你好，我今年25岁，住在北京。今天气温20摄氏度，我买了3个苹果花了5块钱。";
// 参考音频（zh_case1 ref_audio_48k_mono.wav）对应的文本 —— 生产必须提供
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
fn module_prof() {
    println!("== 环境 ==");
    println!(
        "AR_THREADS={:?} SOVITS_THREADS={:?} RAYON_NUM_THREADS={:?} AR_MODEL_P3={:?}",
        std::env::var("AR_THREADS"), std::env::var("SOVITS_THREADS"),
        std::env::var("RAYON_NUM_THREADS"), std::env::var("AR_MODEL_P3"),
    );

    let dir = std::path::Path::new("target/tts_prod");
    std::fs::create_dir_all(dir).unwrap();
    let csv_name = format!("module_prof_{}.csv", SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_millis()).unwrap_or(0));
    let csv_path = dir.join(&csv_name);
    let mut csv = std::fs::File::create(&csv_path).unwrap();
    writeln!(csv, "module,phase,ms,note").unwrap();

    let ar_step_file = if std::env::var("AR_MODEL_P3").map(|v| v == "1").unwrap_or(false) {
        "models/onnx/ar_step_p3.onnx"
    } else if std::env::var("AR_MODEL_NKV").map(|v| v == "1").unwrap_or(false) {
        "models/onnx/ar_step_nkv.onnx"
    } else {
        "models/onnx/ar_step.onnx"
    };
    let mut ar = ArModel::new("models/onnx/ar_prompt.onnx", ar_step_file, 512, 16, 1024).unwrap();
    let mut dec = SoVitsDecoder::new("models/onnx/sovits_decode.onnx").unwrap();
    let mut refm = RefFeatureModel::new("models/onnx").unwrap();
    let tm = TextModel::load("models/g2pw", "models/jieba_export", "models/tokenizer/tokenizer.json", "models/onnx/bert_zh.onnx").unwrap();
    let wav_path = "testcases/ref_audio/ref_audio_48k_mono.wav";

    // ---------- 模块1：参考特征提取 ----------
    let t0 = Instant::now();
    let rf = refm.extract(wav_path).unwrap();
    let ref_ms = t0.elapsed().as_secs_f64() * 1000.0;
    println!("== 模块耗时（生产路径：prompt_text + cut5 分块） ==");
    println!("[1] ref 特征提取          {:>9.1} ms  (prompt_semantic={})", ref_ms, rf.prompt_semantic.len());
    writeln!(csv, "ref,extract,{ref_ms:.1},\"prompt_semantic={}\"", rf.prompt_semantic.len()).unwrap();
    let prompts = rf.prompt_semantic.clone();
    let refer: Vec<f32> = rf.refer_spec.iter().flatten().copied().collect();
    let sv_emb = rf.sv_emb.clone();

    // ---------- 模块2：prompt_text 特征提取（生产用 Arc 缓存，首请求算一次） ----------
    let t0 = Instant::now();
    let (prompt_ph, _w2ph, prompt_bert, _norm) = tm.extract(PROMPT_TEXT).unwrap();
    let prompt_text_ms = t0.elapsed().as_secs_f64() * 1000.0;
    println!("[2] prompt_text 特征提取   {:>9.1} ms  (音素={})", prompt_text_ms, prompt_ph.len());
    writeln!(csv, "prompt_text,extract,{prompt_text_ms:.1},\"phones={}\"", prompt_ph.len()).unwrap();

    let seed = 12345u64;

    // ---------- 模块3-5：逐段 text / AR / SoVITS ----------
    let segs = split_cut5(TEXT_NORMAL);
    let mut text_ms = Vec::new();
    let mut ar_ms = Vec::new();
    let mut sov_ms = Vec::new();
    let mut total_tokens = 0usize;
    let mut all_audio: Vec<f32> = Vec::new();

    for (i, s) in segs.iter().enumerate() {
        let (text_ph, _w2ph, text_bert, _norm) = tm.extract(s).unwrap();
        let nt = text_ph.len();
        let np = prompt_ph.len();
        let mut phones = Vec::with_capacity(np + nt);
        phones.extend_from_slice(&prompt_ph);
        phones.extend_from_slice(&text_ph);
        let mut bert = vec![0.0f32; 1024 * (np + nt)];
        for c in 0..np { for r in 0..1024 { bert[r * (np + nt) + c] = prompt_bert[r * np + c]; } }
        for c in 0..nt { for r in 0..1024 { bert[r * (np + nt) + np + c] = text_bert[r * nt + c]; } }
        let mask = ArModel::build_mask(np + nt, prompts.len(), 16);
        std::env::set_var("AR_MIN_LEN", (2 * nt).to_string());

        // [3] 文本特征（本段，归一化+音素化+BERT 全含在 tm.extract）
        let t0 = Instant::now();
        let (_tp, _w, _tb, _n) = tm.extract(s).unwrap(); // 计时用（结果与上面相同）
        let t = t0.elapsed().as_secs_f64() * 1000.0;
        text_ms.push(t);
        if i == 0 { writeln!(csv, "text,extract_per_seg,{t:.3},\"seg0 phones={nt}\"").unwrap(); }

        // [4] AR 生成
        let mut rng = rand::rngs::StdRng::seed_from_u64(seed + i as u64);
        let t0 = Instant::now();
        let out = ar.generate(&phones, &bert, &prompts, &mask, Some(5), 1.0, 1.0, 1.35, 50 * 54, &mut rng).unwrap();
        let t = t0.elapsed().as_secs_f64() * 1000.0;
        ar_ms.push(t);
        total_tokens += out.pred_semantic.len();
        if i == 0 { writeln!(csv, "ar,generate_per_seg,{t:.3},\"tokens={}\"", out.pred_semantic.len()).unwrap(); }

        // [5] SoVITS 解码
        let codes = out.pred_semantic;
        let noise = prod_noise(seed + 1 + i as u64, 2 * codes.len());
        let t0 = Instant::now();
        let audio = dec.decode(&codes, &text_ph, &refer, &sv_emb, &noise).unwrap();
        let t = t0.elapsed().as_secs_f64() * 1000.0;
        sov_ms.push(t);
        if i == 0 { writeln!(csv, "sovits,decode_per_seg,{t:.3},\"frames={}\"", 2 * codes.len()).unwrap(); }
        all_audio.extend_from_slice(&audio);
    }

    let t_text_avg = text_ms.iter().sum::<f64>() / text_ms.len() as f64;
    let t_ar_avg = ar_ms.iter().sum::<f64>() / ar_ms.len() as f64;
    let t_sov_avg = sov_ms.iter().sum::<f64>() / sov_ms.len() as f64;
    let sum_ar: f64 = ar_ms.iter().sum();
    let sum_sov: f64 = sov_ms.iter().sum();
    println!("[3] text 特征/段          {:>9.1} ms  (×{} 段)", t_text_avg, segs.len());
    println!("[4] AR 生成/段           {:>9.1} ms  (×{} 段, 合计 {:.1} ms, {total_tokens} token, {:.2} ms/token)", t_ar_avg, segs.len(), sum_ar, sum_ar / total_tokens as f64);
    println!("[5] SoVITS 解码/段       {:>9.1} ms  (×{} 段, 合计 {:.1} ms)", t_sov_avg, segs.len(), sum_sov);

    // ---------- 模块6：后处理 ----------
    let t0 = Instant::now();
    let maxx = all_audio.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
    let norm: Vec<f32> = if maxx > 1.0 { all_audio.iter().map(|&v| v / maxx).collect() } else { all_audio.clone() };
    let pcm: Vec<i16> = norm.iter().map(|&v| (v * 32768.0) as i16).collect();
    let wav = pack_wav(&pcm, 32000);
    let post_ms = t0.elapsed().as_secs_f64() * 1000.0;
    println!("[6] 后处理(norm+pack)     {:>9.1} ms  (wav {} B, 音频 {:.1}s)", post_ms, wav.len(), pcm.len() as f64 / 32000.0);
    writeln!(csv, "post,norm_pack,{post_ms:.3},\"wav_bytes={}\"", wav.len()).unwrap();

    // ---------- 汇总 ----------
    let total_no_ref = prompt_text_ms + t_text_avg * segs.len() as f64 + sum_ar + sum_sov + post_ms;
    let total_all = ref_ms + total_no_ref;
    println!("\n== 汇总（一次请求墙钟分解） ==");
    println!("  参考特征(缓存前)    {:>8.1} ms  {:5.1}%", ref_ms, 100.0 * ref_ms / total_all);
    println!("  prompt_text 特征     {:>8.1} ms  {:5.1}%", prompt_text_ms, 100.0 * prompt_text_ms / total_all);
    println!("  text 特征(所有段)    {:>8.1} ms  {:5.1}%", t_text_avg * segs.len() as f64, 100.0 * t_text_avg * segs.len() as f64 / total_all);
    println!("  AR 生成(所有段)      {:>8.1} ms  {:5.1}%", sum_ar, 100.0 * sum_ar / total_all);
    println!("  SoVITS 解码(所有段)  {:>8.1} ms  {:5.1}%", sum_sov, 100.0 * sum_sov / total_all);
    println!("  后处理               {:>8.1} ms  {:5.1}%", post_ms, 100.0 * post_ms / total_all);
    println!("  合计(含 ref)         {:>8.1} ms", total_all);
    println!("  合计(不含 ref 缓存)  {:>8.1} ms", total_no_ref);
    writeln!(csv, "total,with_ref,{total_all:.1},sum_all").unwrap();
    writeln!(csv, "total,no_ref,{total_no_ref:.1},sum_except_ref").unwrap();

    // 保留成品 wav 供试听
    let path = dir.join("module_prof_voice.wav");
    std::fs::write(&path, &wav).unwrap();
    println!("\n成品已存: {}（CSV: {}）", path.display(), csv_path.display());
    println!("== DONE ==");
}
