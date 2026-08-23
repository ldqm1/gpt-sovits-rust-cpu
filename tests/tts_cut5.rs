//! 复刻生产 cut5 分块路径 + 参考文本（prompt_text）生成成品语音（普通 + 流式各一条）。
//! 与生产 /tts 完全一致：
//!   1) 参考音频提取 prompt_semantic/refer_spec/sv_emb；
//!   2) prompt_text（参考音频对应的文本）→ prompt_phones + prompt_bert；
//!   3) 正文按 cut5 切段 → 每段 phones = prompt_phones + text_phones、bert = prompt+text 拼接；
//!   4) AR 生成（AR_MIN_LEN 保护）→ SoVITS 解码 → 直接拼接（生产 run_tts 就是 extend 拼接）。
//!
//! 运行：set RAYON_NUM_THREADS=4&& set AR_MODEL_P3=1&& set AR_THREADS=8&& set SOVITS_THREADS=8&&
//!        set ORT_DYLIB_PATH=...&& cargo test --release --test tts_cut5 -- --nocapture

use std::io::Write;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use gpt_sovits_rs::api::pack_wav;
use gpt_sovits_rs::ar::ArModel;
use gpt_sovits_rs::ref_feat::RefFeatureModel;
use gpt_sovits_rs::sovits::SoVitsDecoder;
use gpt_sovits_rs::text_model::TextModel;
use rand::SeedableRng;

const TEXT_NORMAL: &str = "你好，我今年25岁，住在北京。今天气温20摄氏度，我买了3个苹果花了5块钱。";
const TEXT_STREAM: &str = "这是一段用于流式语音合成的测试文本，用来测量首个音频块的输出时间。";
// 参考音频（zh_case1 ref_audio_48k_mono.wav）对应的文本 —— 关键！
const PROMPT_TEXT: &str = "这里的街道那么漂亮，还有大大的圣诞树，言叶都是第一次见到呢";

/// 与生产 split_text_cut5 一致：按标点切段（小数点不误切）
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
fn tts_cut5_two_voices() {
    println!("== 环境 ==");
    println!(
        "AR_THREADS={:?} SOVITS_THREADS={:?} RAYON_NUM_THREADS={:?} AR_MODEL_P3={:?}",
        std::env::var("AR_THREADS"), std::env::var("SOVITS_THREADS"),
        std::env::var("RAYON_NUM_THREADS"), std::env::var("AR_MODEL_P3"),
    );

    let dir = std::path::Path::new("target/tts_prod");
    std::fs::create_dir_all(dir).unwrap();
    let csv_name = format!("tts_cut5_{}.csv", SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_millis()).unwrap_or(0));
    let csv_path = dir.join(&csv_name);
    let mut csv = std::fs::File::create(&csv_path).unwrap();
    writeln!(csv, "voice,mode,seg,phase,ms,note").unwrap();

    let ar_step_file = if std::env::var("AR_MODEL_P3").map(|v| v == "1").unwrap_or(false) {
        "models/onnx/ar_step_p3.onnx"
    } else if std::env::var("AR_MODEL_NKV").map(|v| v == "1").unwrap_or(false) {
        "models/onnx/ar_step_nkv.onnx"
    } else {
        "models/onnx/ar_step.onnx"
    };
    println!("AR step model: {ar_step_file}");
    let mut ar = ArModel::new("models/onnx/ar_prompt.onnx", ar_step_file, 512, 16, 1024).unwrap();
    let mut dec = SoVitsDecoder::new("models/onnx/sovits_decode.onnx").unwrap();
    let mut refm = RefFeatureModel::new("models/onnx").unwrap();
    let tm = TextModel::load("models/g2pw", "models/jieba_export", "models/tokenizer/tokenizer.json", "models/onnx/bert_zh.onnx").unwrap();
    let wav_path = "testcases/ref_audio/ref_audio_48k_mono.wav";

    // 1) 参考特征
    let rf = refm.extract(wav_path).unwrap();
    println!("ref_extract 完成 prompt_semantic={}", rf.prompt_semantic.len());
    let prompts = rf.prompt_semantic.clone();
    let refer: Vec<f32> = rf.refer_spec.iter().flatten().copied().collect();
    let sv_emb = rf.sv_emb.clone();

    // 2) prompt_text -> prompt_phones + prompt_bert（关键：提供参考文本）
    let (prompt_ph, _w2ph, prompt_bert, _norm) = tm.extract(PROMPT_TEXT).unwrap();
    println!("prompt_text 音素 = {}（golden prompt_phones_id = 56）", prompt_ph.len());
    println!("  prompt_text = {PROMPT_TEXT}");

    let seed = 12345u64;

    /// 一段正文：phones = prompt_phones + text_phones；bert = prompt+text 拼接；
    /// AR 生成（保护）→ SoVITS 解码 → 音频
    fn synth_segment(
        tm: &TextModel, ar: &mut ArModel, dec: &mut SoVitsDecoder,
        seg: &str, prompt_ph: &[i64], prompt_bert: &[f32],
        prompts: &[i64], refer: &[f32], sv_emb: &[f32], seed: u64,
    ) -> (Vec<f32>, usize) {
        let (text_ph, _w2ph, text_bert, _norm) = tm.extract(seg).unwrap();
        let np = prompt_ph.len();
        let nt = text_ph.len();
        // 与生产 segment_feature 一致：phones = prompt + text；bert 按列拼接 [1024, np+nt]
        let mut phones = Vec::with_capacity(np + nt);
        phones.extend_from_slice(prompt_ph);
        phones.extend_from_slice(&text_ph);
        let mut bert = vec![0.0f32; 1024 * (np + nt)];
        for c in 0..np {
            for r in 0..1024 {
                bert[r * (np + nt) + c] = prompt_bert[r * np + c];
            }
        }
        for c in 0..nt {
            for r in 0..1024 {
                bert[r * (np + nt) + np + c] = text_bert[r * nt + c];
            }
        }
        let mask = ArModel::build_mask(np + nt, prompts.len(), 16);
        // 最小长度保护：下限 = 2×文本音素数（golden 比例 2.7 token/音素；prompt 音素只是条件输入，不参与生成目标）
        std::env::set_var("AR_MIN_LEN", (2 * nt).to_string());
        let mut rng = rand::rngs::StdRng::seed_from_u64(seed);
        let out = ar.generate(&phones, &bert, prompts, &mask, Some(5), 1.0, 1.0, 1.35, 50 * 54, &mut rng).unwrap();
        let codes = out.pred_semantic;
        let noise = prod_noise(seed + 1, 2 * codes.len());
        // SoVITS decode 的 text 参数 = 仅文本音素（生产 ft.text_phones）
        let audio = dec.decode(&codes, &text_ph, refer, sv_emb, &noise).unwrap();
        (audio, codes.len())
    }

    for (mode, text, out_name) in [
        ("normal", TEXT_NORMAL, "normal_voice_cut5.wav"),
        ("stream", TEXT_STREAM, "stream_voice_cut5.wav"),
    ] {
        let segs = split_cut5(text);
        println!("\n======== {mode} 模式（cut5 分块，{} 段，带 prompt_text） ========", segs.len());
        for (i, s) in segs.iter().enumerate() {
            println!("  seg[{i}]: {:?}", s);
        }
        let t0 = Instant::now();
        let mut all_audio: Vec<f32> = Vec::new();
        let mut total_tokens = 0usize;
        for (i, s) in segs.iter().enumerate() {
            let ts = Instant::now();
            let (audio, ntok) = synth_segment(&tm, &mut ar, &mut dec, s, &prompt_ph, &prompt_bert, &prompts, &refer, &sv_emb, seed + i as u64);
            let ms = ts.elapsed().as_secs_f64() * 1000.0;
            println!("  seg[{i}] tokens={ntok:>3}  {ms:>7.1} ms");
            writeln!(csv, "{mode},{mode},{i},ar+sovits,{ms:.3},\"tokens={ntok}\"").unwrap();
            total_tokens += ntok;
            all_audio.extend_from_slice(&audio);
        }
        let wall = t0.elapsed().as_secs_f64() * 1000.0;
        println!("  合计 tokens={total_tokens} 分块合成墙钟={wall:.1} ms");

        let maxx = all_audio.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
        if maxx > 1.0 {
            for v in all_audio.iter_mut() { *v /= maxx; }
        }
        let pcm: Vec<i16> = all_audio.iter().map(|&v| (v * 32768.0) as i16).collect();
        let dur = pcm.len() as f64 / 32000.0 * 1000.0;
        println!("  成品音频时长 = {dur:.1} ms（采样 {}）", pcm.len());
        let path = dir.join(out_name);
        std::fs::write(&path, pack_wav(&pcm, 32000)).unwrap();
        println!("  已保存: {}", path.display());
        writeln!(csv, "{mode},{mode},total,wall,{wall:.1},\"tokens={total_tokens} dur={dur:.1}ms\"").unwrap();
    }

    println!("\n== CSV: {} ==", csv_path.display());
    println!("== DONE ==");
}
