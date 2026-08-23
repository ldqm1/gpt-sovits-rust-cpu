//! 性能基准（临时，不提交到 git；用于对比"优化前(git HEAD) vs 当前优化后"）
//! 两级测量：
//!   1) 模块级：固定输入循环 N 次，输出 min/median/mean 毫秒
//!   2) 端到端阶段墙钟：参考特征 / 文本特征 / AR 生成 / SoVITS 解码 各阶段单次典型耗时
//! 运行（需先设 ORT_DYLIB_PATH）：cargo test --release --test bench -- --nocapture
use std::hint::black_box;
use std::time::Instant;

use gpt_sovits_rs::api::sola_algorithm;
use gpt_sovits_rs::ar::ArModel;
use gpt_sovits_rs::audio;
use gpt_sovits_rs::g2pw::G2PW;
use gpt_sovits_rs::jieba::Jieba;
use gpt_sovits_rs::npz::load_npz;
use gpt_sovits_rs::ref_feat::RefFeatureModel;
use gpt_sovits_rs::sovits::SoVitsDecoder;
use gpt_sovits_rs::text_model::TextModel;
use gpt_sovits_rs::text_proc::{CorrectDict, bert_feature_zh, chinese2_g2p_rust};
use gpt_sovits_rs::text_norm;
use gpt_sovits_rs::tokenizer::BertTokenizer;

fn stat(name: &str, iters: usize, mut f: impl FnMut()) {
    f(); // warmup（含首次 ONNX 图优化/懒加载）
    let mut t = Vec::with_capacity(iters);
    for _ in 0..iters {
        let t0 = Instant::now();
        f();
        t.push(t0.elapsed().as_secs_f64() * 1000.0);
    }
    t.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let min = t[0];
    let med = t[iters / 2];
    let mean = t.iter().sum::<f64>() / iters as f64;
    println!("BENCH {name:<30} n={iters:>4}  min={min:>10.3}  median={med:>10.3}  mean={mean:>10.3}  ms");
}

#[test]
fn bench_all() {
    println!("== 环境 ==");
    println!("cpus={:?}", std::thread::available_parallelism());
    println!("AR_THREADS={:?} SOVITS_THREADS={:?}", std::env::var("AR_THREADS"), std::env::var("SOVITS_THREADS"));

    let snap = "testcases/zh_case1/snapshots".to_string();
    let c1 = load_npz(&format!("{snap}/C1_phones.npz")).unwrap();
    let c2 = load_npz(&format!("{snap}/C2_semantic.npz")).unwrap();
    let ref_ = load_npz(&format!("{snap}/REF_side.npz")).unwrap();
    let sov = load_npz(&format!("{snap}/SOVITS.npz")).unwrap();
    let dg = load_npz("models/golden/dsp_golden.npz").unwrap();
    let sg = load_npz(&format!("{snap}/STREAM_golden.npz")).unwrap();

    // ---------- 输入准备（与对拍测试一致） ----------
    let phones: Vec<i64> = c1["prompt_phones_id"].as_i64().iter().chain(c1["text_phones_id"].as_i64().iter()).copied().collect();
    let bert_p = c1["prompt_bert"].as_f32();
    let bert_t = c1["text_bert"].as_f32();
    let n = c1["prompt_phones_id"].as_i64().len();
    let m = c1["text_phones_id"].as_i64().len();
    let mut bert = vec![0.0f32; 1024 * (n + m)];
    for c in 0..n { for r in 0..1024 { bert[r * (n + m) + c] = bert_p[r * n + c]; } }
    for c in 0..m { for r in 0..1024 { bert[r * (n + m) + n + c] = bert_t[r * m + c]; } }
    let prompts: Vec<i64> = ref_["prompt_semantic"].as_i64();
    let p = prompts.len();
    let mask = ArModel::build_mask(n + m, p, 16);
    let codes: Vec<i64> = c2["pred_semantic"].as_i64();
    let text: Vec<i64> = c1["text_phones_id"].as_i64();
    let refer: Vec<f32> = ref_["refer_spec"].as_f32();
    let sv_emb: Vec<f32> = ref_["sv_emb"].as_f32();
    let m_p = sov["m_p"].as_f32();
    let logs_p = sov["logs_p"].as_f32();
    let z_p = sov["z_p"].as_f32();
    let noise: Vec<f32> = z_p.iter().zip(m_p.iter()).zip(logs_p.iter()).map(|((z, m), l)| (z - m) / (l.exp() * 0.5)).collect();
    let audio_src = dg["audio_src"].as_f32();
    let audio16k = ref_["audio16k"].as_f32();
    let wav_path = "testcases/ref_audio/ref_audio_48k_mono.wav";
    let text_str = "你好，我今年25岁，住在北京。今天气温20摄氏度，我买了3个苹果花了5块钱。";
    // SOLA 输入：取前两个 chunk
    let chunk_audio = sg["chunk_audio"].as_f32();
    let chunk_offsets: Vec<i64> = sg["chunk_offsets"].as_i64();
    let chunk_lens: Vec<i64> = sg["chunk_lens"].as_i64();
    let overlap_size = sg["overlap_size"].as_i64()[0] as usize;
    let f1: Vec<f32> = chunk_audio[chunk_offsets[0] as usize..chunk_offsets[0] as usize + chunk_lens[0] as usize].to_vec();
    let f2: Vec<f32> = chunk_audio[chunk_offsets[1] as usize..chunk_offsets[1] as usize + chunk_lens[1] as usize].to_vec();

    // ---------- 模型（懒加载一次，供模块级与端到端复用） ----------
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

    println!("== 模块级中位耗时（固定输入） ==");

    stat("resample 48k->16k", 30, || {
        let r = audio::resample_simple(&audio_src, 48000, 16000);
        black_box(r.len());
    });

    let maxx = audio_src.iter().fold(0.0f32, |a, &v| a.max(v.abs()));
    let y: Vec<f32> = if maxx > 1.0 { audio_src.iter().map(|&v| v / maxx.min(2.0)).collect() } else { audio_src.to_vec() };
    stat("stft+mag (2048/320)", 15, || {
        let r = audio::magnitude_spectrogram(&y, 2048, 320, 2048, false);
        black_box(r.len());
    });

    stat("kaldi_fbank (16k)", 15, || {
        let r = audio::kaldi_fbank(&audio16k, 80, 16000.0);
        black_box(r.len());
    });

    stat("decode_wav16", 10, || {
        let r = audio::decode_wav16(wav_path).unwrap();
        black_box(r.0.len());
    });

    stat("normalize_zh+punctuation", 200, || {
        let s = text_norm::normalize_zh(text_str, &text_norm::make_t2s_from_source());
        let j = s.join("");
        let j2 = text_norm::replace_punctuation_zh(&j);
        black_box(j2.len());
    });

    stat("logits_to_probs (1步)", 2000, || {
        let p1 = gpt_sovits_rs::ar::logits_to_probs(&bert[..1025], &prompts, Some(5), 1.0, 1.0, 1.35, true);
        black_box(p1.len());
    });

    stat("gumbel_sample", 5000, || {
        let p1 = gpt_sovits_rs::ar::logits_to_probs(&bert[..1025], &prompts, Some(5), 1.0, 1.0, 1.35, true);
        let t = gpt_sovits_rs::ar::gumbel_sample(&p1, &mut rand::thread_rng());
        black_box(t);
    });

    stat("sola_algorithm", 200, || {
        let r = sola_algorithm(&f1, &f2, overlap_size);
        black_box(r.len());
    });

    {
        let mut g = tm.g2pw.lock().unwrap();
        stat("chinese2_g2p_rust", 3, || {
            let (ph, w) = chinese2_g2p_rust(text_str, &tm.jieba, &mut g, &tm.correct);
            black_box((ph.len(), w.len()));
        });
        drop(g);
    }
    {
        let norm_joined = {
            let s = text_norm::normalize_zh(text_str, &tm.t2s).join("");
            text_norm::replace_punctuation_zh(&s)
        };
        let mut g = tm.g2pw.lock().unwrap();
        let (_, w2ph) = chinese2_g2p_rust(&norm_joined, &tm.jieba, &mut g, &tm.correct);
        drop(g);
        let mut bs = tm.bert.lock().unwrap();
        let tok = BertTokenizer::from_tokenizer_json("models/tokenizer/tokenizer.json").unwrap();
        stat("bert_feature_zh", 3, || {
            let r = bert_feature_zh(&norm_joined, &w2ph, &mut bs, &tok).unwrap();
            black_box(r.len());
        });
    }

    stat("AR generate（整段）", 5, || {
        let out = ar.generate(&phones, &bert, &prompts, &mask, Some(1), 1.0, 1.0, 1.35, 50 * 54, &mut rand::thread_rng()).unwrap();
        black_box(out.tokens.len());
    });

    stat("AR generate_streaming（冒烟）", 1, || {
        let mut total = 0usize;
        let out = ar.generate_streaming(&phones, &bert, &prompts, &mask, Some(1), 1.0, 1.0, 1.35, 50 * 54, 24,
            |ct, _f| { total += ct.len(); Ok(()) }, &mut rand::thread_rng()).unwrap();
        black_box((out.tokens.len(), total));
    });

    stat("SoVITS decode（整段）", 3, || {
        let r = dec.decode(&codes, &text, &refer, &sv_emb, &noise).unwrap();
        black_box(r.len());
    });

    {
        let l = codes.len();
        let out_len = dec.speed_target_frames(l, 1.2);
        let noise2: Vec<f32> = vec![0.0; 192 * out_len];
        stat("SoVITS decode_speed(1.2)", 3, || {
            let r = dec.decode_speed(&codes, &text, &refer, &sv_emb, &noise2, 1.2).unwrap();
            black_box(r.len());
        });
    }

    println!("== 端到端阶段墙钟（单次典型值） ==");
    stat("E2E: ref 特征提取", 2, || {
        let r = refm.extract(wav_path).unwrap();
        black_box(r.sv_emb.len());
    });
    stat("E2E: text 特征提取", 3, || {
        let r = tm.extract(text_str).unwrap();
        black_box(r.2.len());
    });
    // AR / SoVITS 阶段与模块级同一函数，此处给出同一中位数引用即可（已在上面输出）
    println!("（E2E: AR / SoVITS 阶段耗时见上方 'AR generate（整段）' 与 'SoVITS decode（整段）' 的 median）");

    println!("== 并发冒烟（模型池：2 路并发 AR 租借） ==");
    {
        use std::sync::Arc;
        let mut pool_vec = Vec::with_capacity(2);
        pool_vec.push(ArModel::new("models/onnx/ar_prompt.onnx", ar_step_file, 512, 16, 1024).unwrap());
        pool_vec.push(ArModel::new("models/onnx/ar_prompt.onnx", ar_step_file, 512, 16, 1024).unwrap());
        let pool = Arc::new(gpt_sovits_rs::pool::ModelPool::new(pool_vec));
        let t0 = Instant::now();
        let h1 = std::thread::spawn({
            let pool = pool.clone();
            let (ph, be, pr, ma) = (phones.clone(), bert.clone(), prompts.clone(), mask.clone());
            move || {
                let rt = tokio::runtime::Builder::new_current_thread().enable_all().build().unwrap();
                let mut g = rt.block_on(pool.acquire());
                let out = g.get_mut().generate(&ph, &be, &pr, &ma, Some(1), 1.0, 1.0, 1.35, 50 * 54, &mut rand::thread_rng()).unwrap();
                out.tokens.len()
            }
        });
        let h2 = std::thread::spawn({
            let pool = pool.clone();
            let (ph, be, pr, ma) = (phones.clone(), bert.clone(), prompts.clone(), mask.clone());
            move || {
                let rt = tokio::runtime::Builder::new_current_thread().enable_all().build().unwrap();
                let mut g = rt.block_on(pool.acquire());
                let out = g.get_mut().generate(&ph, &be, &pr, &ma, Some(1), 1.0, 1.0, 1.35, 50 * 54, &mut rand::thread_rng()).unwrap();
                out.tokens.len()
            }
        });
        let (t1, t2) = (h1.join().unwrap(), h2.join().unwrap());
        let wall = t0.elapsed().as_secs_f64();
        println!("并发2路 AR generate: wall={wall:.1}s tokens=({t1},{t2}) （串行基准 ≈ 2×~6.9s ≈ 13.8s）");
    }
    println!("== BENCH DONE ==");
}
