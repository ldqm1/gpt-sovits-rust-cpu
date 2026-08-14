//! M5 集成链对拍：Rust AR -> Rust SoVITS 端到端，最终音频 vs C3 快照
use gpt_sovits_rs::ar::ArModel;
use gpt_sovits_rs::npz::load_npz;
use gpt_sovits_rs::sovits::SoVitsDecoder;

#[test]
fn e2e_ar_sovits_chain() {
    let dir = std::env::var("SNAPSHOT_DIR")
        .unwrap_or_else(|_| "../REFACTOR_ASSETS/testcases/zh_case1/snapshots".to_string());
    let c1 = load_npz(&format!("{dir}/C1_phones.npz")).unwrap();
    let ref_ = load_npz(&format!("{dir}/REF_side.npz")).unwrap();
    let sov = load_npz(&format!("{dir}/SOVITS.npz")).unwrap();

    // 文本/参考侧输入（来自快照）
    let phones: Vec<i64> = c1["prompt_phones_id"].as_i64().iter().chain(c1["text_phones_id"].as_i64().iter()).copied().collect();
    let n = c1["prompt_phones_id"].as_i64().len();
    let m = c1["text_phones_id"].as_i64().len();
    let bert_p: Vec<f32> = c1["prompt_bert"].as_f32();
    let bert_t: Vec<f32> = c1["text_bert"].as_f32();
    let mut bert = vec![0.0f32; 1024 * (n + m)];
    for c in 0..n {
        for r in 0..1024 {
            bert[r * (n + m) + c] = bert_p[r * n + c];
        }
    }
    for c in 0..m {
        for r in 0..1024 {
            bert[r * (n + m) + n + c] = bert_t[r * m + c];
        }
    }
    let prompts: Vec<i64> = ref_["prompt_semantic"].as_i64();
    let p = prompts.len();
    let mask = ArModel::build_mask(n + m, p, 16);

    // 1) AR（Rust）
    let mut ar = ArModel::new(
        "../REFACTOR_ASSETS/onnx/ar_prompt.onnx",
        "../REFACTOR_ASSETS/onnx/ar_step.onnx",
        512, 16, 1024,
    ).unwrap();
    let out = ar.generate(&phones, &bert, &prompts, &mask, Some(1), 1.0, 1.0, 1.35, 50 * 54, &mut rand::thread_rng()).unwrap();
    println!("AR tokens: {} (gen_len {})", out.tokens.len(), out.gen_len);

    // 2) SoVITS（Rust），noise 用快照参考
    let text: Vec<i64> = c1["text_phones_id"].as_i64();
    let refer: Vec<f32> = ref_["refer_spec"].as_f32();
    let sv_emb: Vec<f32> = ref_["sv_emb"].as_f32();
    let m_p: Vec<f32> = sov["m_p"].as_f32();
    let logs_p: Vec<f32> = sov["logs_p"].as_f32();
    let z_p: Vec<f32> = sov["z_p"].as_f32();
    let noise: Vec<f32> = z_p.iter().zip(m_p.iter()).zip(logs_p.iter())
        .map(|((z, mm), l)| (z - mm) / (l.exp() * 0.5)).collect();
    let mut dec = SoVitsDecoder::new("../REFACTOR_ASSETS/onnx/sovits_decode.onnx").unwrap();
    let audio = dec.decode(&out.pred_semantic, &text, &refer, &sv_emb, &noise).unwrap();
    println!("audio len: {}", audio.len());

    // 3) 与 C3 对比
    let c3 = load_npz(&format!("{dir}/C3_audio.npz")).unwrap();
    let expected_i16: Vec<i16> = c3["audio_int16"].as_i16();
    assert_eq!(audio.len(), expected_i16.len(), "音频长度不一致");
    let maxx = audio.iter().fold(0.0f32, |mm, &x| mm.max(x.abs()));
    let norm: Vec<f32> = if maxx > 1.0 { audio.iter().map(|&x| x / maxx).collect() } else { audio.clone() };
    let got_i16: Vec<i16> = norm.iter().map(|&x| (x * 32768.0) as i16).collect();
    let mut bad = 0usize;
    for (&a, &b) in got_i16.iter().zip(expected_i16.iter()) {
        if (a as i32 - b as i32).abs() > 1 {
            bad += 1;
        }
    }
    println!("E2E audio->int16 vs C3: bad(>1LSB)={bad}/{}", expected_i16.len());
    assert!(bad == 0, "E2E C3 对拍失败: {bad} 点超差");
    println!("E2E CHAIN PARITY: ALL PASSED");
}
