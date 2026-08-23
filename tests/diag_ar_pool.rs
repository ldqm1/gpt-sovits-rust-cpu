//! 复现 HTTP 服务 AR 失败：池内 2 个 P3 ArModel 实例 warmup + generate
//! 运行：set AR_MODEL_P3=1&& set ORT_DYLIB_PATH=...&& cargo test --release --test diag_ar_pool -- --nocapture
use gpt_sovits_rs::ar::ArModel;
use gpt_sovits_rs::npz::load_npz;
use rand::SeedableRng;

#[test]
fn diag_ar_pool() {
    let c1 = load_npz("testcases/zh_case1/snapshots/C1_phones.npz").unwrap();
    let ref_ = load_npz("testcases/zh_case1/snapshots/REF_side.npz").unwrap();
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
    let mask = ArModel::build_mask(phones.len(), p, 16);

    let step = if std::env::var("AR_MODEL_P3").map(|v| v == "1").unwrap_or(false) {
        "models/onnx/ar_step_p3.onnx"
    } else { "models/onnx/ar_step.onnx" };
    println!("step={step}");

    // 模拟 HTTP 加载顺序：AR pool -> warmup -> ref/text 模型（观察是否破坏 AR session）
    let mut models = Vec::new();
    for i in 0..2 {
        match ArModel::new("models/onnx/ar_prompt.onnx", step, 512, 16, 1024) {
            Ok(m) => { println!("实例{i} new OK"); models.push(m); }
            Err(e) => { println!("实例{i} new FAIL: {e}"); return; }
        }
    }
    for (i, m) in models.iter_mut().enumerate() {
        match m.warmup() {
            Ok(()) => println!("实例{i} warmup OK (加载 ref/text 前)"),
            Err(e) => { println!("实例{i} warmup FAIL: {e}"); return; }
        }
    }
    println!("加载 ref_model...");
    match gpt_sovits_rs::ref_feat::RefFeatureModel::new("models/onnx") {
        Ok(_) => println!("ref_model OK"),
        Err(e) => { println!("ref_model FAIL: {e}"); return; }
    }
    println!("加载 text_model...");
    match gpt_sovits_rs::text_model::TextModel::load(
        "models/g2pw", "models/jieba_export", "models/tokenizer/tokenizer.json", "models/onnx/bert_zh.onnx",
    ) {
        Ok(_) => println!("text_model OK"),
        Err(e) => { println!("text_model FAIL: {e}"); return; }
    }
    // 加载 ref/text 后再 warmup + generate
    for (i, m) in models.iter_mut().enumerate() {
        match m.warmup() {
            Ok(()) => println!("实例{i} warmup OK (加载 ref/text 后)"),
            Err(e) => { println!("实例{i} warmup FAIL (加载后): {e}"); return; }
        }
    }
    for (i, m) in models.iter_mut().enumerate() {
        let mut rng = rand::rngs::StdRng::seed_from_u64(12345);
        std::env::set_var("AR_MIN_LEN", "0");
        match m.generate(&phones, &bert, &prompts, &mask, Some(5), 1.0, 1.0, 1.35, 50 * 54, &mut rng) {
            Ok(o) => println!("实例{i} generate OK tokens={}", o.pred_semantic.len()),
            Err(e) => println!("实例{i} generate FAIL: {e}"),
        }
    }
    println!("DIAG DONE");
}
