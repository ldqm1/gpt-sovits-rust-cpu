//! M3 对拍：AR 生成循环 vs C2_semantic.npz 快照（token 逐位 + logits 逐位）
use gpt_sovits_rs::ar::ArModel;
use gpt_sovits_rs::npz::load_npz;

fn rel_bad(a: &[f32], b: &[f32], tol: f32) -> (f32, usize) {
    let mut max_abs = 0.0f32;
    let mut bad = 0usize;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let d = (x - y).abs();
        let scale = x.abs().max(y.abs()).max(1.0);
        max_abs = max_abs.max(d);
        if d / scale > tol {
            bad += 1;
        }
    }
    (max_abs, bad)
}

#[test]
fn ar_generate_parity() {
    let dir = std::env::var("SNAPSHOT_DIR")
        .unwrap_or_else(|_| "testcases/zh_case1/snapshots".to_string());
    let c1 = load_npz(&format!("{dir}/C1_phones.npz")).unwrap();
    let c2 = load_npz(&format!("{dir}/C2_semantic.npz")).unwrap();
    let ref_ = load_npz(&format!("{dir}/REF_side.npz")).unwrap();

    let phones: Vec<i64> = c1["prompt_phones_id"].as_i64().iter().chain(c1["text_phones_id"].as_i64().iter()).copied().collect();
    let bert_p: Vec<f32> = c1["prompt_bert"].as_f32();
    let bert_t: Vec<f32> = c1["text_bert"].as_f32();
    // [1,1024,N]：prompt 列 + text 列拼接（按行拼接 = 先 prompt 后 text 按通道维）
    let n = c1["prompt_phones_id"].as_i64().len();
    let m = c1["text_phones_id"].as_i64().len();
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
    let mask = ArModel::build_mask(n + m, p, 16); // n+m = 全部音素（prompt+text）

    let step_file = if std::env::var("AR_MODEL_NKV").map(|v| v == "1").unwrap_or(false) {
        "models/onnx/ar_step_nkv.onnx"
    } else if std::env::var("AR_MODEL_P3").map(|v| v == "1").unwrap_or(false) {
        "models/onnx/ar_step_p3.onnx"
    } else {
        "models/onnx/ar_step.onnx"
    };
    let mut ar = ArModel::new(
        "models/onnx/ar_prompt.onnx",
        step_file,
        512, 16, 1024,
    ).unwrap();
    let out = ar.generate(&phones, &bert, &prompts, &mask, Some(1), 1.0, 1.0, 1.35, 50 * 54, &mut rand::thread_rng()).unwrap();

    // 期望
    let exp_tokens: Vec<i64> = c2["tokens"].as_i64();
    let exp_logits = &c2["logits"]; // (steps,1,1025)
    let exp_shape = exp_logits.shape.clone();
    let steps = exp_shape[0];
    let exp_logits_flat: Vec<f32> = exp_logits.as_f32();

    println!("gen_len: got={} expected={}", out.gen_len, c2["gen_len"].as_i64()[0]);
    let exp_len = c2["gen_len"].as_i64()[0] as usize;
    // 前 12 个 token 对比
    for i in 0..out.tokens.len().min(12) {
        let e = if i < exp_tokens.len() { exp_tokens[i] } else { -1 };
        println!("  tok[{i}]: got={} expected={}", out.tokens[i], e);
    }
    // 找首个分歧
    for i in 0..out.tokens.len().min(exp_tokens.len()) {
        if out.tokens[i] != exp_tokens[i] {
            println!("  >>> 首个分歧在 step {i}: got={} expected={}", out.tokens[i], exp_tokens[i]);
            // 打印该步两边 logits 前 8 个
            let lg = &out.logits[i];
            let e = &exp_logits_flat[i * 1025..(i + 1) * 1025];
            println!("  got logits[:8]: {:?}", &lg[..8.min(lg.len())]);
            println!("  exp logits[:8]: {:?}", &e[..8.min(e.len())]);
            break;
        }
    }
    assert_eq!(out.tokens.len() as i64, steps as i64, "步数不一致");
    assert_eq!(out.gen_len as i64, c2["gen_len"].as_i64()[0], "gen_len 不一致");

    // tokens 逐位
    let mut bad_tok = 0;
    for (i, (&g, &e)) in out.tokens.iter().zip(exp_tokens.iter()).enumerate() {
        if g != e {
            bad_tok += 1;
            if bad_tok <= 5 {
                println!("  token[{i}]: got={g} expected={e}");
            }
        }
    }
    println!("tokens 逐位: bad={bad_tok}/{}", exp_tokens.len());
    assert!(bad_tok == 0, "token 不一致");

    // logits 逐位（每步 1025）
    let mut max_abs = 0.0f32;
    let mut bad = 0usize;
    for (i, lg) in out.logits.iter().enumerate() {
        let e = &exp_logits_flat[i * 1025..(i + 1) * 1025];
        let (ma, b) = rel_bad(lg, e, 1e-4);
        max_abs = max_abs.max(ma);
        bad += b;
    }
    let total = steps * 1025;
    println!("logits 逐位: max_abs={max_abs:.3e} bad={bad}/{total}");
    assert!(bad == 0, "logits 对拍失败");
    println!("AR PARITY: ALL PASSED");
}
