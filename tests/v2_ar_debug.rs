//! v2 调试：v2 图 + 快照输入 -> token 序列
use gpt_sovits_rs::ar::ArModel;
use gpt_sovits_rs::npz::load_npz;

#[test]
fn v2_ar_debug() {
    let dir = "../REFACTOR_ASSETS/testcases/zh_case1/snapshots";
    let c1 = load_npz(&format!("{dir}/C1_phones.npz")).unwrap();
    let c2 = load_npz(&format!("{dir}/C2_semantic.npz")).unwrap();
    let ref_ = load_npz(&format!("{dir}/REF_side.npz")).unwrap();
    let phones: Vec<i64> = c1["prompt_phones_id"].as_i64().iter().chain(c1["text_phones_id"].as_i64().iter()).copied().collect();
    let bert_p: Vec<f32> = c1["prompt_bert"].as_f32();
    let bert_t: Vec<f32> = c1["text_bert"].as_f32();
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
    let mask = ArModel::build_mask(n + m, p, 16);
    let mut ar = ArModel::new(
        "../REFACTOR_ASSETS/onnx_v2/ar_prompt.onnx",
        "../REFACTOR_ASSETS/onnx_v2/ar_step.onnx",
        512, 16, 1024,
    ).unwrap();
    let out = ar.generate(&phones, &bert, &prompts, &mask, Some(1), 1.0, 1.0, 1.35, 50 * 54, &mut rand::thread_rng()).unwrap();
    println!("v2 gen_len={} tokens={}", out.gen_len, out.tokens.len());
    println!("v2 first12={:?}", &out.tokens[..out.tokens.len().min(12)]);
    // 与 C2（v2P）对比前 12
    let exp: Vec<i64> = c2["tokens"].as_i64();
    println!("v2P first12={:?}", &exp[..exp.len().min(12)]);
    // 找到第一个 EOS 或分歧
    for i in 0..out.tokens.len().min(50) {
        if out.tokens[i] == 1024 {
            println!("EOS at {i}");
            break;
        }
    }
}
