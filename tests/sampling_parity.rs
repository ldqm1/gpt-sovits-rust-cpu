//! 采样对拍：Rust logits_to_probs vs Python AR/models/utils.py（逐位对比）
use gpt_sovits_rs::ar::logits_to_probs;
use gpt_sovits_rs::npz::load_npz;

#[test]
fn sampling_parity() {
    let path = std::env::var("SAMPLING_REF")
        .unwrap_or_else(|_| "../REFACTOR_ASSETS/testcases/sampling_ref.npz".to_string());
    let d = load_npz(&path).unwrap();
    let logits: Vec<f32> = d["logits"].as_f32();
    let y_hist: Vec<i64> = d["y_hist"].as_i64();

    let cases: [(&str, Option<usize>, f32, f32, f32, bool); 5] = [
        ("c1", Some(5), 1.0, 1.0, 1.35, false),
        ("c2", Some(5), 0.9, 0.8, 1.35, true),
        ("c3", Some(1), 1.0, 1.0, 1.35, true),
        ("c4", Some(10), 0.95, 1.2, 1.0, false),
        ("c5", None, 0.8, 0.7, 2.0, true),
    ];
    let mut all_ok = true;
    for (name, top_k, top_p, temp, rp, trunc) in cases {
        let probs = logits_to_probs(&logits, &y_hist, top_k, top_p, temp, rp, trunc);
        let exp: Vec<f32> = d[&format!("probs_{name}")].as_f32();
        assert_eq!(probs.len(), exp.len(), "{name} 长度不一致");
        let mut max_abs = 0.0f32;
        let mut bad = 0usize;
        for (a, b) in probs.iter().zip(exp.iter()) {
            let dd = (a - b).abs();
            max_abs = max_abs.max(dd);
            if dd > 1e-5 {
                bad += 1;
            }
        }
        println!("{name}: max_abs={max_abs:.3e} bad={bad}/{}", exp.len());
        if bad > 0 {
            all_ok = false;
        }
    }
    assert!(all_ok, "采样对拍失败");
    println!("SAMPLING PARITY: ALL PASSED");
}
