//! multi-ref 对拍：ge1 x2 -> mean -> enc1 -> part2 == Python 原模型 decode(refer=[s1,s2])
//! golden: SOVITS_multiref.npz {audio, ge, noise, spec1, sv1, spec2, sv2, ge1, ge2}
use gpt_sovits_rs::npz::load_npz;
use gpt_sovits_rs::sovits::SoVitsDecoder;

fn rel_bad(a: &[f32], b: &[f32], tol: f32) -> (f32, usize) {
    let mut max_abs = 0.0f32;
    let mut bad = 0usize;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let d = (x - y).abs();
        let scale = (x.abs().max(y.abs())).max(1.0);
        max_abs = max_abs.max(d);
        if d / scale > tol {
            bad += 1;
        }
    }
    (max_abs, bad)
}

fn snapshot_dir() -> String {
    std::env::var("SNAPSHOT_DIR")
        .unwrap_or_else(|_| "../REFACTOR_ASSETS/testcases/zh_case1/snapshots".to_string())
}

#[test]
fn sovits_multiref_parity() {
    let dir = snapshot_dir();
    let c1 = load_npz(&format!("{dir}/C1_phones.npz")).unwrap();
    let c2 = load_npz(&format!("{dir}/C2_semantic.npz")).unwrap();
    let g = load_npz(&format!("{dir}/SOVITS_multiref.npz")).unwrap();

    let codes: Vec<i64> = c2["pred_semantic"].as_i64();
    let text: Vec<i64> = c1["text_phones_id"].as_i64();
    let golden_audio: Vec<f32> = g["audio"].as_f32();
    let ge_py: Vec<f32> = g["ge"].as_f32();
    let noise: Vec<f32> = g["noise"].as_f32();
    let ge1_py: Vec<f32> = g["ge1"].as_f32();
    let ge2_py: Vec<f32> = g["ge2"].as_f32();
    let spec1: Vec<f32> = g["spec1"].as_f32();
    let sv1: Vec<f32> = g["sv1"].as_f32();
    let spec2: Vec<f32> = g["spec2"].as_f32();
    let sv2: Vec<f32> = g["sv2"].as_f32();

    let mut dec = SoVitsDecoder::new("../REFACTOR_ASSETS/onnx/sovits_decode.onnx").unwrap();
    let audio = dec
        .decode_multiref(&codes, &text, &[(&spec1, &sv1), (&spec2, &sv2)], &noise, 1.0)
        .unwrap();
    println!("audio len: got={} golden={}", audio.len(), golden_audio.len());
    assert_eq!(audio.len(), golden_audio.len());
    let (ma, bad) = rel_bad(&audio, &golden_audio, 1e-4);
    println!("multi-ref audio vs golden: max_abs={ma:.3e} bad={bad}/{}", audio.len());
    assert!(bad == 0, "multi-ref 对拍失败 max_abs={ma:.3e} bad={bad}");

    // ge 平均验证：Rust 内部 ge 无法直接取，但 ge1/ge2 的平均应与 golden ge 一致（Python 已算）
    let ge_mean: Vec<f32> = ge1_py.iter().zip(ge2_py.iter()).map(|(a, b)| (a + b) / 2.0).collect();
    let (ma2, bad2) = rel_bad(&ge_mean, &ge_py, 1e-6);
    println!("ge mean vs python ge: max_abs={ma2:.3e} bad={bad2}");
    assert!(bad2 == 0, "ge 平均失败");
    println!("MULTIREF PARITY: ALL PASSED");
}
