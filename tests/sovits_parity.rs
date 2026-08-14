//! M2 对拍：sovits_decode.onnx vs SOVITS.npz 快照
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
fn sovits_decode_parity() {
    let dir = snapshot_dir();
    let c1 = load_npz(&format!("{dir}/C1_phones.npz")).unwrap();
    let c2 = load_npz(&format!("{dir}/C2_semantic.npz")).unwrap();
    let ref_ = load_npz(&format!("{dir}/REF_side.npz")).unwrap();
    let sov = load_npz(&format!("{dir}/SOVITS.npz")).unwrap();

    // 输入
    let codes: Vec<i64> = c2["pred_semantic"].as_i64(); // [1,185]
    let text: Vec<i64> = c1["text_phones_id"].as_i64(); // [69]
    let refer: Vec<f32> = ref_["refer_spec"].as_f32(); // [1,1025,319]
    let sv_emb: Vec<f32> = ref_["sv_emb"].as_f32(); // [1,20480]
    let m_p: Vec<f32> = sov["m_p"].as_f32();
    let logs_p: Vec<f32> = sov["logs_p"].as_f32();
    let z_p: Vec<f32> = sov["z_p"].as_f32();
    let noise: Vec<f32> = z_p
        .iter()
        .zip(m_p.iter())
        .zip(logs_p.iter())
        .map(|((z, m), l)| (z - m) / (l.exp() * 0.5))
        .collect();

    let mut dec = SoVitsDecoder::new("../REFACTOR_ASSETS/onnx/sovits_decode.onnx").unwrap();
    let audio = dec.decode(&codes, &text, &refer, &sv_emb, &noise).unwrap();

    // 期望
    let expected: Vec<f32> = sov["audio_float"].as_f32(); // 236800
    println!("audio len: got={} expected={}", audio.len(), expected.len());
    assert_eq!(audio.len(), expected.len(), "音频长度不一致");
    let (max_abs, bad) = rel_bad(&audio, &expected, 1e-4);
    println!("audio vs SOVITS: max_abs={max_abs:.3e} bad={bad}/{}", audio.len());
    assert!(bad == 0, "audio 对拍失败: max_abs={max_abs:.3e} bad={bad}");

    // C3 交叉验证：audio -> int16 == C3
    let c3 = load_npz(&format!("{dir}/C3_audio.npz")).unwrap();
    let expected_i16: Vec<i16> = c3["audio_int16"].as_i16();
    let maxx = audio.iter().fold(0.0f32, |m, &x| m.max(x.abs()));
    let norm: Vec<f32> = if maxx > 1.0 {
        audio.iter().map(|&x| x / maxx).collect()
    } else {
        audio.clone()
    };
    let got_i16: Vec<i16> = norm.iter().map(|&x| (x * 32768.0) as i16).collect();
    let mut lsd = 0usize;
    for (&a, &b) in got_i16.iter().zip(expected_i16.iter()) {
        if (a as i32 - b as i32).abs() > 1 {
            lsd += 1;
        }
    }
    println!("audio->int16 vs C3: >1LSB count={lsd}/{}", expected_i16.len());
    assert!(lsd == 0, "C3 int16 对拍失败: {lsd} 点超差");
    println!("SOVITS PARITY: ALL PASSED");
}
