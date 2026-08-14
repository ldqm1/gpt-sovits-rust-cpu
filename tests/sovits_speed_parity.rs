//! 速度对拍：part1 -> Rust 线性插值 -> part2 == Python 原模型 decode(speed=1.2)
//! golden: SOVITS_speed1.2.npz {audio, y, ge, noise, y_interp, speed, target, y_len}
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
fn sovits_speed12_parity() {
    let dir = snapshot_dir();
    let c1 = load_npz(&format!("{dir}/C1_phones.npz")).unwrap();
    let c2 = load_npz(&format!("{dir}/C2_semantic.npz")).unwrap();
    let ref_ = load_npz(&format!("{dir}/REF_side.npz")).unwrap();
    let g = load_npz(&format!("{dir}/SOVITS_speed1.2.npz")).unwrap();

    let codes: Vec<i64> = c2["pred_semantic"].as_i64();
    let text: Vec<i64> = c1["text_phones_id"].as_i64();
    let refer: Vec<f32> = ref_["refer_spec"].as_f32();
    let sv_emb: Vec<f32> = ref_["sv_emb"].as_f32();
    let golden_audio: Vec<f32> = g["audio"].as_f32();
    let y_py: Vec<f32> = g["y"].as_f32();          // part1 输出（未插值）
    let y_interp_py: Vec<f32> = g["y_interp"].as_f32(); // Python 插值结果
    let _ge_py: Vec<f32> = g["ge"].as_f32();
    let noise: Vec<f32> = g["noise"].as_f32();
    let y_len = g["y_len"].as_i64()[0] as usize;
    let target = g["target"].as_i64()[0] as usize;
    assert_eq!(y_len, 2 * codes.len());
    println!("y_len={y_len} target={target}");

    let mut dec = SoVitsDecoder::new("../REFACTOR_ASSETS/onnx/sovits_decode.onnx").unwrap();

    // 1) 全链 decode_speed
    let audio = dec.decode_speed(&codes, &text, &refer, &sv_emb, &noise, 1.2).unwrap();
    println!("decode_speed audio len: got={} golden={}", audio.len(), golden_audio.len());
    assert_eq!(audio.len(), golden_audio.len(), "变速音频长度不一致");
    let (ma, bad) = rel_bad(&audio, &golden_audio, 1e-4);
    println!("decode_speed vs golden: max_abs={ma:.3e} bad={bad}/{}", audio.len());
    assert!(bad == 0, "变速全链对拍失败 max_abs={ma:.3e} bad={bad}");

    // 2) 插值函数复刻验证（通过 part1 输出 y 对比）
    //    直接验证 upsample_linear1d：用 golden y 做插值 vs Python y_interp
    assert_eq!(y_py.len() % y_len, 0);
    let ch = y_py.len() / y_len; // 192
    let mut rust_interp = Vec::with_capacity(ch * target);
    for c in 0..ch {
        let seg = &y_py[c * y_len..(c + 1) * y_len];
        let out = gpt_sovits_rs::sovits::upsample_linear1d_pub(seg, y_len, target);
        rust_interp.extend_from_slice(&out);
    }
    let (ma2, bad2) = rel_bad(&rust_interp, &y_interp_py, 1e-5);
    println!("rust interp vs python interp: max_abs={ma2:.3e} bad={bad2}");
    assert!(bad2 == 0, "插值复刻失败 max_abs={ma2:.3e} bad={bad2}");
    println!("SPEED PARITY: ALL PASSED");
}
