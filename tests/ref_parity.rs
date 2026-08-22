//! /ref 模块对拍：用 REF_side.npz 中间量喂 Rust ONNX，验证 hubert/latent/eres2net
//! （wav 解码/重采样/STFT 已由 dsp_parity 独立覆盖；此处验证 ONNX 推理正确）
use gpt_sovits_rs::audio;
use gpt_sovits_rs::npz::load_npz;
use ndarray::Array;
use ort::session::{Session, SessionInputValue};
use ort::value::Tensor;

fn load_session(path: &str) -> anyhow::Result<Session> {
    let b = ort::session::Session::builder()
        .map_err(|_| anyhow::anyhow!("builder"))?;
    let b = b.with_optimization_level(ort::session::builder::GraphOptimizationLevel::All)
        .map_err(|_| anyhow::anyhow!("opt"))?;
    let mut b = b.with_execution_providers([ort::ep::CPU::default().build()])
        .map_err(|_| anyhow::anyhow!("ep"))?;
    b.commit_from_file(path).map_err(|_| anyhow::anyhow!("commit"))
}

fn rel_bad(a: &[f32], b: &[f32], tol: f32) -> (f32, usize) {
    let mut max_abs = 0.0f32;
    let mut bad = 0usize;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let d = (x - y).abs();
        let scale = (x.abs().max(y.abs())).max(1.0);
        max_abs = max_abs.max(d);
        if d / scale > tol { bad += 1; }
    }
    (max_abs, bad)
}

#[test]
fn ref_onnx_parity() -> anyhow::Result<()> {
    let dir = "../REFACTOR_ASSETS/onnx";
    let g = load_npz("../REFACTOR_ASSETS/testcases/zh_case1/snapshots/REF_side.npz").unwrap();
    // 1) hubert: wav16k_in [1,111744] -> features [1,768,348]
    let wav16k = g["wav16k_in"].as_f32();
    let mut s1 = load_session(&format!("{dir}/hubert.onnx")).unwrap();
    let w_t = Tensor::from_array(Array::from_shape_vec((1usize, wav16k.len()), wav16k.clone())?).unwrap();
    let out1 = s1.run(ort::inputs!["wav16k" => w_t]).map_err(|_| anyhow::anyhow!("hubert run"))?;
    let (_a, huberts) = out1[0].try_extract_tensor::<f32>().map_err(|_| anyhow::anyhow!("extract"))?;
    let mine_h: Vec<f32> = huberts.iter().copied().collect();
    let gold_h = g["hubert_feature"].as_f32();
    // ONNX 输出 C-order [1,768,348]（channel-major）；golden fortran（channel-major per col）。转 fortran 比较
    let (_, C768, F348) = (mine_h.len() / 768, 768usize, mine_h.len() / 768);
    let mut fortran = vec![0.0f32; mine_h.len()];
    for c in 0..C768 {
        for f in 0..F348 {
            fortran[f * C768 + c] = mine_h[c * F348 + f];
        }
    }
    let (ma, bad) = rel_bad(&fortran, &gold_h, 1e-4);
    println!("hubert: len {} vs {} max_abs={ma:.3e} bad={bad}", mine_h.len(), gold_h.len());
    println!("mine_h[..4]={:?}", &mine_h[..4]);
    println!("gold_h[..4]={:?}", &gold_h[..4]);
    assert!(bad == 0, "hubert 不一致");
    // 2) extract_latent: hubert -> codes
    let mut s2 = load_session(&format!("{dir}/extract_latent.onnx")).unwrap();
    let (_, t_dim, feat_len) = (1usize, 768usize, mine_h.len() / 768);
    let h_t = Tensor::from_array(Array::from_shape_vec((1usize, t_dim, feat_len), mine_h.clone())?).unwrap();
    let out2 = s2.run(ort::inputs!["hubert" => h_t]).map_err(|_| anyhow::anyhow!("latent run"))?;
    let (_b, codes) = out2[0].try_extract_tensor::<i64>().map_err(|_| anyhow::anyhow!("extract2"))?;
    let mine_ps: Vec<i64> = codes.iter().copied().collect();
    let gold_ps = g["prompt_semantic"].as_i64();
    let diff = mine_ps.iter().zip(gold_ps.iter()).filter(|(a, b)| a != b).count();
    println!("prompt_semantic: {} vs {} mismatch {diff}", mine_ps.len(), gold_ps.len());
    assert!(diff == 0 && mine_ps.len() == gold_ps.len(), "prompt_semantic 不一致");
    // 3) eres2net: audio16k -> fbank -> sv_emb
    let audio16k = g["audio16k"].as_f32();
    let fb = audio::kaldi_fbank(&audio16k, 80, 16000.0);
    let frames = fb.len() / 80;
    let mut s3 = load_session(&format!("{dir}/eres2net.onnx")).unwrap();
    let fb_t = Tensor::from_array(Array::from_shape_vec((1usize, frames, 80), fb)?).unwrap();
    let out3 = s3.run(ort::inputs!["fbank" => fb_t]).map_err(|_| anyhow::anyhow!("eres2net run"))?;
    let (_c, emb) = out3[0].try_extract_tensor::<f32>().map_err(|_| anyhow::anyhow!("extract3"))?;
    let mine_sv: Vec<f32> = emb.iter().copied().collect();
    let gold_sv = g["sv_emb"].as_f32();
    let (ma2, bad2) = rel_bad(&mine_sv, &gold_sv, 1e-4);
    println!("sv_emb: len {} vs {} max_abs={ma2:.3e} bad={bad2}", mine_sv.len(), gold_sv.len());
    assert!(bad2 == 0, "sv_emb 不一致");
    println!("REF ONNX PARITY: PASS");
    Ok(())
}
