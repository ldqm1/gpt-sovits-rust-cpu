//! SOLA 拼接对拍：Rust sola_algorithm + 流式拼接 vs STREAM_golden.npz 的 audio_float
use gpt_sovits_rs::api::sola_algorithm;
use gpt_sovits_rs::npz::load_npz;

fn snapshot_dir() -> String {
    std::env::var("SNAPSHOT_DIR")
        .unwrap_or_else(|_| "../REFACTOR_ASSETS/testcases/zh_case1/snapshots".to_string())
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
fn sola_concat_parity() {
    let dir = snapshot_dir();
    let g = load_npz(&format!("{dir}/STREAM_golden.npz")).unwrap();
    let chunk_audio = g["chunk_audio"].as_f32();
    let chunk_offsets: Vec<i64> = g["chunk_offsets"].as_i64();
    let chunk_lens: Vec<i64> = g["chunk_lens"].as_i64();
    let n_chunks = g["n_chunks"].as_i64()[0] as usize;
    let overlap_size = g["overlap_size"].as_i64()[0] as usize;
    let audio_float = g["audio_float"].as_f32();
    let mut chunks: Vec<Vec<f32>> = Vec::new();
    for i in 0..n_chunks {
        let off = chunk_offsets[i] as usize;
        chunks.push(chunk_audio[off..off + chunk_lens[i] as usize].to_vec());
    }
    // 复刻 stream_golden.py 拼接
    let mut out: Vec<Vec<f32>> = Vec::new();
    let mut last_audio: Option<Vec<f32>> = None;
    for (i, ac) in chunks.iter().enumerate() {
        let is_first = i == 0;
        let is_final = i == n_chunks - 1;
        let piece: Vec<f32> = if is_first && !is_final {
            ac[..ac.len() - overlap_size].to_vec()
        } else if !is_first && !is_final {
            let last = last_audio.as_ref().unwrap();
            let sola = sola_algorithm(last, ac, overlap_size);
            sola[last.len() - overlap_size..sola.len() - overlap_size].to_vec()
        } else if !is_first && is_final {
            let last = last_audio.as_ref().unwrap();
            let sola = sola_algorithm(last, ac, overlap_size);
            sola[last.len() - overlap_size..].to_vec()
        } else {
            ac.clone()
        };
        out.push(piece);
        last_audio = Some(ac.clone());
    }
    let full: Vec<f32> = out.concat();
    // 归一化（golden 最终处理）
    let mx = full.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
    let norm: Vec<f32> = if mx > 1.0 { full.iter().map(|&v| v / mx).collect() } else { full.clone() };
    let (ma, bad) = rel_bad(&norm, &audio_float, 1e-4);
    println!("sola concat: rust={} golden={} max_abs={ma:.3e} bad={bad}", norm.len(), audio_float.len());
    assert_eq!(norm.len(), audio_float.len(), "长度不一致");
    assert!(bad == 0, "SOLA 拼接不一致 max_abs={ma:.3e} bad={bad}");
    println!("SOLA CONCAT PARITY: ALL PASSED ({} chunks)", n_chunks);
}
