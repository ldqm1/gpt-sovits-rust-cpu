//! 真流式对拍：decode_stream_prompt/step vs STREAM_golden.npz（同噪声，逐块音频逐位对比）
use gpt_sovits_rs::npz::load_npz;
use gpt_sovits_rs::sovits::SoVitsDecoder;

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
fn stream_decode_parity() {
    let dir = snapshot_dir();
    let c1 = load_npz(&format!("{dir}/C1_phones.npz")).unwrap();
    let ref_ = load_npz(&format!("{dir}/REF_side.npz")).unwrap();
    let g = load_npz(&format!("{dir}/STREAM_golden.npz")).unwrap();

    let text: Vec<i64> = c1["prompt_phones_id"].as_i64().iter().chain(c1["text_phones_id"].as_i64().iter()).copied().collect();
    let refer: Vec<f32> = ref_["refer_spec"].as_f32();
    let sv_emb: Vec<f32> = ref_["sv_emb"].as_f32();
    let tokens: Vec<i64> = g["tokens"].as_i64();
    let chunk_lens: Vec<i64> = g["chunk_lens"].as_i64();
    let chunk_tok_lens: Vec<i64> = g["chunk_tok_lens"].as_i64();
    let chunk_audio = g["chunk_audio"].as_f32();
    let chunk_offsets: Vec<i64> = g["chunk_offsets"].as_i64();
    let noise_all: Vec<f32> = g["noise"].as_f32();
    let noise_lens: Vec<i64> = g["noise_lens"].as_i64();
    let latent_all: Vec<f32> = g["latent"].as_f32();
    let latent_lens: Vec<i64> = g["latent_lens"].as_i64();
    let n_chunks = g["n_chunks"].as_i64()[0] as usize;
    println!("tokens={} chunks={}", tokens.len(), n_chunks);

    let mut dec = SoVitsDecoder::new("../REFACTOR_ASSETS/onnx/sovits_decode.onnx").unwrap();
    let mut prev: Vec<i64> = Vec::new();
    let mut gen = 0usize;
    let mut is_first = true;
    let mut noise_off = 0usize;
    let mut latent_off = 0usize;
    let mut last_latent: Option<Vec<f32>> = None;
    let mut g_latent_prev: Option<Vec<f32>> = None;
    let mut all_ok = true;
    for ci in 0..n_chunks {
        let ct: Vec<i64> = tokens[gen..gen + chunk_tok_lens[ci] as usize].to_vec();
        gen += ct.len();
        prev.extend_from_slice(&ct);
        let nlen = noise_lens[ci] as usize;
        let noise: Vec<f32> = noise_all[noise_off..noise_off + 192 * nlen].to_vec();
        noise_off += 192 * nlen;
        // golden 的该块 latent（参考）
        let g_latent: Vec<f32> = latent_all[latent_off..latent_off + 192 * latent_lens[ci] as usize].to_vec();
        latent_off += 192 * latent_lens[ci] as usize;
        // overlap_frames：用 golden 上一块 latent（排除 latent 传递误差，聚焦 step 图本身）
        // Python: latent.reshape(1,192,-1)[:,:,-4:].reshape(-1) -> 每通道最后4帧(交错)
        let of = g_latent_prev.as_ref().map(|gl| {
            let fl = gl.len() / 192; // 帧数
            let mut o = Vec::with_capacity(192 * 4);
            for c in 0..192 {
                o.extend_from_slice(&gl[c * fl + fl - 4..c * fl + fl]);
            }
            o
        });
        if ci == 1 {
            println!("DIAG chunk1: prev={:?} noise_head={:?} of_head={:?} g_of_head={:?}",
                &prev[..8], &noise[..4], &of.as_ref().unwrap()[..4], &g_latent_prev.as_ref().unwrap()[g_latent_prev.as_ref().unwrap().len()-768..][..4]);
        }
        let (audio, latent) = if is_first {
            dec.decode_stream_prompt(&prev, &text, &refer, &sv_emb, &noise).unwrap()
        } else {
            let chunk_len = chunk_tok_lens[ci] as usize;
            let rl = (chunk_len + 2) as i64 * 2;
            dec.decode_stream_step(&prev, &text, &refer, &sv_emb, &noise, rl, of.as_deref().unwrap()).unwrap()
        };
        // Rust latent vs golden latent（验证 latent 传递正确性）
        let (lma, lbad) = rel_bad(&latent, &g_latent, 1e-4);
        println!("  latent diff: max_abs={lma:.3e} bad={lbad}/{}", latent.len());
        assert!(lbad == 0, "latent 不一致 max_abs={lma:.3e} bad={lbad}");
        g_latent_prev = Some(g_latent);
        let glen = (chunk_offsets[ci + 1] - chunk_offsets[ci]) as usize;
        let expected: Vec<f32> = chunk_audio[chunk_offsets[ci] as usize..chunk_offsets[ci + 1] as usize].to_vec();
        let (ma, bad) = rel_bad(&audio, &expected, 1e-4);
        println!("chunk {ci}: gen={gen} audio={} golden={} max_abs={ma:.3e} bad={bad}", audio.len(), glen);
        assert_eq!(audio.len(), glen, "chunk {ci} 长度不一致");
        assert!(bad == 0, "chunk {ci} 音频数值不一致 max_abs={ma:.3e} bad={bad}");
        if bad > 0 { all_ok = false; }
        last_latent = Some(latent);
        is_first = false;
    }
    assert!(all_ok, "流式音频对拍失败");
    println!("STREAM DECODE PARITY: ALL PASSED ({} chunks, 同噪声逐位一致)", n_chunks);
}
