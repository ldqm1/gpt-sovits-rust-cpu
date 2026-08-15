//! 最小复现：chunk1 step 图输出 vs Python
use gpt_sovits_rs::npz::load_npz;
use gpt_sovits_rs::sovits::SoVitsDecoder;

#[test]
fn stream_step_minimal() {
    let dir = "../REFACTOR_ASSETS/testcases/zh_case1/snapshots";
    let c1 = load_npz(&format!("{dir}/C1_phones.npz")).unwrap();
    let ref_ = load_npz(&format!("{dir}/REF_side.npz")).unwrap();
    let g = load_npz(&format!("{dir}/STREAM_golden.npz")).unwrap();
    let text: Vec<i64> = c1["prompt_phones_id"].as_i64().iter().chain(c1["text_phones_id"].as_i64().iter()).copied().collect();
    let refer: Vec<f32> = ref_["refer_spec"].as_f32();
    let sv_emb: Vec<f32> = ref_["sv_emb"].as_f32();
    let tokens: Vec<i64> = g["tokens"].as_i64();
    let tok_lens: Vec<i64> = g["chunk_tok_lens"].as_i64();
    let noise_all: Vec<f32> = g["noise"].as_f32();
    let noise_lens: Vec<i64> = g["noise_lens"].as_i64();
    let latent_all: Vec<f32> = g["latent"].as_f32();
    let latent_lens: Vec<i64> = g["latent_lens"].as_i64();
    // chunk1 输入（与 golden 相同）
    let prev: Vec<i64> = tokens[..(tok_lens[0] + tok_lens[1]) as usize].to_vec();
    let n1 = noise_lens[1] as usize;
    let noise: Vec<f32> = noise_all[192 * noise_lens[0] as usize..192 * (noise_lens[0] as usize + n1) as usize].to_vec();
    let g_latent0: Vec<f32> = latent_all[..192 * latent_lens[0] as usize].to_vec();
    // Python: latent_all[:192*L].reshape(1,192,-1)[:,:,-4:].reshape(-1) -> 每通道最后4帧(交错)
    let f = latent_lens[0] as usize;
    let mut of: Vec<f32> = Vec::with_capacity(192 * 4);
    for c in 0..192 {
        of.extend_from_slice(&g_latent0[c * f + f - 4..c * f + f]);
    }
    let rl: i64 = (tok_lens[1] as i64 + 2) * 2; // 36
    println!("prev_len={} noise_len={} of_len={} rl={}", prev.len(), noise.len(), of.len(), rl);
    println!("text[..8]={:?}", &text[..8]);
    println!("refer[..4]={:?} sv[..4]={:?}", &refer[..4], &sv_emb[..4]);
    // 校验和
    let mut h = 0u64;
    for v in refer.iter().take(1000) { h = h.wrapping_mul(31).wrapping_add(v.to_bits() as u64); }
    println!("refer hash(first1000)={h:x}");
    let mut h2 = 0u64;
    for v in text.iter() { h2 = h2.wrapping_mul(31).wrapping_add(*v as u64); }
    println!("text hash={h2:x}");
    // 验证 of 读取正确性：of 应 == latent_all 尾部（直接对比）
    println!("of[..8]={:?}", &of[..8]);
    println!("latent_lens={:?} g_latent0.len()={}", &latent_lens[..3], g_latent0.len());
    println!("latent_all total={} chunk0 len={}", latent_all.len(), 192 * latent_lens[0] as usize);
    println!("of start idx = {}", g_latent0.len() - 768);
    println!("g_latent0[0..4]={:?}", &g_latent0[..4]);
    let mut oh = 0u64;
    for v in of.iter() { oh = oh.wrapping_mul(31).wrapping_add(v.to_bits() as u64); }
    println!("of hash={oh:x}");
    let mut lh = 0u64;
    for v in latent_all.iter().take(1000) { lh = lh.wrapping_mul(31).wrapping_add(v.to_bits() as u64); }
    println!("latent_all[..1000] hash={lh:x}");
    println!("latent_all[..4]={:?}", &latent_all[..4]);
    println!("g_latent0 tail={:?}", &g_latent0[g_latent0.len()-768..][..8]);
    println!("of vs g_latent0 tail equal: {}", of == g_latent0[g_latent0.len()-768..].to_vec());
    println!("noise[..4]={:?} prev_head={:?}", &noise[..4], &prev[..6]);
    let mut dec = SoVitsDecoder::new("../REFACTOR_ASSETS/onnx/sovits_decode.onnx").unwrap();
    let of_zero = vec![0.0f32; 768];
    let (audio_z, _lz) = dec.decode_stream_step(&prev, &text, &refer, &sv_emb, &noise, rl, &of_zero).unwrap();
    // of = ones 对比
    let of_ones = vec![1.0f32; 768];
    let (audio_o, _lo) = dec.decode_stream_step(&prev, &text, &refer, &sv_emb, &noise, rl, &of_ones).unwrap();
    println!("RUST of_ones head={:?}", &audio_o[..4]);
    // (已移除输入元数据打印)
    let (audio, latent) = dec.decode_stream_step(&prev, &text, &refer, &sv_emb, &noise, rl, &of).unwrap();
    let mut diff_z = 0.0f32;
    for (a, b) in audio.iter().zip(audio_z.iter()) { diff_z = diff_z.max((a - b).abs()); }
    println!("of_normal vs of_zero max_diff={diff_z:.3e}");
    let g_audio: Vec<f32> = {
        let ca = g["chunk_audio"].as_f32();
        let offs: Vec<i64> = g["chunk_offsets"].as_i64();
        ca[offs[1] as usize..offs[2] as usize].to_vec()
    };
    println!("audio head rust={:?}", &audio[..8]);
    println!("audio head gold={:?}", &g_audio[..8]);
    let mut sum_r = 0.0f32; let mut sum_g = 0.0f32;
    for (&a, &b) in audio.iter().zip(g_audio.iter()) { sum_r += a; sum_g += b; }
    println!("sum rust={sum_r} gold={sum_g} len {} vs {}", audio.len(), g_audio.len());
    println!("max_abs={}", audio.iter().zip(g_audio.iter()).map(|(a,b)| (a-b).abs()).fold(0.0f32, f32::max));
    // Rust of-zero vs Python of-zero（Python of_variants: of zero diff vs golden = 0.070）
    let d_z = audio_z.iter().zip(g_audio.iter()).map(|(a,b)| (a-b).abs()).fold(0.0f32, f32::max);
    println!("RUST of_zero vs golden max_abs={d_z:.3e} (Python 为 0.070)");
    // Rust of-zero 输出 head
    println!("RUST of_zero head={:?}", &audio_z[..4]);
    println!("RUST of_norm head={:?}", &audio[..4]);
    println!("GOLD  head={:?}", &g_audio[..4]);
}
