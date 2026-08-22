//! DSP 对拍：重采样 + STFT vs Python golden（torchaudio Resample / torch.stft spectrogram_torch）
use gpt_sovits_rs::audio::{resample_simple, magnitude_spectrogram};
use gpt_sovits_rs::npz::load_npz;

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
fn resample_parity() {
    let g = load_npz("../TEMP/dsp_golden.npz").unwrap();
    let src = g["audio_src"].as_f32();
    // 48k -> 32k
    let r32_mine = resample_simple(&src, 48000, 32000);
    let r32_gold = g["r32"].as_f32();
    let (ma, bad) = rel_bad(&r32_mine, &r32_gold, 1e-3);
    println!("48k->32k: len {} vs {} max_abs={ma:.3e} bad={bad}", r32_mine.len(), r32_gold.len());
    // 48k -> 16k
    let r16_mine = resample_simple(&src, 48000, 16000);
    let r16_gold = g["r16"].as_f32();
    let (ma2, bad2) = rel_bad(&r16_mine, &r16_gold, 1e-3);
    println!("48k->16k: len {} vs {} max_abs={ma2:.3e} bad={bad2}", r16_mine.len(), r16_gold.len());
}

#[test]
fn stft_parity() {
    let g = load_npz("../TEMP/dsp_golden.npz").unwrap();
    let src = g["audio_src"].as_f32();
    let gold = g["refer_spec"].as_f32();
    let (bins, frames) = (1025usize, 957usize);
    // 归一化（spectrogram_torch 前处理：max>1 除 2）
    let maxx = src.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
    let y: Vec<f32> = if maxx > 1.0 { src.iter().map(|&v| v / maxx.min(2.0)).collect() } else { src.to_vec() };
    let mag = magnitude_spectrogram(&y, 2048, 320, 2048, false);
    println!("mag len {} (expect {})", mag.len(), bins * frames);
    let (ma, bad) = rel_bad(&mag, &gold, 1e-4);
    println!("STFT refer_spec: max_abs={ma:.3e} bad={bad}/{}", mag.len().min(gold.len()));
    assert!(bad == 0, "STFT 不一致 max_abs={ma:.3e}");
}

#[test]
fn fbank_parity() {
    let g = load_npz("../REFACTOR_ASSETS/testcases/zh_case1/snapshots/REF_side.npz").unwrap();
    let w16 = g["wav16k_in"].as_f32();
    let fb_mine = gpt_sovits_rs::audio::kaldi_fbank(&w16, 80, 16000.0);
    // golden: TEMP/fbank_golden.npy
    let raw = std::fs::read("../TEMP/fbank_golden.npy").unwrap();
    // 解析 .npy（简单：跳过 header，1.7 header）
    let mut header_len: usize = 0;
    // magic + version + header len (2 bytes little endian)
    let hlen = u16::from_le_bytes([raw[8], raw[9]]) as usize;
    header_len = 10 + hlen;
    let mut gold = Vec::new();
    for i in (header_len..raw.len()).step_by(4) {
        if i + 4 <= raw.len() {
            gold.push(f32::from_le_bytes([raw[i], raw[i+1], raw[i+2], raw[i+3]]));
        }
    }
    println!("mine[..8]={:?}", &fb_mine[..8]);
    println!("gold[..8]={:?}", &gold[..8]);
    println!("mine[0,40..45]={:?}", &fb_mine[40..45]);
    println!("gold[0,40..45]={:?}", &gold[40..45]);
    let (ma, bad) = rel_bad(&fb_mine, &gold, 1e-2);
    println!("fbank: mine {} gold {} max_abs={ma:.3e} bad={bad}", fb_mine.len(), gold.len());
    assert_eq!(fb_mine.len(), gold.len(), "fbank 长度不一致");
    assert!(bad == 0, "fbank 不一致 max_abs={ma:.3e} bad={bad}");
    println!("FBANK PARITY: PASS");
}
