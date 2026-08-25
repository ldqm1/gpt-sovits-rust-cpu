//! 音频处理（M4 参考特征音频链路 + 复用）
//! 1) wav 解码（symphonia）
//! 2) 重采样（与 torchaudio.transforms.Resample 对拍：sinc 低通 + 线性插值）
//! 3) STFT（与 torch.stft 对拍，供 refer_spec）
//! 模块级测试: tests/ref_feature_parity.rs（vs REF_side.npz）

use anyhow::Result;
use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock};

// ---------- 内核级缓存（参数固定时只算一次；数值与逐次计算完全一致） ----------
static SINC_KERNELS: OnceLock<Mutex<HashMap<(u32, u32), Arc<Vec<f64>>>>> = OnceLock::new();
static HANN_WINDOWS: OnceLock<Mutex<HashMap<usize, Arc<Vec<f32>>>>> = OnceLock::new();
static FBANK_TABLES: OnceLock<Mutex<HashMap<(u32, usize), Arc<FbankTables>>>> = OnceLock::new();

/// 复刻 torchaudio Resample 的 sinc 低通重采样核（按 gcd 约化后的 (orig,newf) 缓存）
fn sinc_kernel(orig: u32, newf: u32) -> Arc<Vec<f64>> {
    let cache = SINC_KERNELS.get_or_init(|| Mutex::new(HashMap::new()));
    if let Some(k) = cache.lock().unwrap().get(&(orig, newf)) {
        return k.clone();
    }
    let lowpass_width = 6.0f64;
    let rolloff = 0.99f64;
    let base_freq = (orig as f64).min(newf as f64) * rolloff;
    let width = (lowpass_width * orig as f64 / base_freq).ceil() as i64;
    let klen = (width * 2 + orig as i64) as usize;
    let nrows = newf as usize;
    let mut kernels = vec![0.0f64; nrows * klen];
    for j in 0..nrows {
        let tj = -(j as f64) / newf as f64;
        for k in 0..klen {
            let idx_v = (-(width) + (k as i64)) as f64 / orig as f64;
            let t = ((tj + idx_v) * base_freq).clamp(-lowpass_width, lowpass_width);
            let window = (t * std::f64::consts::PI / lowpass_width / 2.0).cos().powi(2);
            let tp = t * std::f64::consts::PI;
            let sinc = if tp == 0.0 { 1.0 } else { tp.sin() / tp };
            let scale = base_freq / orig as f64;
            kernels[j * klen + k] = sinc * window * scale;
        }
    }
    let arc = Arc::new(kernels);
    cache.lock().unwrap().insert((orig, newf), arc.clone());
    arc
}

/// hann 窗（与 torch.hann_window 一致，periodic len=win；按 win 缓存）
fn hann_window(win: usize) -> Arc<Vec<f32>> {
    let cache = HANN_WINDOWS.get_or_init(|| Mutex::new(HashMap::new()));
    if let Some(w) = cache.lock().unwrap().get(&win) {
        return w.clone();
    }
    let v: Vec<f32> = (0..win)
        .map(|n| 0.5 - 0.5 * (2.0 * std::f64::consts::PI * n as f64 / win as f64).cos() as f32)
        .collect();
    let arc = Arc::new(v);
    cache.lock().unwrap().insert(win, arc.clone());
    arc
}

/// Kaldi fbank 的 povey 窗 + mel 三角滤波器组（按 (sample_freq, num_mel_bins) 缓存）
struct FbankTables {
    winv: Arc<Vec<f32>>,
    mel_bins: Arc<Vec<f32>>,
}

fn fbank_tables(sample_freq: f32, num_mel_bins: usize, window_size: usize, padded_window_size: usize) -> Arc<FbankTables> {
    let key = (sample_freq as u32, num_mel_bins);
    let cache = FBANK_TABLES.get_or_init(|| Mutex::new(HashMap::new()));
    if let Some(t) = cache.lock().unwrap().get(&key) {
        return t.clone();
    }
    let low_freq = 20.0f32;
    let high_freq = 0.0f32; // 0 => nyquist
    let nyquist = 0.5 * sample_freq;
    let hf = if high_freq <= 0.0 { high_freq + nyquist } else { high_freq };
    // povey window = hann(periodic=False)^0.85
    let winv: Vec<f32> = (0..window_size)
        .map(|nn| {
            let h = 0.5 - 0.5 * (2.0 * std::f64::consts::PI * nn as f64 / (window_size as f64 - 1.0)).cos();
            (h.powf(0.85)) as f32
        })
        .collect();
    let num_fft_bins = padded_window_size / 2;
    let fft_bin_width = sample_freq / padded_window_size as f32;
    let mel_low = mel_scale(low_freq);
    let mel_high = mel_scale(hf);
    let mel_delta = (mel_high - mel_low) / (num_mel_bins as f32 + 1.0);
    let mut mel_bins = vec![0.0f32; num_mel_bins * num_fft_bins];
    for bi in 0..num_mel_bins {
        let left_mel = mel_low + bi as f32 * mel_delta;
        let center_mel = mel_low + (bi as f32 + 1.0) * mel_delta;
        let right_mel = mel_low + (bi as f32 + 2.0) * mel_delta;
        for fi in 0..num_fft_bins {
            let mel = mel_scale(fft_bin_width * fi as f32);
            let up = (mel - left_mel) / (center_mel - left_mel);
            let down = (right_mel - mel) / (right_mel - center_mel);
            let v = up.min(down).max(0.0);
            mel_bins[bi * num_fft_bins + fi] = v;
        }
    }
    let arc = Arc::new(FbankTables {
        winv: Arc::new(winv),
        mel_bins: Arc::new(mel_bins),
    });
    cache.lock().unwrap().insert(key, arc.clone());
    arc
}

/// 用 symphonia 解码 wav/其他格式为 f32 单声道（任意采样率）
/// 解析 16-bit PCM WAV（参考音频标准格式；48k stereo/mono 均可）
pub fn decode_wav16(path: &str) -> Result<(Vec<f32>, u32)> {
    let data = std::fs::read(path)?;
    anyhow::ensure!(data.len() > 44, "wav too short");
    anyhow::ensure!(&data[0..4] == b"RIFF" && &data[8..12] == b"WAVE", "not RIFF/WAVE");
    // 解析 fmt + data chunk
    let mut pos = 12usize;
    let mut sample_rate = 0u32;
    let mut channels = 0u16;
    let mut bits = 0u16;
    let mut pcm: &[u8] = &[];
    while pos + 8 <= data.len() {
        let id = &data[pos..pos + 4];
        let sz = u32::from_le_bytes([data[pos + 4], data[pos + 5], data[pos + 6], data[pos + 7]]) as usize;
        if id == b"fmt " {
            channels = u16::from_le_bytes([data[pos + 10], data[pos + 11]]);
            sample_rate = u32::from_le_bytes([data[pos + 12], data[pos + 13], data[pos + 14], data[pos + 15]]);
            bits = u16::from_le_bytes([data[pos + 22], data[pos + 23]]);
        } else if id == b"data" {
            pcm = &data[pos + 8..pos + 8 + sz];
            break;
        }
        pos += 8 + sz + (sz & 1);
    }
    anyhow::ensure!(channels > 0 && sample_rate > 0, "bad wav fmt");
    let mut out = Vec::with_capacity(pcm.len() / 2);
    match bits {
        16 => {
            for i in 0..pcm.len() / 2 {
                let s = i16::from_le_bytes([pcm[i * 2], pcm[i * 2 + 1]]);
                out.push(s as f32 / 32768.0);
            }
        }
        32 => {
            for i in 0..pcm.len() / 4 {
                let s = i32::from_le_bytes([pcm[i * 4], pcm[i * 4 + 1], pcm[i * 4 + 2], pcm[i * 4 + 3]]);
                out.push(s as f32 / 2147483648.0);
            }
        }
        _ => return Err(anyhow::anyhow!("unsupported bits {bits}")),
    }
    // 单声道化：多声道取均值（对齐上游 api.py audio.mean(0)；曾取第 0 通道 → 立体声素材音色偏离）
    if channels > 1 {
        let mut mono = Vec::with_capacity(out.len() / channels as usize);
        for i in (0..out.len()).step_by(channels as usize) {
            let mut sum = 0.0f32;
            for c in 0..channels as usize {
                sum += out[i + c];
            }
            mono.push(sum / channels as f32);
        }
        Ok((mono, sample_rate))
    } else {
        Ok((out, sample_rate))
    }
}

/// 解码任意格式（.wav 用内置，其他走 symphonia 尽力支持）
pub fn decode_audio(path: &str) -> Result<(Vec<f32>, u32)> {
    if path.to_lowercase().ends_with(".wav") {
        return decode_wav16(path);
    }
    Err(anyhow::anyhow!("non-wav not supported yet: {path}"))
}
pub fn resample_simple(input: &[f32], orig_freq: u32, new_freq: u32) -> Vec<f32> {
    if orig_freq == new_freq { return input.to_vec(); }
    let mut a = orig_freq; let mut b = new_freq;
    while b != 0 { let t = b; b = a % b; a = t; }
    let gcdv = a;
    let orig = orig_freq / gcdv;
    let newf = new_freq / gcdv;
    // sinc 核按约化 (orig,newf) 缓存，避免每次重建
    let kernels = sinc_kernel(orig, newf);
    let nrows = newf as usize;
    let klen = kernels.len() / nrows;
    let width = (klen - orig as usize) / 2;
    let mut padded = vec![0.0f64; width + input.len() + width + orig as usize];
    for (i, &v) in input.iter().enumerate() { padded[width + i] = v as f64; }
    let target = ((new_freq as f64 / orig_freq as f64) * input.len() as f64).ceil() as usize;
    let mut out = Vec::with_capacity(target);
    let mut o = 0usize;
    loop {
        let row = o % nrows;
        let start = (o / nrows) * (orig as usize);
        if start + klen > padded.len() { break; }
        let mut acc = 0.0f64;
        let kr = &kernels[row * klen..(row + 1) * klen];
        for k in 0..klen { acc += padded[start + k] * kr[k]; }
        out.push(acc as f32);
        if out.len() >= target { break; }
        o += 1;
    }
    out
}

/// STFT（复刻 torch.stft）：center=true 时 reflect pad，center=false 不 pad
/// 返回 [frames, n_fft/2+1] 复数（实部、虚部分别输出）
/// 注意：对齐 torch 帧数公式（Python get_spepc center=False, hop=640 → 317 帧）；
/// 无条件 pad 会多 (n_fft-hop) 帧 → 与 Python/REF_side.npz 黄金 319/317 不符。
pub fn stft_frames(
    input: &[f32],
    n_fft: usize,
    hop: usize,
    win: usize,
    center: bool,
) -> Vec<(f32, f32)> {
    use rustfft::{FftPlanner, num_complex::Complex};
    // 1) hann window（与 torch.hann_window 一致，periodic len=win；缓存复用）
    let win_v = hann_window(win);
    // 2) center=true: reflect pad；center=false: 不 pad（torch 语义）
    let mut y: Vec<f32> = Vec::with_capacity(input.len() + if center { 2 * ((n_fft - hop) / 2) } else { 0 });
    if center {
        let pad = (n_fft - hop) / 2;
        for i in (1..=pad).rev() { y.push(input[i.min(input.len().saturating_sub(1))]); }
        y.extend_from_slice(input);
        if input.len() >= 2 {
            for i in (0..pad).rev() {
                let idx = input.len() - 2 - i.min(input.len() - 2);
                y.push(input[idx]);
            }
        } else {
            for _ in 0..pad { y.push(input[0]); }
        }
    } else {
        y.extend_from_slice(input);
    }
    // 3) 逐帧 FFT
    let mut planner = FftPlanner::<f32>::new();
    let fft = planner.plan_fft_forward(n_fft);
    let frames = if y.len() >= n_fft { (y.len() - n_fft) / hop + 1 } else { 0 };
    let bins = n_fft / 2 + 1;
    let mut out = Vec::with_capacity(frames * bins);
    let mut buf: Vec<Complex<f32>> = Vec::with_capacity(n_fft);
    for f in 0..frames {
        let start = f * hop;
        buf.clear();
        for i in 0..n_fft {
            buf.push(Complex::new(y[start + i] * win_v[i], 0.0));
        }
        fft.process(&mut buf);
        for b in 0..bins {
            out.push((buf[b].re, buf[b].im));
        }
    }
    out
}

/// 幅度谱（spectrogram_torch 的最终输出）：frames x bins -> [bins, frames]（转置）
pub fn magnitude_spectrogram(input: &[f32], n_fft: usize, hop: usize, win: usize, center: bool) -> Vec<f32> {
    let st = stft_frames(input, n_fft, hop, win, center);
    let frames = if st.is_empty() { 0 } else { st.len() / (n_fft / 2 + 1) };
    let bins = n_fft / 2 + 1;
    let mut mag = vec![0.0f32; bins * frames];
    for f in 0..frames {
        for b in 0..bins {
            let (re, im) = st[f * bins + b];
            mag[b * frames + f] = (re * re + im * im).sqrt();
        }
    }
    mag
}


/// Kaldi fbank 复刻（对应 eres2net/kaldi.py: fbank with num_mel_bins=80, sample_frequency=16000, dither=0）
/// 输出 [frames, 80]，每帧 log 能量
pub fn kaldi_fbank(waveform: &[f32], num_mel_bins: usize, sample_freq: f32) -> Vec<f32> {
    let frame_length_ms = 25.0f32;
    let frame_shift_ms = 10.0f32;
    let window_size = (sample_freq * frame_length_ms / 1000.0) as usize; // 400
    let window_shift = (sample_freq * frame_shift_ms / 1000.0) as usize; // 160
    let padded_window_size = next_pow2(window_size); // 512

    // --- _get_strided (snip_edges=True) ---
    let n = waveform.len();
    if n < window_size { return Vec::new(); }
    let m = 1 + (n - window_size) / window_shift;
    let mut strided = vec![0.0f32; m * window_size];
    for i in 0..m {
        for j in 0..window_size {
            strided[i * window_size + j] = waveform[i * window_shift + j];
        }
    }

    // --- _get_window: remove_dc_offset=True, preemphasis=0.97, povey 窗 ---
    // remove dc offset
    for i in 0..m {
        let row = &strided[i * window_size..(i + 1) * window_size];
        let mean = row.iter().sum::<f32>() / window_size as f32;
        for j in 0..window_size { strided[i * window_size + j] -= mean; }
    }
    // preemphasis
    for i in 0..m {
        for j in (1..window_size).rev() {
            strided[i * window_size + j] -= 0.97 * strided[i * window_size + j - 1];
        }
    }
    // povey window（缓存复用）——fbank 表含 povey 窗 + mel 三角滤波器组
    let tables = fbank_tables(sample_freq, num_mel_bins, window_size, padded_window_size);
    for i in 0..m {
        for j in 0..window_size { strided[i * window_size + j] *= tables.winv[j]; }
    }
    // pad to padded_window_size
    let mut padded = vec![0.0f32; m * padded_window_size];
    for i in 0..m {
        for j in 0..window_size { padded[i * padded_window_size + j] = strided[i * window_size + j]; }
    }

    // --- rfft + power ---
    use rustfft::{FftPlanner, num_complex::Complex};
    let mut planner = FftPlanner::<f32>::new();
    let fft = planner.plan_fft_forward(padded_window_size);
    let num_fft_bins = padded_window_size / 2;
    let mut spectrum = vec![0.0f32; m * (num_fft_bins + 1)];
    let mut buf: Vec<Complex<f32>> = Vec::with_capacity(padded_window_size);
    for i in 0..m {
        buf.clear();
        for j in 0..padded_window_size {
            buf.push(Complex::new(padded[i * padded_window_size + j], 0.0));
        }
        fft.process(&mut buf);
        for b in 0..num_fft_bins + 1 {
            spectrum[i * (num_fft_bins + 1) + b] = buf[b].re * buf[b].re + buf[b].im * buf[b].im;
        }
    }

    // --- mel banks（缓存）---
    let mel_bins = &tables.mel_bins;
    // num_fft_bins 已在上方 rfft 段声明（= padded/2，与表一致）

    // --- mel energies: spectrum[m][nb+1] x bins.T  -> [m][num_mel_bins] ---
    let mut feature = vec![0.0f32; m * num_mel_bins];
    for i in 0..m {
        for bi in 0..num_mel_bins {
            let mut acc = 0.0f32;
            for fi in 0..num_fft_bins {
                acc += spectrum[i * (num_fft_bins + 1) + fi] * mel_bins[bi * num_fft_bins + fi];
            }
            feature[i * num_mel_bins + bi] = acc;
        }
    }
    // log（use_log_fbank=True: mel_energies.max(eps).log()，无 energy_floor 截断）
    const EPS: f32 = 1.1920928955078125e-07; // torch.finfo(f32).eps
    for v in feature.iter_mut() { *v = v.max(EPS).ln(); }
    feature
}

fn next_pow2(x: usize) -> usize {
    if x <= 1 { return 1; }
    let mut p = 1usize;
    while p < x { p <<= 1; }
    p
}

fn mel_scale(f: f32) -> f32 {
    // Kaldi mel_scale_scalar: htk mel
    1127.0 * (1.0 + f / 700.0).ln()
}
