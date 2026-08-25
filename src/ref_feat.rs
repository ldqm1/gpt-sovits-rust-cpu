//! 参考音频特征（独立于 Python 的 /ref 链路）
//! 输入: 参考音频 wav 路径 + 采样率
//! 输出: prompt_semantic / refer_spec / sv_emb（与 REF_side.npz 对拍）
use anyhow::Result;
use ndarray::Array;
use ort::session::{Session, SessionInputValue};
use ort::value::Tensor;

use crate::audio;

fn ort_ok<T, R>(r: std::result::Result<T, ort::Error<R>>) -> anyhow::Result<T> {
    r.map_err(|e| anyhow::anyhow!("ort error: {e:?}"))
}

fn load_session(path: &str) -> Result<Session> {
    let b = ort_ok(Session::builder())?;
    let b = ort_ok(b.with_optimization_level(ort::session::builder::GraphOptimizationLevel::All))?;
    let mut b = ort_ok(b.with_execution_providers([ort::ep::CPU::default().build()]))?;
    ort_ok(b.commit_from_file(path))
}

pub use crate::frontend::RefFeature;

pub struct RefFeatureModel {
    hubert: Session,
    latent: Session,
    eres2net: Session,
}

impl RefFeatureModel {
    pub fn new(onnx_dir: &str) -> Result<Self> {
        Ok(Self {
            hubert: load_session(&format!("{onnx_dir}/hubert.onnx"))?,
            latent: load_session(&format!("{onnx_dir}/extract_latent.onnx"))?,
            eres2net: load_session(&format!("{onnx_dir}/eres2net.onnx"))?,
        })
    }

    /// 完整参考特征提取（对齐 tools/frontend_service.py /ref）
    /// 路径解析：优先原样；若不存在则相对项目根（server cwd=gpt_sovits_rs/ 时上级）
    pub fn extract(&mut self, wav_path: &str) -> Result<RefFeature> {
        let resolved = if std::path::Path::new(wav_path).exists() {
            wav_path.to_string()
        } else {
            let up = std::path::Path::new("../").join(wav_path);
            if up.exists() { up.to_string_lossy().to_string() }
            else {
                let up2 = std::path::Path::new("../../").join(wav_path);
                if up2.exists() { up2.to_string_lossy().to_string() }
                else { return Err(anyhow::anyhow!("ref wav not found: {wav_path}")); }
            }
        };
        let (audio_raw, sr) = audio::decode_audio(&resolved)?;
        anyhow::ensure!(sr == 48000 || sr == 32000, "参考音频须 48k/32k，实际 {sr}");
        // 时长校验（对齐 Python 上游强校验：参考音频须 3~10 秒，过短/过长拒绝）
        let dur_s = audio_raw.len() as f64 / sr as f64;
        anyhow::ensure!(
            dur_s >= 3.0 && dur_s <= 10.0,
            "参考音频时长须 3~10 秒，实际 {dur_s:.2}s（{sr}Hz, {} 样本）",
            audio_raw.len()
        );
        // 1) wav16k = resample(audio, sr, 16000) + pad 9600 zeros
        let wav16k_base = audio::resample_simple(&audio_raw, sr, 16000);
        let mut wav16k = Vec::with_capacity(wav16k_base.len() + 9600);
        wav16k.extend_from_slice(&wav16k_base);
        wav16k.extend(std::iter::repeat(0.0f32).take(9600));
        // 3) 16k -> fbank（纯函数；提前计算，以便 hubert 输入张量 move wav16k）
        let fb = audio::kaldi_fbank(&wav16k, 80, 16000.0);
        // hubert -> features [1,768,T]
        let w_t = Tensor::from_array(Array::from_shape_vec((1usize, wav16k.len()), wav16k.clone())?)?;
        let out = ort_ok(self.hubert.run(ort::inputs!["wav16k" => w_t]))?;
        let (_s, hubert_feat) = out[0].try_extract_tensor::<f32>()?;
        let hf: Vec<f32> = hubert_feat.iter().copied().collect();
        let te = (hf.len() / 768) as usize;
        // extract_latent -> codes [1,1,T/2]
        let h_t = Tensor::from_array(Array::from_shape_vec((1usize, 768, te), hf)?)?;
        let out2 = ort_ok(self.latent.run(ort::inputs!["hubert" => h_t]))?;
        let (_s2, codes) = out2[0].try_extract_tensor::<i64>()?;
        let prompt_semantic: Vec<i64> = codes.iter().copied().collect();
        // 2) 32k 路径: raw32 = resample(audio, sr, 32000)；归一化 + STFT refer_spec
        // hop=640 center=false：对齐上游 get_spepc（s2.json hop_length=640），帧数 317 与 Python/黄金一致。
        // （曾用 320/无条件 pad → 帧数 638/319 ≠ Python 317 → refer_spec 数值偏移、ssl_proj 偶发崩溃）
        let raw32 = audio::resample_simple(&audio_raw, sr, 32000);
        let raw32_len = raw32.len();
        let maxx = raw32.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
        let y: Vec<f32> = if maxx > 1.0 {
            raw32.iter().map(|&v| v / maxx.min(2.0)).collect()
        } else {
            raw32
        };
        let mag = audio::magnitude_spectrogram(&y, 2048, 640, 2048, false);
        crate::logd!(2, "[REF] raw32={} maxx={} mag.len={}", raw32_len, maxx, mag.len());
        // 3) fbank 已在上方提前计算 -> eres2net -> sv_emb [20480]
        let frames = fb.len() / 80;
        let fb_t = Tensor::from_array(Array::from_shape_vec((1usize, frames, 80), fb)?)?;
        let out3 = ort_ok(self.eres2net.run(ort::inputs!["fbank" => fb_t]))?;
        let (_s3, emb) = out3[0].try_extract_tensor::<f32>()?;
        let sv_emb: Vec<f32> = emb.iter().copied().collect();
        // refer_spec 布局 [1025, T'] -> Vec<Vec<f32>>[1025][T']
        let (bins, frames) = (1025usize, mag.len() / 1025);
        let mut spec2d = vec![Vec::<f32>::with_capacity(frames); bins];
        for b in 0..bins {
            for f in 0..frames { spec2d[b].push(mag[f * bins + b]); }
        }
        Ok(RefFeature { prompt_semantic, refer_spec: spec2d, sv_emb, sr: 32000 })
    }
}
