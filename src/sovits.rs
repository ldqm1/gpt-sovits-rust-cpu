//! M2: SoVITS 解码（sovits_decode.onnx / 变速拆图 sovits_part1+part2）
//! 输入: codes int64[1,1,L] / text int64[1,N] / refer f32[1,1025,T] / sv_emb f32[1,20480] / noise f32[1,192,2L]
//! 输出: audio f32[1,1,2L*640]
//! speed != 1 时走拆图路径：part1 输出 encoder2 的 y，Rust 线性插值（F.interpolate linear 复刻）
//! 到 int(2L/speed)+1，part2 完成 proj+flow+dec。
use anyhow::Result;
use ndarray::Array;
use ort::ep::CPU;
use ort::session::{Session, SessionInputValue};
use ort::value::Tensor;

/// ort 的 builder/session/run 错误类型为非 Send 的泛型 Error<R>，不能直接用 ? 转 anyhow，
/// 这里统一映射为字符串。
fn ort_ok<T, R>(r: std::result::Result<T, ort::Error<R>>) -> anyhow::Result<T> {
    r.map_err(|_| anyhow::anyhow!("ort error"))
}

pub struct SoVitsDecoder {
    session: Session,
    part1: Option<Session>,
    part2: Option<Session>,
    ge1: Option<Session>,
    enc1: Option<Session>,
}

/// 复刻 torch F.interpolate(x, size=out_len, mode='linear') (align_corners=False)
/// 输入单通道连续数据 [in_len]。
pub fn upsample_linear1d_pub(input: &[f32], in_len: usize, out_len: usize) -> Vec<f32> {
    if in_len == out_len {
        return input.to_vec();
    }
    let scale = in_len as f32 / out_len as f32;
    let mut out = vec![0.0f32; out_len];
    for j in 0..out_len {
        let mut src = scale * (j as f32 + 0.5) - 0.5;
        if src < 0.0 {
            src = 0.0;
        }
        let l = src as usize;
        let r = (l + 1).min(in_len - 1);
        let h1 = src - l as f32;
        let h0 = 1.0 - h1;
        out[j] = h0 * input[l] + h1 * input[r];
    }
    out
}

impl SoVitsDecoder {
    /// model_path 指向 sovits_decode.onnx；同目录存在 sovits_part1/part2.onnx 时一并加载（变速用）
    pub fn new(model_path: &str) -> Result<Self> {
        let builder = ort_ok(Session::builder())?;
        let mut builder = ort_ok(builder.with_execution_providers([CPU::default().build()]))?;
        let session = ort_ok(builder.commit_from_file(model_path))?;
        let dir = std::path::Path::new(model_path).parent().map(|d| d.to_path_buf());
        let is_v2 = model_path.contains("_v2");
        let (n1, n2, ng, ne) = if is_v2 {
            ("sovits_part1_v2.onnx", "sovits_part2_v2.onnx", "sovits_ge1_v2.onnx", "sovits_enc1_v2.onnx")
        } else {
            ("sovits_part1.onnx", "sovits_part2.onnx", "sovits_ge1.onnx", "sovits_enc1.onnx")
        };
        let load = |name: &str| -> Option<Session> {
            let p = dir.as_ref()?.join(name);
            if !p.exists() { return None; }
            let b = ort_ok(Session::builder()).ok()?;
            let mut b = ort_ok(b.with_execution_providers([CPU::default().build()])).ok()?;
            ort_ok(b.commit_from_file(p.to_str()?)).ok()
        };
        let part1 = load(n1);
        let part2 = load(n2);
        let ge1 = load(ng);
        let enc1 = load(ne);
        Ok(Self { session, part1, part2, ge1, enc1 })
    }

    /// 变速后 y 的目标长度 int(2L/speed)+1（与 Python int(y_len/speed)+1 一致）
    pub fn speed_target_frames(&self, l: usize, speed: f32) -> usize {
        ((2.0 * l as f64 / speed as f64).floor() as usize) + 1
    }

    /// 解码（speed==1）。codes: [L] 语义 token；text: [N] 音素 id；refer: [1025*T]；sv_emb: [20480]；noise: [192*2L]
    pub fn decode(
        &mut self,
        codes: &[i64],
        text: &[i64],
        refer: &[f32],
        sv_emb: &[f32],
        noise: &[f32],
    ) -> Result<Vec<f32>> {
        let l = codes.len();
        let n = text.len();
        let t = refer.len() / 1025;
        let frames = 2 * l;
        let codes_t = Tensor::from_array(Array::from_shape_vec((1usize, 1, l), codes.to_vec())?)?;
        let text_t = Tensor::from_array(Array::from_shape_vec((1usize, n), text.to_vec())?)?;
        let refer_t = Tensor::from_array(Array::from_shape_vec((1usize, 1025, t), refer.to_vec())?)?;
        let noise_t = Tensor::from_array(Array::from_shape_vec((1usize, 192, frames), noise.to_vec())?)?;
        let has_sv = self.session.inputs().iter().any(|i| i.name() == "sv_emb");
        let mut feed: Vec<(String, SessionInputValue)> = vec![
            ("codes".into(), codes_t.into()),
            ("text".into(), text_t.into()),
            ("refer".into(), refer_t.into()),
        ];
        if has_sv {
            let sv_t = Tensor::from_array(Array::from_shape_vec((1usize, 20480), sv_emb.to_vec())?)?;
            feed.push(("sv_emb".into(), sv_t.into()));
        }
        feed.push(("noise".into(), noise_t.into()));
        let outputs = ort_ok(self.session.run(feed))?;
        let (_shape, data) = outputs[0].try_extract_tensor::<f32>()?;
        Ok(data.to_vec())
    }

    /// 变速解码（speed != 1）：part1 -> 插值 -> part2。noise 长度必须 == speed_target_frames(l, speed)
    pub fn decode_speed(
        &mut self,
        codes: &[i64],
        text: &[i64],
        refer: &[f32],
        sv_emb: &[f32],
        noise: &[f32],
        speed: f32,
    ) -> Result<Vec<f32>> {
        let l = codes.len();
        let out_len = self.speed_target_frames(l, speed);
        let p1 = self.part1.as_mut().ok_or_else(|| anyhow::anyhow!("sovits_part1.onnx not loaded"))?;
        let p2 = self.part2.as_mut().ok_or_else(|| anyhow::anyhow!("sovits_part2.onnx not loaded"))?;
        let n = text.len();
        let t = refer.len() / 1025;
        let codes_t = Tensor::from_array(Array::from_shape_vec((1usize, 1, l), codes.to_vec())?)?;
        let text_t = Tensor::from_array(Array::from_shape_vec((1usize, n), text.to_vec())?)?;
        let refer_t = Tensor::from_array(Array::from_shape_vec((1usize, 1025, t), refer.to_vec())?)?;
        let mut feed1: Vec<(String, SessionInputValue)> = vec![
            ("codes".into(), codes_t.into()),
            ("text".into(), text_t.into()),
            ("refer".into(), refer_t.into()),
        ];
        if p1.inputs().iter().any(|i| i.name() == "sv_emb") {
            let sv_t = Tensor::from_array(Array::from_shape_vec((1usize, 20480), sv_emb.to_vec())?)?;
            feed1.push(("sv_emb".into(), sv_t.into()));
        }
        let out1 = ort_ok(p1.run(feed1))?;
        let (y_shape, y_data) = out1[0].try_extract_tensor::<f32>()?;
        let (_ge_shape, ge_data) = out1[1].try_extract_tensor::<f32>()?;
        let in_len = y_shape[y_shape.len() - 1] as usize;
        anyhow::ensure!(out_len <= in_len || speed < 1.0, "speed target out of range");
        // 逐通道线性插值 y [1,ch,in_len] -> [1,ch,out_len]（ch = encoder2 输出通道 = 192）
        let ch = y_shape[y_shape.len() - 2] as usize;
        let mut y2 = Vec::with_capacity(ch * out_len);
        for c in 0..ch {
            let seg = &y_data[c * in_len..(c + 1) * in_len];
            y2.extend_from_slice(&upsample_linear1d_pub(seg, in_len, out_len));
        }
        let y2_t = Tensor::from_array(Array::from_shape_vec((1usize, ch, out_len), y2)?)?;
        let ge_t = Tensor::from_array(Array::from_shape_vec((1usize, 1024, 1), ge_data.to_vec())?)?;
        let noise_t = Tensor::from_array(Array::from_shape_vec((1usize, 192, out_len), noise.to_vec())?)?;
        let out2 = ort_ok(p2.run(ort::inputs![
            "y" => y2_t,
            "ge" => ge_t,
            "noise" => noise_t,
        ]))?;
        let (_shape, data) = out2[0].try_extract_tensor::<f32>()?;
        Ok(data.to_vec())
    }

    /// 多参考解码：refs 为 [(refer_spec[1025*T], sv_emb[20480])] 列表，
    /// 每个参考经 sovits_ge1 得 ge_i（含各自 sv_emb/prelu），mean 后 enc1 -> 插值(可选) -> part2。
    /// noise 长度 == speed_target_frames(l, speed)。
    pub fn decode_multiref(
        &mut self,
        codes: &[i64],
        text: &[i64],
        refs: &[(&[f32], &[f32])],
        noise: &[f32],
        speed: f32,
    ) -> Result<Vec<f32>> {
        anyhow::ensure!(!refs.is_empty(), "empty refs");
        let l = codes.len();
        let target = if (speed - 1.0).abs() < 1e-6 { 0 } else { self.speed_target_frames(l, speed) };
        let g1 = self.ge1.as_mut().ok_or_else(|| anyhow::anyhow!("sovits_ge1.onnx not loaded"))?;
        let e1 = self.enc1.as_mut().ok_or_else(|| anyhow::anyhow!("sovits_enc1.onnx not loaded"))?;
        let p2 = self.part2.as_mut().ok_or_else(|| anyhow::anyhow!("sovits_part2.onnx not loaded"))?;
        // 每个参考跑 ge1（ge 维度按模型动态：v2=512 / v2P=1024）
        let mut ge_sum: Vec<f32> = Vec::new();
        let mut ge_any = false;
        for (refer, sv) in refs {
            let t = refer.len() / 1025;
            anyhow::ensure!(refer.len() == 1025 * t, "refer len not multiple of 1025");
            anyhow::ensure!(sv.len() == 20480, "sv_emb len != 20480");
            let refer_t = Tensor::from_array(Array::from_shape_vec((1usize, 1025, t), refer.to_vec())?)?;
            let mut feed_g: Vec<(String, SessionInputValue)> = vec![("refer".into(), refer_t.into())];
            if g1.inputs().iter().any(|i| i.name() == "sv_emb") {
                let sv_t = Tensor::from_array(Array::from_shape_vec((1usize, 20480), sv.to_vec())?)?;
                feed_g.push(("sv_emb".into(), sv_t.into()));
            }
            let out = ort_ok(g1.run(feed_g))?;
            let (_sh, ge_i) = out[0].try_extract_tensor::<f32>()?;
            if ge_sum.is_empty() {
                ge_sum = vec![0.0f32; ge_i.len()];
            }
            anyhow::ensure!(ge_i.len() == ge_sum.len(), "ge len mismatch");
            for (a, b) in ge_sum.iter_mut().zip(ge_i.iter()) {
                *a += b;
            }
            ge_any = true;
        }
        anyhow::ensure!(ge_any, "no ge computed");
        let ge: Vec<f32> = ge_sum.iter().map(|v| v / refs.len() as f32).collect();
        let ge_dim = ge.len();
        // enc1: codes+text+ge -> y
        let n = text.len();
        let codes_t = Tensor::from_array(Array::from_shape_vec((1usize, 1, l), codes.to_vec())?)?;
        let text_t = Tensor::from_array(Array::from_shape_vec((1usize, n), text.to_vec())?)?;
        let ge_t = Tensor::from_array(Array::from_shape_vec((1usize, ge_dim, 1), ge.clone())?)?;
        let out1 = ort_ok(e1.run(ort::inputs!["codes" => codes_t, "text" => text_t, "ge" => ge_t]))?;
        let (y_shape, y_data) = out1[0].try_extract_tensor::<f32>()?;
        let in_len = y_shape[y_shape.len() - 1] as usize;
        let ch = y_shape[y_shape.len() - 2] as usize;
        let out_len = if target == 0 { in_len } else { target };
        // 插值（speed != 1）
        let y_final: Vec<f32> = if (speed - 1.0).abs() < 1e-6 {
            y_data.to_vec()
        } else {
            let mut v = Vec::with_capacity(ch * out_len);
            for c in 0..ch {
                let seg = &y_data[c * in_len..(c + 1) * in_len];
                v.extend_from_slice(&upsample_linear1d_pub(seg, in_len, out_len));
            }
            v
        };
        anyhow::ensure!(noise.len() == 192 * out_len, "noise len mismatch: {} vs {}", noise.len(), 192 * out_len);
        let y_t = Tensor::from_array(Array::from_shape_vec((1usize, ch, out_len), y_final)?)?;
        let ge_t2 = Tensor::from_array(Array::from_shape_vec((1usize, ge_dim, 1), ge)?)?;
        let noise_t = Tensor::from_array(Array::from_shape_vec((1usize, 192, out_len), noise.to_vec())?)?;
        let out2 = ort_ok(p2.run(ort::inputs!["y" => y_t, "ge" => ge_t2, "noise" => noise_t]))?;
        let (_sh, data) = out2[0].try_extract_tensor::<f32>()?;
        Ok(data.to_vec())
    }
}
