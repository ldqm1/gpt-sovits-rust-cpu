//! M2: SoVITS 解码（sovits_decode.onnx / 变速拆图 sovits_part1+part2）
//! 输入: codes int64[1,1,L] / text int64[1,N] / refer f32[1,1025,T] / sv_emb f32[1,20480] / noise f32[1,192,2L]
//! 输出: audio f32[1,1,2L*640]
//! speed != 1 时走拆图路径：part1 输出 encoder2 的 y，Rust 线性插值（F.interpolate linear 复刻）
//! 到 int(2L/speed)+1，part2 完成 proj+flow+dec。
use anyhow::Result;
use std::collections::HashMap;
use std::sync::Arc;
use ndarray::Array;
use ort::ep::CPU;
use ort::session::{Session, SessionInputValue};
use ort::value::Tensor;

/// ort 的 builder/session/run 错误类型为非 Send 的泛型 Error<R>，不能直接用 ? 转 anyhow，
/// 这里统一映射为字符串。
fn ort_ok<T, R>(r: std::result::Result<T, ort::Error<R>>) -> anyhow::Result<T> {
    r.map_err(|e| anyhow::anyhow!("ort error: {e:?}"))
}

pub struct SoVitsDecoder {
    session: Session,
    dir: String, // 拆图目录（懒加载用）
    n1: String, n2: String, ng: String, ne: String, // 拆图文件名（v2/v2ProPlus 变体）
    part1: Option<Session>,
    part2: Option<Session>,
    ge1: Option<Session>,
    enc1: Option<Session>,
    stream_prompt: Option<Session>,
    stream_step: Option<Session>,
    // refer+sv 内容 hash -> ge（多参考重复参考时复用）。
    // 普通 HashMap：SoVitsDecoder 经 ModelPool 租借后 &mut 独占访问，无需内部锁。
    ge_cache: HashMap<u64, Arc<Vec<f32>>>,
}

/// refer+sv_emb 内容的简单内容 hash（用于 ge 缓存 key）
fn ge_hash(refer: &[f32], sv: &[f32]) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    let mut mix = |v: u64| {
        h ^= v;
        h = h.wrapping_mul(0x100000001b3);
    };
    mix(refer.len() as u64);
    mix(sv.len() as u64);
    for &v in refer.iter().step_by(7).take(400) {
        mix(v.to_bits() as u64);
    }
    for &v in sv.iter().step_by(31).take(100) {
        mix(v.to_bits() as u64);
    }
    h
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
        let dir = std::path::Path::new(model_path).parent().map(|d| d.to_path_buf()).unwrap_or_default();
        let is_v2 = model_path.contains("_v2");
        let (n1, n2, ng, ne) = if is_v2 {
            ("sovits_part1_v2.onnx", "sovits_part2_v2.onnx", "sovits_ge1_v2.onnx", "sovits_enc1_v2.onnx")
        } else {
            ("sovits_part1.onnx", "sovits_part2.onnx", "sovits_ge1.onnx", "sovits_enc1.onnx")
        };
        Ok(Self {
            session,
            dir: dir.to_string_lossy().to_string(),
            n1: n1.to_string(), n2: n2.to_string(), ng: ng.to_string(), ne: ne.to_string(),
            part1: None, part2: None, ge1: None, enc1: None,
            stream_prompt: None, stream_step: None,
            ge_cache: HashMap::new(),
        })
    }

    /// 懒加载拆图 session（静态函数：字段级借用，避免 &mut self 整体借用冲突）
    fn ensure_loaded(dir: &str, slot: &mut Option<Session>, name: &str) -> Result<()> {
        if slot.is_none() {
            let p = std::path::Path::new(dir).join(name);
            anyhow::ensure!(p.exists(), "{} 不存在（需先导出拆图）", p.display());
            let b = ort_ok(Session::builder())?;
            // 之前为排查动态 Slice/overlap 差异临时禁用图优化；mismatch 已修复（of 布局），恢复默认优化以提速
            let b = ort_ok(b.with_optimization_level(ort::session::builder::GraphOptimizationLevel::All))?;
            // P5 线程矩阵结论：SoVITS 带宽受限，4 线程已接近最优；流水线里省线程给 AR（(8,4) 最优）
            let sovits_threads: String = std::env::var("SOVITS_THREADS").unwrap_or("4".to_string());
            let b = ort_ok(b.with_config_entry("session.intra_op.num_threads", &sovits_threads))?;
            let mut b = ort_ok(b.with_execution_providers([CPU::default().build()]))?;
            *slot = Some(ort_ok(b.commit_from_file(p.to_str().ok_or_else(|| anyhow::anyhow!("bad path"))?))?);
        }
        Ok(())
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

    /// 启动预热：用最小合法输入跑一次 session.run，触发 ORT 图优化 / arena 建立 / kernel 选择，
    /// 把首次请求的一次性初始化开销移到启动阶段（实测首段 decode 3184→~1400ms）。
    /// 不改变任何数值路径（仅 dummy 输入，输出丢弃）。
    pub fn warmup(&mut self) -> Result<()> {
        let l = 1usize;
        let n = 1usize;
        let t = 1usize;
        let codes_t = Tensor::from_array(Array::from_shape_vec((1usize, 1, l), vec![0i64])?)?;
        let text_t = Tensor::from_array(Array::from_shape_vec((1usize, n), vec![0i64])?)?;
        let refer_t = Tensor::from_array(Array::from_shape_vec((1usize, 1025, t), vec![0.0f32; 1025])?)?;
        let noise_t = Tensor::from_array(Array::from_shape_vec((1usize, 192, 2 * l), vec![0.0f32; 192 * 2])?)?;
        let has_sv = self.session.inputs().iter().any(|i| i.name() == "sv_emb");
        let mut feed: Vec<(String, SessionInputValue)> = vec![
            ("codes".into(), codes_t.into()),
            ("text".into(), text_t.into()),
            ("refer".into(), refer_t.into()),
        ];
        if has_sv {
            let sv_t = Tensor::from_array(Array::from_shape_vec((1usize, 20480), vec![0.0f32; 20480])?)?;
            feed.push(("sv_emb".into(), sv_t.into()));
        }
        feed.push(("noise".into(), noise_t.into()));
        let out = ort_ok(self.session.run(feed))?;
        let (_s, data) = out[0].try_extract_tensor::<f32>()?;
        std::hint::black_box(data.len());
        // 预热流式拆图模型（sovits_stream_prompt/step 为懒加载；不预热则首块 decode 含模型加载，
        // 实测首 chunk 3870ms vs 预热后 ~550ms）
        Self::ensure_loaded(&self.dir, &mut self.stream_prompt, "sovits_stream_prompt.onnx")?;
        Self::ensure_loaded(&self.dir, &mut self.stream_step, "sovits_stream_step.onnx")?;
        if let Some(sp) = self.stream_prompt.as_mut() {
            let codes_t = Tensor::from_array(Array::from_shape_vec((1usize, 1, 1), vec![0i64])?)?;
            let text_t = Tensor::from_array(Array::from_shape_vec((1usize, 1), vec![0i64])?)?;
            let refer_t = Tensor::from_array(Array::from_shape_vec((1usize, 1025, 1), vec![0.0f32; 1025])?)?;
            let sv_t = Tensor::from_array(Array::from_shape_vec((1usize, 20480), vec![0.0f32; 20480])?)?;
            let noise_t = Tensor::from_array(Array::from_shape_vec((1usize, 192, 2), vec![0.0f32; 384])?)?;
            let o = ort_ok(sp.run(ort::inputs![
                "codes" => codes_t, "text" => text_t, "refer" => refer_t, "sv_emb" => sv_t, "noise" => noise_t,
            ]))?;
            let (_s0, a) = o[0].try_extract_tensor::<f32>()?;
            let (_s1, lt) = o[1].try_extract_tensor::<f32>()?;
            std::hint::black_box((a.len(), lt.len()));
        }
        if let Some(ss) = self.stream_step.as_mut() {
            // 与真实流式调用一致：codes=chunk+overlap(26)、rl=(24+2)*2=52、noise 52 帧、of 4 帧
            let codes_t = Tensor::from_array(Array::from_shape_vec((1usize, 1, 26), vec![0i64; 26])?)?;
            let text_t = Tensor::from_array(Array::from_shape_vec((1usize, 1), vec![0i64])?)?;
            let refer_t = Tensor::from_array(Array::from_shape_vec((1usize, 1025, 1), vec![0.0f32; 1025])?)?;
            let sv_t = Tensor::from_array(Array::from_shape_vec((1usize, 20480), vec![0.0f32; 20480])?)?;
            let noise_t = Tensor::from_array(Array::from_shape_vec((1usize, 192, 52), vec![0.0f32; 192 * 52])?)?;
            let rl_t = Tensor::from_array(Array::from_shape_vec((1usize,), vec![52i64])?)?;
            let of_t = Tensor::from_array(Array::from_shape_vec((1usize, 192, 4), vec![0.0f32; 192 * 4])?)?;
            let o = ort_ok(ss.run(ort::inputs![
                "codes" => codes_t, "text" => text_t, "refer" => refer_t, "sv_emb" => sv_t,
                "noise" => noise_t, "result_length" => rl_t, "overlap_frames" => of_t,
            ]))?;
            let (_s0, a) = o[0].try_extract_tensor::<f32>()?;
            let (_s1, lt) = o[1].try_extract_tensor::<f32>()?;
            std::hint::black_box((a.len(), lt.len()));
        }
        Ok(())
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
        Self::ensure_loaded(&self.dir, &mut self.part1, &self.n1)?;
        let p1 = self.part1.as_mut().unwrap();
        Self::ensure_loaded(&self.dir, &mut self.part2, &self.n2)?;
        let p2 = self.part2.as_mut().unwrap();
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
        let (ge_shape, ge_data) = out1[1].try_extract_tensor::<f32>()?;
        // ge 维度随模型变化（v2=512 / v2ProPlus=1024）——不可硬编码 1024
        let ge_dim = ge_shape[ge_shape.len() - 2] as usize;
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
        let ge_t = Tensor::from_array(Array::from_shape_vec((1usize, ge_dim, 1), ge_data.to_vec())?)?;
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
        Self::ensure_loaded(&self.dir, &mut self.ge1, &self.ng)?;
        let g1 = self.ge1.as_mut().unwrap();
        Self::ensure_loaded(&self.dir, &mut self.enc1, &self.ne)?;
        let e1 = self.enc1.as_mut().unwrap();
        Self::ensure_loaded(&self.dir, &mut self.part2, &self.n2)?;
        let p2 = self.part2.as_mut().unwrap();
        // 每个参考跑 ge1（ge 维度按模型动态：v2=512 / v2P=1024）
        let mut ge_sum: Vec<f32> = Vec::new();
        let mut ge_any = false;
        for (refer, sv) in refs {
            let t = refer.len() / 1025;
            anyhow::ensure!(refer.len() == 1025 * t, "refer len not multiple of 1025");
            anyhow::ensure!(sv.len() == 20480, "sv_emb len != 20480");
            // ge 缓存：同一参考重复出现时复用 ge1 结果（&mut 独占访问，普通 HashMap 单次 get）
            let key = ge_hash(refer, sv);
            let ge_i: Option<Arc<Vec<f32>>> = self.ge_cache.get(&key).cloned();
            let ge_i = match ge_i {
                Some(v) => v,
                None => {
                    let refer_t = Tensor::from_array(Array::from_shape_vec((1usize, 1025, t), refer.to_vec())?)?;
                    let mut feed_g: Vec<(String, SessionInputValue)> = vec![("refer".into(), refer_t.into())];
                    if g1.inputs().iter().any(|i| i.name() == "sv_emb") {
                        let sv_t = Tensor::from_array(Array::from_shape_vec((1usize, 20480), sv.to_vec())?)?;
                        feed_g.push(("sv_emb".into(), sv_t.into()));
                    }
                    let out = ort_ok(g1.run(feed_g))?;
                    let (_sh, ge_raw) = out[0].try_extract_tensor::<f32>()?;
                    let arc = Arc::new(ge_raw.to_vec());
                    self.ge_cache.insert(key, arc.clone());
                    arc
                }
            };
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
    /// 真流式：首块解码（无 result_length/overlap_frames）-> (audio, latent)
    pub fn decode_stream_prompt(
        &mut self,
        codes: &[i64],
        text: &[i64],
        refer: &[f32],
        sv_emb: &[f32],
        noise: &[f32],
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        Self::ensure_loaded(&self.dir, &mut self.stream_prompt, "sovits_stream_prompt.onnx")?;
        let sp = self.stream_prompt.as_mut().unwrap();
        let l = codes.len();
        let n = text.len();
        let t = refer.len() / 1025;
        let codes_t = Tensor::from_array(Array::from_shape_vec((1usize, 1, l), codes.to_vec())?)?;
        let text_t = Tensor::from_array(Array::from_shape_vec((1usize, n), text.to_vec())?)?;
        let refer_t = Tensor::from_array(Array::from_shape_vec((1usize, 1025, t), refer.to_vec())?)?;
        let sv_t = Tensor::from_array(Array::from_shape_vec((1usize, 20480), sv_emb.to_vec())?)?;
        let noise_t = Tensor::from_array(Array::from_shape_vec((1usize, 192, noise.len() / 192), noise.to_vec())?)?;
        let out = ort_ok(sp.run(ort::inputs![
            "codes" => codes_t, "text" => text_t, "refer" => refer_t, "sv_emb" => sv_t, "noise" => noise_t,
        ]))?;
        let (_s0, audio) = out[0].try_extract_tensor::<f32>()?;
        let (_s1, latent) = out[1].try_extract_tensor::<f32>()?;
        Ok((audio.to_vec(), latent.to_vec()))
    }

    /// 真流式：后续块解码 -> (audio, latent)。overlap_frames 为上次 latent 尾部 2*overlap 帧。
    pub fn decode_stream_step(
        &mut self,
        codes: &[i64],
        text: &[i64],
        refer: &[f32],
        sv_emb: &[f32],
        noise: &[f32],
        result_length: i64,
        overlap_frames: &[f32],
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        Self::ensure_loaded(&self.dir, &mut self.stream_step, "sovits_stream_step.onnx")?;
        let ss = self.stream_step.as_mut().unwrap();
        let l = codes.len();
        let n = text.len();
        let t = refer.len() / 1025;
        let ov = overlap_frames.len() / 192;
        let codes_t = Tensor::from_array(Array::from_shape_vec((1usize, 1, l), codes.to_vec())?)?;
        let text_t = Tensor::from_array(Array::from_shape_vec((1usize, n), text.to_vec())?)?;
        let refer_t = Tensor::from_array(Array::from_shape_vec((1usize, 1025, t), refer.to_vec())?)?;
        let sv_t = Tensor::from_array(Array::from_shape_vec((1usize, 20480), sv_emb.to_vec())?)?;
        let noise_t = Tensor::from_array(Array::from_shape_vec((1usize, 192, noise.len() / 192), noise.to_vec())?)?;
        let rl_t = Tensor::from_array(Array::from_shape_vec((1usize,), vec![result_length])?)?;
        let of_t = Tensor::from_array(Array::from_shape_vec((1usize, 192, ov), overlap_frames.to_vec())?)?;
        let feed: Vec<(String, SessionInputValue)> = vec![
            ("codes".into(), codes_t.into()),
            ("text".into(), text_t.into()),
            ("refer".into(), refer_t.into()),
            ("sv_emb".into(), sv_t.into()),
            ("noise".into(), noise_t.into()),
            ("result_length".into(), rl_t.into()),
            ("overlap_frames".into(), of_t.into()),
        ];
        let out = ss.run(feed).map_err(|e| anyhow::anyhow!("step run err: {e}"))?;
        let (_s0, audio) = out[0].try_extract_tensor::<f32>()?;
        let (_s1, latent) = out[1].try_extract_tensor::<f32>()?;
        Ok((audio.to_vec(), latent.to_vec()))
    }
}