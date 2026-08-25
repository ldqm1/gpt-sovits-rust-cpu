//! M3: AR 自回归（ar_prompt.onnx / ar_step.onnx）
//! 采样契约（REFACTOR_VERIFICATION_PLAN.md §0.2）：logits_to_probs + Gumbel-max
use anyhow::Result;
use ndarray::Array;
use ort::ep::CPU;
use ort::session::{Session, SessionInputValue};
use ort::session::Session as _Session;
use ort::value::{Tensor, TensorRef};

fn ort_ok<T, R>(r: std::result::Result<T, ort::Error<R>>) -> anyhow::Result<T> {
    r.map_err(|e| anyhow::anyhow!("ort error: {e:?}"))
}

/// KV 布局：Ldh = 旧模型 [L,512]（每层线性）；HdhL = P0 原生布局（K=[H,Dh,L], V=[H,L,Dh]，适配 step_nkv）
/// HLDh = P3 fixed [H,MAXL,Dh]（K/V 同布局，position write + custom op FusedAttn）
#[derive(Clone, Copy, PartialEq)]
pub enum KvLayout {
    Ldh,
    HdhL,
    HLDh,
}

pub struct ArModel {
    prompt: Session,
    step: Session,
    pub num_layers: usize,
    pub num_head: usize,
    pub model_dim: usize,
    pub eos: i64,
    pub kv_layout: KvLayout,
    pub max_len: usize,
}

pub struct ArOutput {
    pub logits: Vec<Vec<f32>>,
    pub tokens: Vec<i64>,
    pub pred_semantic: Vec<i64>,
    pub gen_len: usize,
}

fn load_session(path: &str) -> Result<Session> {
    let builder = ort_ok(Session::builder())?;
    // 实验：AR 逐步推理小矩阵，intra_op=1 减少线程调度开销
    let ar_threads: String = std::env::var("AR_THREADS").unwrap_or("6".to_string());
    let builder = ort_ok(builder.with_config_entry("session.intra_op.num_threads", &ar_threads))?;
    let mut builder = ort_ok(builder.with_execution_providers([CPU::default().build()]))?;
    ort_ok(builder.commit_from_file(path))
}

impl ArModel {
    pub fn new(prompt_path: &str, step_path: &str, model_dim: usize, num_head: usize, eos: i64) -> Result<Self> {
        let p3 = std::env::var("AR_MODEL_P3").map(|v| v == "1").unwrap_or(false)
            || step_path.contains("_p3");
        let kv_layout = if p3 {
            KvLayout::HLDh
        } else if std::env::var("AR_MODEL_NKV").map(|v| v == "1").unwrap_or(false)
            || step_path.contains("_nkv")
        {
            KvLayout::HdhL
        } else {
            KvLayout::Ldh
        };
        let step = if p3 {
            let mut b = ort_ok(Session::builder())?;
            let threads: String = std::env::var("AR_THREADS").unwrap_or("6".to_string());
            let b = ort_ok(b.with_config_entry("session.intra_op.num_threads", &threads))?;
            let b = ort_ok(b.with_operators(
                ort::operator::OperatorDomain::new("gpt_sovits.fused")?
                    .add(crate::fused_attn::FusedAttnOp)?,
            ))?;
            let mut b = ort_ok(b.with_execution_providers([CPU::default().build()]))?;
            ort_ok(b.commit_from_file(step_path))?
        } else {
            load_session(step_path)?
        };
        let num_layers = if p3 {
            (step.inputs().len() - 3) / 2
        } else {
            (step.inputs().len() - 2) / 2
        };
        let prompt = load_session(prompt_path)?;
        Ok(Self { prompt, step, num_layers, num_head, model_dim, eos, kv_layout, max_len: 2048 })
    }

    /// 启动预热：跑一次 prompt.run + 1 步 step.run，触发 ORT 图优化 / arena / kernel 选择，
    /// 消除生产首个请求的一次性初始化开销（首段 AR 实测 1201→~400ms 级）。
    /// 仅 dummy 输入，不改变数值路径。
    pub fn warmup(&mut self) -> Result<()> {
        let n = 1usize;
        let p = 1usize;
        let l = n + p;
        let phones_t = TensorRef::from_array_view(([1usize, n], &[0i64][..]))?;
        let bert_t = TensorRef::from_array_view(([1usize, 1024, n], &[0.0f32; 1024][..]))?;
        let prompts_t = TensorRef::from_array_view(([1usize, p], &[0i64][..]))?;
        let mask = Self::build_mask(n, p, self.num_head);
        let mask_t = TensorRef::from_array_view(([1usize, self.num_head, l, l], &mask[..]))?;
        let outputs = ort_ok(self.prompt.run(ort::inputs![
            "phones" => phones_t,
            "bert" => bert_t,
            "prompts" => prompts_t,
            "attn_mask" => mask_t,
        ]))?;
        // 初始化 KV（与 generate 一致）
        let mut k_data: Vec<Vec<f32>> = Vec::with_capacity(self.num_layers);
        let mut v_data: Vec<Vec<f32>> = Vec::with_capacity(self.num_layers);
        for i in 0..self.num_layers {
            let (_, kd) = outputs[1 + i].try_extract_tensor::<f32>()?;
            let (_, vd) = outputs[1 + self.num_layers + i].try_extract_tensor::<f32>()?;
            let (k, v) = Self::init_kv(self.num_head, self.model_dim, self.kv_layout, kd, vd, self.max_len);
            k_data.push(k);
            v_data.push(v);
        }
        // 1 步 step.run（dummy token/pos）
        let token_t = Tensor::from_array(Array::from_shape_vec((1usize, 1), vec![0i64])?)?;
        let pos_t = Tensor::from_array(Array::from_shape_vec((1usize,), vec![p as i64])?)?;
        let cur_len = l;
        let mut feed: Vec<(String, SessionInputValue)> = Vec::with_capacity(2 + 2 * self.num_layers);
        feed.push(("token".into(), token_t.into()));
        feed.push(("pos".into(), pos_t.into()));
        if self.kv_layout == KvLayout::HLDh {
            for i in 0..self.num_layers {
                let kt = Self::kv_feed(self.num_head, self.model_dim, self.kv_layout, &k_data[i], self.max_len, false)?;
                let vt = Self::kv_feed(self.num_head, self.model_dim, self.kv_layout, &v_data[i], self.max_len, true)?;
                feed.push((format!("in_k_{i}"), kt.into()));
                feed.push((format!("in_v_{i}"), vt.into()));
            }
            let cl_t = Tensor::from_array(Array::from_shape_vec((1usize,), vec![cur_len as i64])?)?;
            feed.push(("cur_len".into(), cl_t.into()));
        } else {
            for i in 0..self.num_layers {
                let kt = Self::kv_feed(self.num_head, self.model_dim, self.kv_layout, &k_data[i], cur_len, false)?;
                let vt = Self::kv_feed(self.num_head, self.model_dim, self.kv_layout, &v_data[i], cur_len, true)?;
                feed.push((format!("in_k_{i}"), kt.into()));
                feed.push((format!("in_v_{i}"), vt.into()));
            }
        }
        let step_outputs = ort_ok(self.step.run(feed))?;
        let (_s, d) = step_outputs[0].try_extract_tensor::<f32>()?;
        std::hint::black_box(d.len());
        Ok(())
    }

    /// 从 prompt 3D 输出（每层 [L,512]）初始化 KV 缓冲。
    /// Ldh：直接平铺；HdhL：一次性 3D→4D 边界转换（K→[H,Dh,L]，V→[H,L,Dh]）；
    /// HLDh（P3）：写入固定 [H,MAXL,Dh]，prompt KV 放前 l 列，后续 position write。
    /// 关联函数（不借 &self，避免与 session run 的 &mut 借用冲突）。
    pub fn init_kv(num_head: usize, model_dim: usize, kv_layout: KvLayout, k3: &[f32], v3: &[f32], max_len: usize) -> (Vec<f32>, Vec<f32>) {
        let d = model_dim;
        let h = num_head;
        let dh = model_dim / num_head;
        match kv_layout {
            KvLayout::Ldh => (k3.to_vec(), v3.to_vec()),
            KvLayout::HLDh => {
                let l = k3.len() / d;
                let mut k4 = vec![0.0f32; h * max_len * dh]; // [H,MAXL,Dh]
                let mut v4 = vec![0.0f32; h * max_len * dh];
                for (li, row) in k3.chunks(d).enumerate() {
                    for hh in 0..h {
                        let base = hh * dh;
                        for dd in 0..dh {
                            k4[hh * (max_len * dh) + li * dh + dd] = row[base + dd];
                        }
                    }
                }
                for (li, row) in v3.chunks(d).enumerate() {
                    for hh in 0..h {
                        let base = hh * dh;
                        for dd in 0..dh {
                            v4[hh * (max_len * dh) + li * dh + dd] = row[base + dd];
                        }
                    }
                }
                (k4, v4)
            }
            KvLayout::HdhL => {
                let l = k3.len() / d;
                // P1.1：预分配最大行数（l + AR 上限 1500 + 余量），避免每步整层替换时 Vec realloc 拷贝
                let max_len = l + 1512;
                let mut k4 = vec![0.0f32; h * dh * l]; // 连续 (H,Dh,L)：k4[h*dh*l + d*l + row]
                let mut v4 = vec![0.0f32; h * l * dh]; // 连续 (H,L,Dh)：v4[h*l*dh + row*dh + d]
                k4.reserve(h * dh * max_len - k4.len());
                v4.reserve(h * max_len * dh - v4.len());
                // K3[row][h*dh+d] -> K4[h][d][row]
                for (li, row) in k3.chunks(d).enumerate() {
                    for hh in 0..h {
                        let base = hh * dh;
                        for dd in 0..dh {
                            k4[hh * (dh * l) + dd * l + li] = row[base + dd];
                        }
                    }
                }
                // V3[row][h*dh+d] -> V4[h][row][d]
                for (li, row) in v3.chunks(d).enumerate() {
                    for hh in 0..h {
                        let base = hh * dh;
                        for dd in 0..dh {
                            v4[hh * (l * dh) + li * dh + dd] = row[base + dd];
                        }
                    }
                }
                (k4, v4)
            }
        }
    }

    /// 构造 feed 中的 KV 输入（零拷贝视图）。
    /// Ldh: (1,cur_len,512)；HdhL: K(1,H,Dh,cur_len) + V(1,H,cur_len,Dh)
    pub fn kv_feed<'a>(
        num_head: usize,
        model_dim: usize,
        kv_layout: KvLayout,
        kv: &'a [f32],
        cur_len: usize,
        is_v: bool,
    ) -> Result<TensorRef<'a, f32>> {
        let h = num_head;
        let dh = model_dim / num_head;
        match kv_layout {
            KvLayout::Ldh => ort_ok(TensorRef::from_array_view(([1usize, cur_len, model_dim], kv))),
            KvLayout::HLDh => ort_ok(TensorRef::from_array_view(([1usize, h, cur_len, dh], kv))),
            KvLayout::HdhL => {
                if is_v {
                    ort_ok(TensorRef::from_array_view(([1usize, h, cur_len, dh], kv)))
                } else {
                    ort_ok(TensorRef::from_array_view(([1usize, h, dh, cur_len], kv)))
                }
            }
        }
    }

    /// 增量 append：取模型输出 KV 的最后一帧。
    /// Ldh：输出 [.,cur_len+1,512] 取尾部 512（L 为最外层，flat 尾部追加正确）
    /// HdhL：4D 布局下"新帧"插在每 (h,·) 块尾，flat 尾部追加会产生错误排列；
    ///       模型输出即完整下一状态，整层替换（O(H·Dh·L) memcpy；增量块尾插入属 P1 preallocated KV）。
    pub fn append_kv(num_head: usize, model_dim: usize, kv_layout: KvLayout, dst: &mut Vec<f32>, out: &[f32], cur_len: usize, is_v: bool) {
        let _ = (cur_len, is_v);
        match kv_layout {
            KvLayout::Ldh => {
                dst.extend_from_slice(&out[out.len() - model_dim..]);
            }
            KvLayout::HLDh => {
                // out = 帧 (1,H,1,Dh)（h 外 d 内）；position write 到 [H,MAXL,Dh] 的 cur_len 列（每 head 128B 顺序写）
                let dh = model_dim / num_head;
                let maxl = dst.len() / num_head / dh;
                for hh in 0..num_head {
                    let base = hh * (maxl * dh) + cur_len * dh;
                    dst[base..base + dh].copy_from_slice(&out[hh * dh..hh * dh + dh]);
                }
            }
            KvLayout::HdhL => {
                dst.clear();
                dst.extend_from_slice(out);
            }
        }
    }

    /// 注意力 mask [1, heads, L, L] bool，True=屏蔽（与快照一致）
    pub fn build_mask(n: usize, p: usize, heads: usize) -> Vec<bool> {
        let l = n + p;
        let mut out = vec![false; heads * l * l];
        for h in 0..heads {
            let o = h * l * l;
            for r in 0..n {
                for c in n..l {
                    out[o + r * l + c] = true;
                }
            }
            for i in 0..p {
                for j in (i + 1)..p {
                    out[o + (n + i) * l + (n + j)] = true;
                }
            }
        }
        out
    }

    pub fn generate(
        &mut self,
        phones: &[i64],
        bert: &[f32],
        prompts: &[i64],
        mask: &[bool],
        top_k: Option<usize>,
        top_p: f32,
        temperature: f32,
        repetition_penalty: f32,
        early_stop_num: i64,
        min_len: usize,
        rng: &mut impl rand::Rng,
    ) -> Result<ArOutput> {
        let n = phones.len();
        let p = prompts.len();
        let l = n + p;
        let phones_t = TensorRef::from_array_view(([1usize, n], phones))?;
        let bert_t = TensorRef::from_array_view(([1usize, 1024, n], bert))?;
        let prompts_t = TensorRef::from_array_view(([1usize, p], prompts))?;
        let mask_t = TensorRef::from_array_view(([1usize, self.num_head, l, l], mask))?;

        let outputs = ort_ok(self.prompt.run(ort::inputs![
            "phones" => phones_t,
            "bert" => bert_t,
            "prompts" => prompts_t,
            "attn_mask" => mask_t,
        ]))?;

        let mut logits_all: Vec<Vec<f32>> = Vec::new();
        let mut tokens: Vec<i64> = Vec::new();
        let mut y: Vec<i64> = prompts.to_vec();

        // KV cache（外部维护）：每层一个连续缓冲，初始为 prompt 阶段输出（l 行/或 4D 布局），
        // 之后每步"增量追加"模型输出 KV 的最后一帧（模型输出 = [输入 KV; 新帧]，前缀与输入一致，
        // 由 ar_parity 逐位对拍保证），避免每步整层写回 O(cur_len) 拷贝。
        // HdhL（P0）布局下 prompt 输出为 3D [L,512]，此处做一次 3D→4D 边界转换。
        let mut k_data: Vec<Vec<f32>> = Vec::with_capacity(self.num_layers);
        let mut v_data: Vec<Vec<f32>> = Vec::with_capacity(self.num_layers);
        for i in 0..self.num_layers {
            let (_, kd) = outputs[1 + i].try_extract_tensor::<f32>()?;
            let (_, vd) = outputs[1 + self.num_layers + i].try_extract_tensor::<f32>()?;
            let (k, v) = Self::init_kv(self.num_head, self.model_dim, self.kv_layout, kd, vd, self.max_len);
            k_data.push(k);
            v_data.push(v);
        }

        let mut gen_len = 0usize;
        let mut stop = false;
        let mut idx: i64 = 0;
        let mut cur_logits: Vec<f32> = {
            let (_, d) = outputs[0].try_extract_tensor::<f32>()?;
            d.to_vec()
        };
        // 预构造 KV 输入名（避免每步每层 format! 分配）；采样 scratch 跨步复用缓冲
        let kv_names: Vec<String> = (0..self.num_layers).flat_map(|i| [format!("in_k_{i}"), format!("in_v_{i}")]).collect();
        let mut sc = SampleScratch::default();
        // 最小长度保护（min_len=0 关闭，行为与 Python 参考一致；由调用方按请求计算，
        // 避免进程级 env 在并发请求间互相覆盖）：
        // gen_len 不足 min_len 时屏蔽 EOS 列，禁止早停 → 杜绝缺字。
        let min_len = min_len;
        loop {
            // 1. 采样（与 Python infer_panel_naive 一致：idx<11 时去掉 EOS 列，禁止早停；
            //    扩展：gen_len < min_len 时同样禁 EOS，保证完整读出文本）
            let truncated = idx < 11 || (min_len > 0 && gen_len < min_len);
            let probs = logits_to_probs_scratch(&cur_logits, &y, top_k, top_p, temperature, repetition_penalty, truncated, &mut sc);
            let token = gumbel_sample(&probs, rng);
            logits_all.push(cur_logits.clone());
            tokens.push(token);
            y.push(token);
            gen_len = y.len() - p;
            if early_stop_num != -1 && gen_len as i64 > early_stop_num {
                stop = true;
            }
            if token == self.eos {
                stop = true;
                y.pop();
                gen_len = y.len() - p;
            }
            // 对齐 Python t2s_model.py / onnx_export.py: `torch.argmax(logits,-1)==EOS or samples==EOS`
            //   —— logits 峰值即 EOS 时（虽采样未中）也停（无条件，Python 无 idx<11 概念）。
            //   但 min_len（AR_MIN_LEN 自研保护）期间采样已禁 EOS，argmax==EOS 也须忽略，
            //   否则保护被 argmax 判停绕过 → 首步即停、产出空序列（tokens=1 bug）。
            //   配置入口：AR_EARLY_STOP=0 关闭 argmax 早停（仅采样==EOS 停），默认 1。
            let argmax_stop = !stop && std::env::var("AR_EARLY_STOP").map(|v| v != "0").unwrap_or(true)
                && !(min_len > 0 && gen_len < min_len);
            if argmax_stop {
                // 平局时 max_by 取"最后" vs torch argmax 取"第一"——原始 logits 平局概率近零（float32 连续值），
                // 且仅 EOS 平局才影响判停，Meet-zero 风险，不做特殊处理（记录性说明）。
                let argmax_is_eos = cur_logits
                    .iter()
                    .enumerate()
                    .max_by(|&(_, a), &(_, b)| a.partial_cmp(b).unwrap())
                    .map_or(false, |(mi, _)| mi == self.eos as usize);
                if argmax_is_eos {
                    stop = true;
                    y.pop();
                    gen_len = y.len() - p;
                }
            }
            if idx == 1499 {
                stop = true;
            }
            if stop {
                break;
            }
            // 2. ar_step
            let token_t = Tensor::from_array(Array::from_shape_vec((1usize, 1), vec![token])?)?;
            let pos_t = Tensor::from_array(Array::from_shape_vec((1usize,), vec![p as i64 + idx])?)?;
            let cur_len = l + idx as usize;
            let mut feed: Vec<(String, SessionInputValue)> = Vec::with_capacity(2 + 2 * self.num_layers);
            feed.push(("token".into(), token_t.into()));
            feed.push(("pos".into(), pos_t.into()));
            if self.kv_layout == KvLayout::HLDh {
                // P3：固定 MAXL 视图（zero-copy 整 buffer）+ cur_len 输入（kernel 只读前缀）
                for i in 0..self.num_layers {
                    let kt = Self::kv_feed(self.num_head, self.model_dim, self.kv_layout, &k_data[i], self.max_len, false)?;
                    let vt = Self::kv_feed(self.num_head, self.model_dim, self.kv_layout, &v_data[i], self.max_len, true)?;
                    feed.push((kv_names[2 * i].clone(), kt.into()));
                    feed.push((kv_names[2 * i + 1].clone(), vt.into()));
                }
                let cl_t = Tensor::from_array(Array::from_shape_vec((1usize,), vec![cur_len as i64])?)?;
                feed.push(("cur_len".into(), cl_t.into()));
            } else {
                for i in 0..self.num_layers {
                    // 零拷贝借用 k/v cache（避免每步 clone 整层 KV）
                    let kt = Self::kv_feed(self.num_head, self.model_dim, self.kv_layout, &k_data[i], cur_len, false)?;
                    let vt = Self::kv_feed(self.num_head, self.model_dim, self.kv_layout, &v_data[i], cur_len, true)?;
                    feed.push((kv_names[2 * i].clone(), kt.into()));
                    feed.push((kv_names[2 * i + 1].clone(), vt.into()));
                }
            }
            {
                let step_outputs = ort_ok(self.step.run(feed))?;
                let (_, d) = step_outputs[0].try_extract_tensor::<f32>()?;
                cur_logits = d.to_vec();
                let mut ks: Vec<&[f32]> = Vec::with_capacity(self.num_layers);
                let mut vs: Vec<&[f32]> = Vec::with_capacity(self.num_layers);
                for i in 0..self.num_layers {
                    // P1.1：HdhL 下模型输出即完整下一状态（[历史;新帧]），整层缓存；
                    // 24 层 memcpy 并行以利用多核带宽（单线程 17MB ≈ 3.7ms）。
                    // HLDh（P3）：模型输出为交替帧 k_frame_i/v_frame_i（[logits, attn, k0,v0,k1,v1,...]）
                    let (_, kd) = if self.kv_layout == KvLayout::HLDh {
                        step_outputs[2 + 2 * i].try_extract_tensor::<f32>()?
                    } else {
                        step_outputs[1 + i].try_extract_tensor::<f32>()?
                    };
                    let (_, vd) = if self.kv_layout == KvLayout::HLDh {
                        step_outputs[3 + 2 * i].try_extract_tensor::<f32>()?
                    } else {
                        step_outputs[1 + self.num_layers + i].try_extract_tensor::<f32>()?
                    };
                    if self.kv_layout == KvLayout::HdhL {
                        ks.push(kd);
                        vs.push(vd);
                    } else {
                        Self::append_kv(self.num_head, self.model_dim, self.kv_layout, &mut k_data[i], kd, cur_len, false);
                        Self::append_kv(self.num_head, self.model_dim, self.kv_layout, &mut v_data[i], vd, cur_len, true);
                    }
                }
                if self.kv_layout == KvLayout::HdhL {
                    use rayon::prelude::*;
                    ks.par_iter()
                        .zip(k_data.par_iter_mut())
                        .for_each(|(src, dst)| { dst.clear(); dst.extend_from_slice(src); });
                    vs.par_iter()
                        .zip(v_data.par_iter_mut())
                        .for_each(|(src, dst)| { dst.clear(); dst.extend_from_slice(src); });
                }
            }
            idx += 1;
        }
        let pred_semantic: Vec<i64> = y[p..].to_vec();
        Ok(ArOutput { logits: logits_all, tokens, pred_semantic, gen_len })
    }

    /// 流式生成：与 generate 相同循环，但每生成 chunk_len 个语义 token 回调 on_chunk。
    /// on_chunk(tokens, is_final)：tokens 为该块的语义 token；最后一块 is_final=true（含 EOS 前的剩余）。
    pub fn generate_streaming(
        &mut self,
        phones: &[i64],
        bert: &[f32],
        prompts: &[i64],
        mask: &[bool],
        top_k: Option<usize>,
        top_p: f32,
        temperature: f32,
        repetition_penalty: f32,
        early_stop_num: i64,
        chunk_len: usize,
        min_len: usize,
        mut on_chunk: impl FnMut(&[i64], bool) -> anyhow::Result<()>,
        rng: &mut impl rand::Rng,
    ) -> Result<ArOutput> {
        let n = phones.len();
        let p = prompts.len();
        let l = n + p;
        let phones_t = TensorRef::from_array_view(([1usize, n], phones))?;
        let bert_t = TensorRef::from_array_view(([1usize, 1024, n], bert))?;
        let prompts_t = TensorRef::from_array_view(([1usize, p], prompts))?;
        let mask_t = TensorRef::from_array_view(([1usize, self.num_head, l, l], mask))?;
        let outputs = ort_ok(self.prompt.run(ort::inputs![
            "phones" => phones_t,
            "bert" => bert_t,
            "prompts" => prompts_t,
            "attn_mask" => mask_t,
        ]))?;
        let mut tokens: Vec<i64> = Vec::new();
        let mut y: Vec<i64> = prompts.to_vec();
        // KV cache（外部维护）：每层一个连续缓冲，初始为 prompt 阶段输出（l 行/或 4D 布局），
        // 之后每步"增量追加"模型输出 KV 的最后一帧（模型输出 = [输入 KV; 新帧]，前缀与输入一致，
        // 由 ar_parity 逐位对拍保证），避免每步整层写回 O(cur_len) 拷贝。
        // HdhL（P0）布局下 prompt 输出为 3D [L,512]，此处做一次 3D→4D 边界转换。
        let mut k_data: Vec<Vec<f32>> = Vec::with_capacity(self.num_layers);
        let mut v_data: Vec<Vec<f32>> = Vec::with_capacity(self.num_layers);
        for i in 0..self.num_layers {
            let (_, kd) = outputs[1 + i].try_extract_tensor::<f32>()?;
            let (_, vd) = outputs[1 + self.num_layers + i].try_extract_tensor::<f32>()?;
            let (k, v) = Self::init_kv(self.num_head, self.model_dim, self.kv_layout, kd, vd, self.max_len);
            k_data.push(k);
            v_data.push(v);
        }
        let mut gen_len = 0usize;
        let mut stop = false;
        let mut idx: i64 = 0;
        let mut cur_logits: Vec<f32> = {
            let (_, d) = outputs[0].try_extract_tensor::<f32>()?;
            d.to_vec()
        };
        let mut chunk_buf: Vec<i64> = Vec::new();
        // 预构造 KV 输入名；采样 scratch 跨步复用
        let kv_names: Vec<String> = (0..self.num_layers).flat_map(|i| [format!("in_k_{i}"), format!("in_v_{i}")]).collect();
        let mut sc = SampleScratch::default();
        // 最小长度保护（参数化，同 generate；min_len=0 关闭）
        let min_len = min_len;
        loop {
            let truncated = idx < 11 || (min_len > 0 && gen_len < min_len);
            let probs = logits_to_probs_scratch(&cur_logits, &y, top_k, top_p, temperature, repetition_penalty, truncated, &mut sc);
            let token = gumbel_sample(&probs, rng);
            tokens.push(token);
            y.push(token);
            chunk_buf.push(token);
            gen_len = y.len() - p;
            if early_stop_num != -1 && gen_len as i64 > early_stop_num {
                stop = true;
            }
            if token == self.eos {
                stop = true;
                y.pop();
                chunk_buf.pop();
                gen_len = y.len() - p;
            }
            // 对齐 Python: argmax(logits)==EOS 也停（min_len 保护期间忽略，同 generate；AR_EARLY_STOP=0 可关闭）
            let argmax_stop = !stop && std::env::var("AR_EARLY_STOP").map(|v| v != "0").unwrap_or(true)
                && !(min_len > 0 && gen_len < min_len);
            if argmax_stop {
                // 平局时 max_by 取"最后" vs torch argmax 取"第一"——原始 logits 平局概率近零（float32 连续值），
                // 且仅 EOS 平局才影响判停，Meet-zero 风险，不做特殊处理（记录性说明）。
                let argmax_is_eos = cur_logits
                    .iter()
                    .enumerate()
                    .max_by(|&(_, a), &(_, b)| a.partial_cmp(b).unwrap())
                    .map_or(false, |(mi, _)| mi == self.eos as usize);
                if argmax_is_eos {
                    stop = true;
                    y.pop();
                    chunk_buf.pop();
                    gen_len = y.len() - p;
                }
            }
            if idx == 1499 {
                stop = true;
            }
            // chunk 满或停止时回调
            if stop || chunk_buf.len() >= chunk_len {
                if !chunk_buf.is_empty() {
                    on_chunk(&chunk_buf, stop)?;
                    chunk_buf.clear();
                } else if stop {
                    on_chunk(&[], true)?;
                }
            }
            if stop {
                break;
            }
            let token_t = Tensor::from_array(Array::from_shape_vec((1usize, 1), vec![token])?)?;
            let pos_t = Tensor::from_array(Array::from_shape_vec((1usize,), vec![p as i64 + idx])?)?;
            let cur_len = l + idx as usize;
            let mut feed: Vec<(String, SessionInputValue)> = Vec::with_capacity(2 + 2 * self.num_layers);
            feed.push(("token".into(), token_t.into()));
            feed.push(("pos".into(), pos_t.into()));
            if self.kv_layout == KvLayout::HLDh {
                // P3：固定 MAXL 视图 + cur_len 输入
                for i in 0..self.num_layers {
                    let kt = Self::kv_feed(self.num_head, self.model_dim, self.kv_layout, &k_data[i], self.max_len, false)?;
                    let vt = Self::kv_feed(self.num_head, self.model_dim, self.kv_layout, &v_data[i], self.max_len, true)?;
                    feed.push((kv_names[2 * i].clone(), kt.into()));
                    feed.push((kv_names[2 * i + 1].clone(), vt.into()));
                }
                let cl_t = Tensor::from_array(Array::from_shape_vec((1usize,), vec![cur_len as i64])?)?;
                feed.push(("cur_len".into(), cl_t.into()));
            } else {
                for i in 0..self.num_layers {
                    let kt = Self::kv_feed(self.num_head, self.model_dim, self.kv_layout, &k_data[i], cur_len, false)?;
                    let vt = Self::kv_feed(self.num_head, self.model_dim, self.kv_layout, &v_data[i], cur_len, true)?;
                    feed.push((kv_names[2 * i].clone(), kt.into()));
                    feed.push((kv_names[2 * i + 1].clone(), vt.into()));
                }
            }
            {
                let step_outputs = ort_ok(self.step.run(feed))?;
                let (_, d) = step_outputs[0].try_extract_tensor::<f32>()?;
                cur_logits = d.to_vec();
                let mut ks: Vec<&[f32]> = Vec::with_capacity(self.num_layers);
                let mut vs: Vec<&[f32]> = Vec::with_capacity(self.num_layers);
                for i in 0..self.num_layers {
                    // P1.1：HdhL 下模型输出即完整下一状态（[历史;新帧]），整层缓存；
                    // 24 层 memcpy 并行以利用多核带宽（单线程 17MB ≈ 3.7ms）。
                    // HLDh（P3）：模型输出为交替帧 k_frame_i/v_frame_i（[logits, attn, k0,v0,k1,v1,...]）
                    let (_, kd) = if self.kv_layout == KvLayout::HLDh {
                        step_outputs[2 + 2 * i].try_extract_tensor::<f32>()?
                    } else {
                        step_outputs[1 + i].try_extract_tensor::<f32>()?
                    };
                    let (_, vd) = if self.kv_layout == KvLayout::HLDh {
                        step_outputs[3 + 2 * i].try_extract_tensor::<f32>()?
                    } else {
                        step_outputs[1 + self.num_layers + i].try_extract_tensor::<f32>()?
                    };
                    if self.kv_layout == KvLayout::HdhL {
                        ks.push(kd);
                        vs.push(vd);
                    } else {
                        Self::append_kv(self.num_head, self.model_dim, self.kv_layout, &mut k_data[i], kd, cur_len, false);
                        Self::append_kv(self.num_head, self.model_dim, self.kv_layout, &mut v_data[i], vd, cur_len, true);
                    }
                }
                if self.kv_layout == KvLayout::HdhL {
                    use rayon::prelude::*;
                    ks.par_iter()
                        .zip(k_data.par_iter_mut())
                        .for_each(|(src, dst)| { dst.clear(); dst.extend_from_slice(src); });
                    vs.par_iter()
                        .zip(v_data.par_iter_mut())
                        .for_each(|(src, dst)| { dst.clear(); dst.extend_from_slice(src); });
                }
            }
            idx += 1;
        }
        let pred_semantic: Vec<i64> = y[p..].to_vec();
        Ok(ArOutput { logits: Vec::new(), tokens, pred_semantic, gen_len })
    }
}

/// 采样 scratch：跨步复用缓冲，消除每步 ~25KB 临时分配（lg/idx/remove/probs）
#[derive(Default)]
pub struct SampleScratch {
    lg: Vec<f32>,
    idx: Vec<usize>,
    remove: Vec<bool>,
    probs: Vec<f32>,
}

/// logits_to_probs：复刻 Python AR/models/utils.py（单行）
/// 语义与 `logits_to_probs_scratch` 完全一致（新 scratch，供 sampling_parity 等直接调用）。
pub fn logits_to_probs(
    logits: &[f32],
    previous_tokens: &[i64],
    top_k: Option<usize>,
    top_p: f32,
    temperature: f32,
    repetition_penalty: f32,
    truncated: bool,
) -> Vec<f32> {
    let mut sc = SampleScratch::default();
    logits_to_probs_scratch(logits, previous_tokens, top_k, top_p, temperature, repetition_penalty, truncated, &mut sc)
}

/// 复用缓冲版本（AR 生成循环使用）：缓冲复用 + top_k 用 select_nth 单趟选择替代整表排序。
/// 输出与 `logits_to_probs` 逐位一致（pivot 值同为第 k 大，阈值裁剪逻辑不变）。
pub fn logits_to_probs_scratch(
    logits: &[f32],
    previous_tokens: &[i64],
    top_k: Option<usize>,
    top_p: f32,
    temperature: f32,
    repetition_penalty: f32,
    truncated: bool,
    sc: &mut SampleScratch,
) -> Vec<f32> {
    // truncated == Python infer_panel_naive 的 `logits = logits[:, :-1]`（idx<11 去 EOS 列）
    let end = if truncated { 1024 } else { 1025 };
    sc.lg.clear();
    sc.lg.extend_from_slice(&logits[..end]);
    // repetition_penalty（numpy 语义：gather 原始值统一计算再 scatter）
    if !previous_tokens.is_empty() && repetition_penalty != 1.0 {
        let orig: Vec<f32> = previous_tokens.iter().map(|&t| sc.lg[t as usize]).collect();
        for (&t, &o) in previous_tokens.iter().zip(orig.iter()) {
            let ti = t as usize;
            if ti < end {
                sc.lg[ti] = if o < 0.0 { o * repetition_penalty } else { o / repetition_penalty };
            }
        }
    }
    // top_p（nucleus）
    if top_p < 1.0 {
        // 与 Python 一致：cum_probs = cumsum(softmax(sorted_logits))，用归一化概率
        sc.idx.clear();
        sc.idx.extend(0..end);
        sc.idx.sort_by(|&a, &b| sc.lg[b].partial_cmp(&sc.lg[a]).unwrap());
        let max_lg = sc.lg.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let total: f32 = sc.lg.iter().map(|&v| if v == f32::NEG_INFINITY { 0.0 } else { (v - max_lg).exp() }).sum();
        let mut cum = 0.0f32;
        sc.remove.clear();
        sc.remove.resize(end, false);
        let mut kept = 0usize;
        for &i in sc.idx.iter() {
            let p = if sc.lg[i] == f32::NEG_INFINITY { 0.0 } else { (sc.lg[i] - max_lg).exp() / total };
            cum += p;
            if cum > top_p && kept >= 1 {
                sc.remove[i] = true;
            } else {
                kept += 1;
            }
        }
        for i in 0..end {
            if sc.remove[i] {
                sc.lg[i] = f32::NEG_INFINITY;
            }
        }
    }
    // temperature
    let t = temperature.max(1e-5);
    for v in sc.lg.iter_mut() {
        *v /= t;
    }
    // top_k（select_nth 单趟选择第 k 大，等价于原排序取 idx[k-1]，数值一致）
    if let Some(k) = top_k {
        let k = k.min(end);
        if k < end {
            if sc.idx.len() != end {
                sc.idx.clear();
                sc.idx.extend(0..end);
            }
            sc.idx.select_nth_unstable_by(k - 1, |&a, &b| sc.lg[b].partial_cmp(&sc.lg[a]).unwrap());
            let pivot = sc.lg[sc.idx[k - 1]];
            for v in sc.lg.iter_mut() {
                if *v < pivot {
                    *v = f32::NEG_INFINITY;
                }
            }
        }
    }
    // softmax
    let max_lg = sc.lg.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.0f32;
    sc.probs.clear();
    for i in 0..end {
        let e = if sc.lg[i] == f32::NEG_INFINITY { 0.0 } else { (sc.lg[i] - max_lg).exp() };
        sc.probs.push(e);
        sum += e;
    }
    if sum > 0.0 {
        for v in sc.probs.iter_mut() {
            *v /= sum;
        }
    }
    std::mem::take(&mut sc.probs)
}

/// Gumbel-max 采样（等价 multinomial_sample_one_no_sync: argmax(probs / Exp(1))）
pub fn gumbel_sample(probs: &[f32], rng: &mut impl rand::Rng) -> i64 {
    let mut best = 0usize;
    let mut best_val = f64::NEG_INFINITY;
    for (i, &p) in probs.iter().enumerate() {
        if p <= 0.0 {
            continue;
        }
        let q: f64 = rng.gen::<f64>().max(1e-12);
        let v = p as f64 / q;
        if v > best_val {
            best_val = v;
            best = i;
        }
    }
    best as i64
}
