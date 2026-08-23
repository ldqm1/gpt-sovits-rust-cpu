//! M3: AR 自回归（ar_prompt.onnx / ar_step.onnx）
//! 采样契约（REFACTOR_VERIFICATION_PLAN.md §0.2）：logits_to_probs + Gumbel-max
use anyhow::Result;
use ndarray::Array;
use ort::ep::CPU;
use ort::session::{Session, SessionInputValue};
use ort::session::Session as _Session;
use ort::value::{Tensor, TensorRef};

fn ort_ok<T, R>(r: std::result::Result<T, ort::Error<R>>) -> anyhow::Result<T> {
    r.map_err(|_| anyhow::anyhow!("ort error"))
}

pub struct ArModel {
    prompt: Session,
    step: Session,
    pub num_layers: usize,
    pub num_head: usize,
    pub model_dim: usize,
    pub eos: i64,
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
        let prompt = load_session(prompt_path)?;
        let step = load_session(step_path)?;
        let num_layers = (step.inputs().len() - 2) / 2;
        Ok(Self { prompt, step, num_layers, num_head, model_dim, eos })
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

        // KV cache（外部维护）：每层一个连续缓冲，初始为 prompt 阶段输出（l 行），
        // 之后每步"增量追加"模型输出 KV 的最后一帧（模型输出 = [输入 KV; 新帧]，前缀与输入一致，
        // 由 ar_parity 逐位对拍保证），避免每步整层写回 O(cur_len) 拷贝。
        let mut k_data: Vec<Vec<f32>> = Vec::with_capacity(self.num_layers);
        let mut v_data: Vec<Vec<f32>> = Vec::with_capacity(self.num_layers);
        for i in 0..self.num_layers {
            let (_, kd) = outputs[1 + i].try_extract_tensor::<f32>()?;
            let mut kb = Vec::with_capacity(l * self.model_dim);
            kb.extend_from_slice(kd);
            k_data.push(kb);
            let (_, vd) = outputs[1 + self.num_layers + i].try_extract_tensor::<f32>()?;
            let mut vb = Vec::with_capacity(l * self.model_dim);
            vb.extend_from_slice(vd);
            v_data.push(vb);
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
        loop {
            // 1. 采样（与 Python infer_panel_naive 一致：idx<11 时去掉 EOS 列，禁止早停）
            let truncated = idx < 11;
            let probs = logits_to_probs_scratch(&cur_logits, &y, top_k, top_p, temperature, repetition_penalty, truncated, &mut sc);
            let token = gumbel_sample(&probs, rng);
            logits_all.push(cur_logits);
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
            for i in 0..self.num_layers {
                // 零拷贝借用 k/v cache（避免每步 clone 整层 KV）
                let kt = TensorRef::from_array_view(([1usize, cur_len, self.model_dim], &k_data[i][..]))?;
                let vt = TensorRef::from_array_view(([1usize, cur_len, self.model_dim], &v_data[i][..]))?;
                feed.push((kv_names[2 * i].clone(), kt.into()));
                feed.push((kv_names[2 * i + 1].clone(), vt.into()));
            }
            {
                let step_outputs = ort_ok(self.step.run(feed))?;
                let (_, d) = step_outputs[0].try_extract_tensor::<f32>()?;
                cur_logits = d.to_vec();
                for i in 0..self.num_layers {
                    // 增量追加：仅取模型输出 KV 的最后一帧（新 token 的 K/V）
                    let (_, kd) = step_outputs[1 + i].try_extract_tensor::<f32>()?;
                    k_data[i].extend_from_slice(&kd[kd.len() - self.model_dim..]);
                    let (_, vd) = step_outputs[1 + self.num_layers + i].try_extract_tensor::<f32>()?;
                    v_data[i].extend_from_slice(&vd[vd.len() - self.model_dim..]);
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
        // KV cache（外部维护）：每层一个连续缓冲，初始为 prompt 阶段输出（l 行），
        // 之后每步"增量追加"模型输出 KV 的最后一帧（模型输出 = [输入 KV; 新帧]，前缀与输入一致，
        // 由 ar_parity 逐位对拍保证），避免每步整层写回 O(cur_len) 拷贝。
        let mut k_data: Vec<Vec<f32>> = Vec::with_capacity(self.num_layers);
        let mut v_data: Vec<Vec<f32>> = Vec::with_capacity(self.num_layers);
        for i in 0..self.num_layers {
            let (_, kd) = outputs[1 + i].try_extract_tensor::<f32>()?;
            let mut kb = Vec::with_capacity(l * self.model_dim);
            kb.extend_from_slice(kd);
            k_data.push(kb);
            let (_, vd) = outputs[1 + self.num_layers + i].try_extract_tensor::<f32>()?;
            let mut vb = Vec::with_capacity(l * self.model_dim);
            vb.extend_from_slice(vd);
            v_data.push(vb);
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
        loop {
            let truncated = idx < 11;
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
            for i in 0..self.num_layers {
                let kt = TensorRef::from_array_view(([1usize, cur_len, self.model_dim], &k_data[i][..]))?;
                let vt = TensorRef::from_array_view(([1usize, cur_len, self.model_dim], &v_data[i][..]))?;
                feed.push((kv_names[2 * i].clone(), kt.into()));
                feed.push((kv_names[2 * i + 1].clone(), vt.into()));
            }
            {
                let step_outputs = ort_ok(self.step.run(feed))?;
                let (_, d) = step_outputs[0].try_extract_tensor::<f32>()?;
                cur_logits = d.to_vec();
                for i in 0..self.num_layers {
                    // 增量追加：仅取模型输出 KV 的最后一帧（新 token 的 K/V）
                    let (_, kd) = step_outputs[1 + i].try_extract_tensor::<f32>()?;
                    k_data[i].extend_from_slice(&kd[kd.len() - self.model_dim..]);
                    let (_, vd) = step_outputs[1 + self.num_layers + i].try_extract_tensor::<f32>()?;
                    v_data[i].extend_from_slice(&vd[vd.len() - self.model_dim..]);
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
