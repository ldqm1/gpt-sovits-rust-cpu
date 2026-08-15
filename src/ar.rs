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
    let ar_threads: String = std::env::var("AR_THREADS").unwrap_or("1".to_string());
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
        let mut base = vec![false; l * l];
        for r in 0..n {
            for c in n..l {
                base[r * l + c] = true;
            }
        }
        for i in 0..p {
            for j in (i + 1)..p {
                base[(n + i) * l + (n + j)] = true;
            }
        }
        let mut out = vec![false; heads * l * l];
        for h in 0..heads {
            out[h * l * l..(h + 1) * l * l].copy_from_slice(&base);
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
        let phones_t = Tensor::from_array(Array::from_shape_vec((1usize, n), phones.to_vec())?)?;
        let bert_t = Tensor::from_array(Array::from_shape_vec((1usize, 1024, n), bert.to_vec())?)?;
        let prompts_t = Tensor::from_array(Array::from_shape_vec((1usize, p), prompts.to_vec())?)?;
        let mask_t = Tensor::from_array(Array::from_shape_vec(
            (1usize, self.num_head, l, l),
            mask.to_vec(),
        )?)?;

        let outputs = ort_ok(self.prompt.run(ort::inputs![
            "phones" => phones_t,
            "bert" => bert_t,
            "prompts" => prompts_t,
            "attn_mask" => mask_t,
        ]))?;

        let mut logits_all: Vec<Vec<f32>> = Vec::new();
        let mut tokens: Vec<i64> = Vec::new();
        let mut y: Vec<i64> = prompts.to_vec();

        let mut k_data: Vec<Vec<f32>> = Vec::new();
        let mut v_data: Vec<Vec<f32>> = Vec::new();
        for i in 0..self.num_layers {
            let (_, kd) = outputs[1 + i].try_extract_tensor::<f32>()?;
            k_data.push(kd.to_vec());
            let (_, vd) = outputs[1 + self.num_layers + i].try_extract_tensor::<f32>()?;
            v_data.push(vd.to_vec());
        }

        let mut gen_len = 0usize;
        let mut stop = false;
        let mut idx: i64 = 0;
        let mut cur_logits: Vec<f32> = {
            let (_, d) = outputs[0].try_extract_tensor::<f32>()?;
            d.to_vec()
        };
        loop {
            // 1. 采样（与 Python infer_panel_naive 一致：idx<11 时去掉 EOS 列，禁止早停）
            let truncated = idx < 11;
            let probs = logits_to_probs(&cur_logits, &y, top_k, top_p, temperature, repetition_penalty, truncated);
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
                feed.push((format!("in_k_{i}"), kt.into()));
                feed.push((format!("in_v_{i}"), vt.into()));
            }
            {
                let step_outputs = ort_ok(self.step.run(feed))?;
                let (_, d) = step_outputs[0].try_extract_tensor::<f32>()?;
                cur_logits = d.to_vec();
                k_data.clear();
                v_data.clear();
                for i in 0..self.num_layers {
                    let (_, kd) = step_outputs[1 + i].try_extract_tensor::<f32>()?;
                    k_data.push(kd.to_vec());
                    let (_, vd) = step_outputs[1 + self.num_layers + i].try_extract_tensor::<f32>()?;
                    v_data.push(vd.to_vec());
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
        let phones_t = Tensor::from_array(Array::from_shape_vec((1usize, n), phones.to_vec())?)?;
        let bert_t = Tensor::from_array(Array::from_shape_vec((1usize, 1024, n), bert.to_vec())?)?;
        let prompts_t = Tensor::from_array(Array::from_shape_vec((1usize, p), prompts.to_vec())?)?;
        let mask_t = Tensor::from_array(Array::from_shape_vec(
            (1usize, self.num_head, l, l),
            mask.to_vec(),
        )?)?;
        let outputs = ort_ok(self.prompt.run(ort::inputs![
            "phones" => phones_t,
            "bert" => bert_t,
            "prompts" => prompts_t,
            "attn_mask" => mask_t,
        ]))?;
        let mut tokens: Vec<i64> = Vec::new();
        let mut y: Vec<i64> = prompts.to_vec();
        let mut k_data: Vec<Vec<f32>> = Vec::new();
        let mut v_data: Vec<Vec<f32>> = Vec::new();
        for i in 0..self.num_layers {
            let (_, kd) = outputs[1 + i].try_extract_tensor::<f32>()?;
            k_data.push(kd.to_vec());
            let (_, vd) = outputs[1 + self.num_layers + i].try_extract_tensor::<f32>()?;
            v_data.push(vd.to_vec());
        }
        let mut gen_len = 0usize;
        let mut stop = false;
        let mut idx: i64 = 0;
        let mut cur_logits: Vec<f32> = {
            let (_, d) = outputs[0].try_extract_tensor::<f32>()?;
            d.to_vec()
        };
        let mut chunk_buf: Vec<i64> = Vec::new();
        loop {
            let truncated = idx < 11;
            let probs = logits_to_probs(&cur_logits, &y, top_k, top_p, temperature, repetition_penalty, truncated);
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
                feed.push((format!("in_k_{i}"), kt.into()));
                feed.push((format!("in_v_{i}"), vt.into()));
            }
            {
                let step_outputs = ort_ok(self.step.run(feed))?;
                let (_, d) = step_outputs[0].try_extract_tensor::<f32>()?;
                cur_logits = d.to_vec();
                k_data.clear();
                v_data.clear();
                for i in 0..self.num_layers {
                    let (_, kd) = step_outputs[1 + i].try_extract_tensor::<f32>()?;
                    k_data.push(kd.to_vec());
                    let (_, vd) = step_outputs[1 + self.num_layers + i].try_extract_tensor::<f32>()?;
                    v_data.push(vd.to_vec());
                }
            }
            idx += 1;
        }
        let pred_semantic: Vec<i64> = y[p..].to_vec();
        Ok(ArOutput { logits: Vec::new(), tokens, pred_semantic, gen_len })
    }
}

/// logits_to_probs：复刻 Python AR/models/utils.py（单行）
pub fn logits_to_probs(
    logits: &[f32],
    previous_tokens: &[i64],
    top_k: Option<usize>,
    top_p: f32,
    temperature: f32,
    repetition_penalty: f32,
    truncated: bool,
) -> Vec<f32> {
    // truncated == Python infer_panel_naive 的 `logits = logits[:, :-1]`（idx<11 去 EOS 列）
    let end = if truncated { 1024 } else { 1025 };
    let mut lg: Vec<f32> = logits[..end].to_vec();
    // repetition_penalty（numpy 语义：gather 原始值统一计算再 scatter）
    if !previous_tokens.is_empty() && repetition_penalty != 1.0 {
        let orig: Vec<f32> = previous_tokens.iter().map(|&t| lg[t as usize]).collect();
        for (&t, &o) in previous_tokens.iter().zip(orig.iter()) {
            let ti = t as usize;
            if ti < end {
                lg[ti] = if o < 0.0 { o * repetition_penalty } else { o / repetition_penalty };
            }
        }
    }
    // top_p（nucleus）
    if top_p < 1.0 {
        // 与 Python 一致：cum_probs = cumsum(softmax(sorted_logits))，用归一化概率
        let mut idx: Vec<usize> = (0..end).collect();
        idx.sort_by(|&a, &b| lg[b].partial_cmp(&lg[a]).unwrap());
        let max_lg = lg.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let total: f32 = lg.iter().map(|&v| if v == f32::NEG_INFINITY { 0.0 } else { (v - max_lg).exp() }).sum();
        let mut cum = 0.0f32;
        let mut remove = vec![false; end];
        let mut kept = 0usize;
        for &i in idx.iter() {
            let p = if lg[i] == f32::NEG_INFINITY { 0.0 } else { (lg[i] - max_lg).exp() / total };
            cum += p;
            if cum > top_p && kept >= 1 {
                remove[i] = true;
            } else {
                kept += 1;
            }
        }
        for i in 0..end {
            if remove[i] {
                lg[i] = f32::NEG_INFINITY;
            }
        }
    }
    // temperature
    let t = temperature.max(1e-5);
    for v in lg.iter_mut() {
        *v /= t;
    }
    // top_k
    if let Some(k) = top_k {
        let k = k.min(end);
        if k < end {
            let mut idx: Vec<usize> = (0..end).collect();
            idx.sort_by(|&a, &b| lg[b].partial_cmp(&lg[a]).unwrap());
            let pivot = lg[idx[k - 1]];
            for v in lg.iter_mut() {
                if *v < pivot {
                    *v = f32::NEG_INFINITY;
                }
            }
        }
    }
    // softmax
    let max_lg = lg.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.0f32;
    let mut probs = vec![0.0f32; end];
    for i in 0..end {
        let e = if lg[i] == f32::NEG_INFINITY { 0.0 } else { (lg[i] - max_lg).exp() };
        probs[i] = e;
        sum += e;
    }
    if sum > 0.0 {
        for v in probs.iter_mut() {
            *v /= sum;
        }
    }
    probs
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
