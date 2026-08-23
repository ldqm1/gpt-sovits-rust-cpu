//! AR per-token profiler（临时诊断）：把 ~31ms/token 拆开
//!   1) Rust 侧：采样 / feed 构建 / step.run(ORT) / KV append 各占多少
//!   2) ORT 算子级：用 RunOptions profiling 抓 step.run 内部算子时间线，按算子类型聚合
//!   3) 内存带宽参照：顺序读（机器峰值）用于判断 KV 相关算子的带宽占用
use std::hint::black_box;
use std::time::Instant;

use gpt_sovits_rs::ar::{SampleScratch, gumbel_sample, logits_to_probs_scratch};
use gpt_sovits_rs::npz::load_npz;
use ndarray::Array;
use ort::session::{Session, SessionInputValue};
use ort::value::{Tensor, TensorRef};

fn load_session(path: &str) -> anyhow::Result<Session> {
    let b = ort::session::Session::builder().map_err(|_| anyhow::anyhow!("builder"))?;
    let threads = std::env::var("AR_THREADS").unwrap_or("6".to_string());
    let b = b.with_config_entry("session.intra_op.num_threads", &threads).map_err(|_| anyhow::anyhow!("cfg"))?;
    let mut b = b.with_execution_providers([ort::ep::CPU::default().build()]).map_err(|_| anyhow::anyhow!("ep"))?;
    b.commit_from_file(path).map_err(|_| anyhow::anyhow!("commit"))
}

/// 带 profiling 的 step session（session 级 profiling，api-19 可用；P3 需注册 FusedAttn）
fn load_step_session_profiled(path: &str) -> anyhow::Result<Session> {
    let b = ort::session::Session::builder().map_err(|_| anyhow::anyhow!("builder"))?;
    let threads = std::env::var("AR_THREADS").unwrap_or("6".to_string());
    let b = b.with_config_entry("session.intra_op.num_threads", &threads).map_err(|_| anyhow::anyhow!("cfg"))?;
    let b = if std::env::var("AR_MODEL_P3").map(|v| v == "1").unwrap_or(false) || path.contains("_p3") {
        b.with_operators(
            ort::operator::OperatorDomain::new("gpt_sovits.fused").unwrap()
                .add(gpt_sovits_rs::fused_attn::FusedAttnOp).unwrap(),
        ).map_err(|_| anyhow::anyhow!("op"))?
    } else { b };
    let b = b.with_profiling("ar_prof").map_err(|_| anyhow::anyhow!("prof"))?;
    let mut b = b.with_execution_providers([ort::ep::CPU::default().build()]).map_err(|_| anyhow::anyhow!("ep"))?;
    b.commit_from_file(path).map_err(|_| anyhow::anyhow!("commit"))
}

#[test]
fn ar_prof() -> anyhow::Result<()> {
    // ---------- 输入（与 ar_parity 一致） ----------
    let snap = "testcases/zh_case1/snapshots".to_string();
    let c1 = load_npz(&format!("{snap}/C1_phones.npz")).unwrap();
    let ref_ = load_npz(&format!("{snap}/REF_side.npz")).unwrap();
    let phones: Vec<i64> = c1["prompt_phones_id"].as_i64().iter().chain(c1["text_phones_id"].as_i64().iter()).copied().collect();
    let bert_p = c1["prompt_bert"].as_f32();
    let bert_t = c1["text_bert"].as_f32();
    let n = c1["prompt_phones_id"].as_i64().len();
    let m = c1["text_phones_id"].as_i64().len();
    let mut bert = vec![0.0f32; 1024 * (n + m)];
    for c in 0..n { for r in 0..1024 { bert[r * (n + m) + c] = bert_p[r * n + c]; } }
    for c in 0..m { for r in 0..1024 { bert[r * (n + m) + n + c] = bert_t[r * m + c]; } }
    let prompts: Vec<i64> = ref_["prompt_semantic"].as_i64();
    let p = prompts.len();
    let l = phones.len() + p;
    let mask = gpt_sovits_rs::ar::ArModel::build_mask(phones.len(), p, 16);

    let step_file = if std::env::var("AR_MODEL_P3").map(|v| v == "1").unwrap_or(false) {
        "models/onnx/ar_step_p3.onnx"
    } else if std::env::var("AR_MODEL_NKV").map(|v| v == "1").unwrap_or(false) {
        "models/onnx/ar_step_nkv.onnx"
    } else {
        "models/onnx/ar_step.onnx"
    };
    let mut prompt_s = load_session("models/onnx/ar_prompt.onnx")?;
    let mut step_s = load_step_session_profiled(step_file)?;
    let p3 = std::env::var("AR_MODEL_P3").map(|v| v == "1").unwrap_or(false) || step_file.contains("_p3");
    let num_layers = if p3 { (step_s.inputs().len() - 3) / 2 } else { (step_s.inputs().len() - 2) / 2 };
    let model_dim = 512usize;
    let kv_layout = if p3 {
        gpt_sovits_rs::ar::KvLayout::HLDh
    } else if std::env::var("AR_MODEL_NKV").map(|v| v == "1").unwrap_or(false) {
        gpt_sovits_rs::ar::KvLayout::HdhL
    } else {
        gpt_sovits_rs::ar::KvLayout::Ldh
    };
    let max_len = 2048usize;
    println!("num_layers={num_layers} l={l} p={p}");

    // prompt 阶段：初始 KV
    let phones_t = TensorRef::from_array_view(([1usize, phones.len()], &phones[..]))?;
    let bert_t = TensorRef::from_array_view(([1usize, 1024, phones.len()], &bert[..]))?;
    let prompts_t = TensorRef::from_array_view(([1usize, p], &prompts[..]))?;
    let mask_t = TensorRef::from_array_view(([1usize, 16, l, l], &mask[..]))?;
    let outputs = prompt_s.run(ort::inputs!["phones" => phones_t, "bert" => bert_t, "prompts" => prompts_t, "attn_mask" => mask_t])?;
    let mut k_data: Vec<Vec<f32>> = Vec::with_capacity(num_layers);
    let mut v_data: Vec<Vec<f32>> = Vec::with_capacity(num_layers);
    for i in 0..num_layers {
        let (_, kd) = outputs[1 + i].try_extract_tensor::<f32>()?;
        let (_, vd) = outputs[1 + num_layers + i].try_extract_tensor::<f32>()?;
        let (k, v) = gpt_sovits_rs::ar::ArModel::init_kv(16, model_dim, kv_layout, kd, vd, max_len);
        k_data.push(k);
        v_data.push(v);
    }
    let mut cur_logits: Vec<f32> = { let (_, d) = outputs[0].try_extract_tensor::<f32>()?; d.to_vec() };
    let mut y: Vec<i64> = prompts.clone();

    // session 级 profiling 已随 builder 启用（with_profiling），直接普通 run
    let kv_names: Vec<String> = (0..num_layers).flat_map(|i| [format!("in_k_{i}"), format!("in_v_{i}")]).collect();
    let mut sc = SampleScratch::default();

    const WARMUP: usize = 2;
    const STEPS: usize = 40;
    let mut idx: i64 = 0;
    let mut token: i64 = 1;
    // 阶段1：带 session profiling 跑（算子占比用；kernel 计时有开销）
    for step in 0..WARMUP + STEPS {
        let cur_len = l + idx as usize;
        let t0 = Instant::now();
        let truncated = idx < 11;
        let probs = logits_to_probs_scratch(&cur_logits, &y, Some(1), 1.0, 1.0, 1.35, truncated, &mut sc);
        token = gumbel_sample(&probs, &mut rand::thread_rng());
        let t1 = Instant::now();
        let token_t = Tensor::from_array(Array::from_shape_vec((1usize, 1), vec![token])?)?;
        let pos_t = Tensor::from_array(Array::from_shape_vec((1usize,), vec![p as i64 + idx])?)?;
        let mut feed: Vec<(String, SessionInputValue)> = Vec::with_capacity(2 + 2 * num_layers);
        feed.push(("token".into(), token_t.into()));
        feed.push(("pos".into(), pos_t.into()));
        if kv_layout == gpt_sovits_rs::ar::KvLayout::HLDh {
            for i in 0..num_layers {
                let kt = gpt_sovits_rs::ar::ArModel::kv_feed(16, model_dim, kv_layout, &k_data[i], max_len, false)?;
                let vt = gpt_sovits_rs::ar::ArModel::kv_feed(16, model_dim, kv_layout, &v_data[i], max_len, true)?;
                feed.push((kv_names[2 * i].clone(), kt.into()));
                feed.push((kv_names[2 * i + 1].clone(), vt.into()));
            }
            let cl_t = Tensor::from_array(Array::from_shape_vec((1usize,), vec![cur_len as i64])?)?;
            feed.push(("cur_len".into(), cl_t.into()));
        } else {
            for i in 0..num_layers {
                let kt = gpt_sovits_rs::ar::ArModel::kv_feed(16, model_dim, kv_layout, &k_data[i], cur_len, false)?;
                let vt = gpt_sovits_rs::ar::ArModel::kv_feed(16, model_dim, kv_layout, &v_data[i], cur_len, true)?;
                feed.push((kv_names[2 * i].clone(), kt.into()));
                feed.push((kv_names[2 * i + 1].clone(), vt.into()));
            }
        }
        let t2 = Instant::now();
        let step_outputs = step_s.run(feed)?;
        let t3 = Instant::now();
        let (_, d) = step_outputs[0].try_extract_tensor::<f32>()?;
        cur_logits = d.to_vec();
        for i in 0..num_layers {
            let (_, kd) = if kv_layout == gpt_sovits_rs::ar::KvLayout::HLDh {
                step_outputs[2 + 2 * i].try_extract_tensor::<f32>()?
            } else {
                step_outputs[1 + i].try_extract_tensor::<f32>()?
            };
            gpt_sovits_rs::ar::ArModel::append_kv(16, model_dim, kv_layout, &mut k_data[i], kd, cur_len, false);
            let (_, vd) = if kv_layout == gpt_sovits_rs::ar::KvLayout::HLDh {
                step_outputs[3 + 2 * i].try_extract_tensor::<f32>()?
            } else {
                step_outputs[1 + num_layers + i].try_extract_tensor::<f32>()?
            };
            gpt_sovits_rs::ar::ArModel::append_kv(16, model_dim, kv_layout, &mut v_data[i], vd, cur_len, true);
        }
        let t4 = Instant::now();
        y.push(token);
        idx += 1;
    }
    // 结束 profiling，落盘算子时间线
    let prof_file = step_s.end_profiling()?;
    println!("prof file: {prof_file}");
    // 阶段2：不带 profiling 再跑 20 步取真实 per-token 拆解
    const STEPS2: usize = 20;
    let mut s2 = [0.0f64; 4];
    for _ in 0..STEPS2 {
        let cur_len = l + idx as usize;
        let t0 = Instant::now();
        let truncated = idx < 11;
        let probs = logits_to_probs_scratch(&cur_logits, &y, Some(1), 1.0, 1.0, 1.35, truncated, &mut sc);
        token = gumbel_sample(&probs, &mut rand::thread_rng());
        let t1 = Instant::now();
        let token_t = Tensor::from_array(Array::from_shape_vec((1usize, 1), vec![token])?)?;
        let pos_t = Tensor::from_array(Array::from_shape_vec((1usize,), vec![p as i64 + idx])?)?;
        let mut feed: Vec<(String, SessionInputValue)> = Vec::with_capacity(2 + 2 * num_layers);
        feed.push(("token".into(), token_t.into()));
        feed.push(("pos".into(), pos_t.into()));
        if kv_layout == gpt_sovits_rs::ar::KvLayout::HLDh {
            for i in 0..num_layers {
                let kt = gpt_sovits_rs::ar::ArModel::kv_feed(16, model_dim, kv_layout, &k_data[i], max_len, false)?;
                let vt = gpt_sovits_rs::ar::ArModel::kv_feed(16, model_dim, kv_layout, &v_data[i], max_len, true)?;
                feed.push((kv_names[2 * i].clone(), kt.into()));
                feed.push((kv_names[2 * i + 1].clone(), vt.into()));
            }
            let cl_t = Tensor::from_array(Array::from_shape_vec((1usize,), vec![cur_len as i64])?)?;
            feed.push(("cur_len".into(), cl_t.into()));
        } else {
            for i in 0..num_layers {
                let kt = gpt_sovits_rs::ar::ArModel::kv_feed(16, model_dim, kv_layout, &k_data[i], cur_len, false)?;
                let vt = gpt_sovits_rs::ar::ArModel::kv_feed(16, model_dim, kv_layout, &v_data[i], cur_len, true)?;
                feed.push((kv_names[2 * i].clone(), kt.into()));
                feed.push((kv_names[2 * i + 1].clone(), vt.into()));
            }
        }
        let t2 = Instant::now();
        let step_outputs = step_s.run(feed)?;
        let t3 = Instant::now();
        let (_, d) = step_outputs[0].try_extract_tensor::<f32>()?;
        cur_logits = d.to_vec();
        for i in 0..num_layers {
            let (_, kd) = if kv_layout == gpt_sovits_rs::ar::KvLayout::HLDh {
                step_outputs[2 + 2 * i].try_extract_tensor::<f32>()?
            } else {
                step_outputs[1 + i].try_extract_tensor::<f32>()?
            };
            gpt_sovits_rs::ar::ArModel::append_kv(16, model_dim, kv_layout, &mut k_data[i], kd, cur_len, false);
            let (_, vd) = if kv_layout == gpt_sovits_rs::ar::KvLayout::HLDh {
                step_outputs[3 + 2 * i].try_extract_tensor::<f32>()?
            } else {
                step_outputs[1 + num_layers + i].try_extract_tensor::<f32>()?
            };
            gpt_sovits_rs::ar::ArModel::append_kv(16, model_dim, kv_layout, &mut v_data[i], vd, cur_len, true);
        }
        let t4 = Instant::now();
        y.push(token);
        idx += 1;
        s2[0] += (t1 - t0).as_secs_f64() * 1000.0;
        s2[1] += (t2 - t1).as_secs_f64() * 1000.0;
        s2[2] += (t3 - t2).as_secs_f64() * 1000.0;
        s2[3] += (t4 - t3).as_secs_f64() * 1000.0;
    }
    let n2 = STEPS2 as f64;
    println!("== per-token 拆解（无 profiler，{} 步真实均值 ms/token，cur_len≈{}） ==", STEPS2, (l as i64) + idx - (STEPS2 / 2) as i64);
    println!("sampling       : {:7.3} ms", s2[0] / n2);
    println!("feed build     : {:7.3} ms", s2[1] / n2);
    println!("step.run (ORT) : {:7.3} ms", s2[2] / n2);
    println!("KV append      : {:7.3} ms", s2[3] / n2);
    println!("total          : {:7.3} ms", s2.iter().sum::<f64>() / n2);

    // ---------- 机器内存带宽参照（顺序读，峰值） ----------
    {
        let buf: Vec<f32> = vec![1.0f32; 8 * 1024 * 1024]; // 32MB
        let t0 = Instant::now();
        let mut acc = 0.0f32;
        for _ in 0..20 {
            for &x in buf.iter() { acc += x; }
        }
        black_box(acc);
        let dt = t0.elapsed().as_secs_f64();
        println!("== 带宽参照：顺序读 32MB×20 ≈ {:.1} GB/s ==", 32.0e6 * 20.0 / dt / 1e9);
    }

    // ---------- ORT 算子时间线（_kernel_time 事件，args.op_name 为 op_type） ----------
    let raw = std::fs::read_to_string(&prof_file)?;
    let v: serde_json::Value = serde_json::from_str(&raw)?;
    let arr = v.as_array().ok_or_else(|| anyhow::anyhow!("prof not array"))?;
    use std::collections::HashMap;
    let mut by_op: HashMap<String, f64> = HashMap::new();
    let mut by_cnt: HashMap<String, usize> = HashMap::new();
    let mut total_us = 0.0f64;
    // MatMul 明细：node 序号 -> us（供 Python 图分析分类 FFN/attention）
    let mut mm_us: Vec<(usize, f64)> = Vec::new();
    for e in arr {
        if e.get("cat").and_then(|c| c.as_str()) != Some("Node") { continue; }
        let name = e.get("name").and_then(|x| x.as_str()).unwrap_or("");
        if !name.ends_with("_kernel_time") { continue; }
        let du = e.get("dur").and_then(|x| x.as_f64()).unwrap_or(0.0);
        let args = e.get("args").cloned().unwrap_or(serde_json::Value::Null);
        let op = args.get("op_name").and_then(|x| x.as_str()).unwrap_or("?").to_string();
        total_us += du;
        *by_op.entry(op.clone()).or_insert(0.0) += du;
        *by_cnt.entry(op.clone()).or_insert(0) += 1;
        if op == "MatMul" {
            let node_name = name.trim_end_matches("_kernel_time").trim_start_matches('/');
            if let Some(idx) = node_name.rsplit('_').next().and_then(|s| s.parse::<usize>().ok()) {
                mm_us.push((idx, du));
            }
        }
    }
    let mut ops: Vec<(String, f64, usize)> = by_op.into_iter().map(|(k, v)| { let c = by_cnt[&k]; (k, v, c) }).collect();
    ops.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
    println!("== ORT 算子聚合（{} 步 kernel 总 dur {:.1} ms） ==", WARMUP + STEPS, total_us / 1000.0);
    for (op, us, cnt) in ops.iter().take(20) {
        println!("{op:22} cnt={cnt:4} 总={us:9.0}us 每token={:7.3}ms 占比={:5.1}%",
            us / (STEPS as f64) / 1000.0, 100.0 * us / total_us);
    }
    // MatMul 明细落盘：index,us_us（供 Python 按图结构分类 FFN/attention）
    let mut mm_sorted = mm_us.clone();
    mm_sorted.sort_by(|a, b| a.0.cmp(&b.0));
    let mut mm_out = String::from("# matmul_index,us_per_step\n");
    for (i, us) in mm_sorted.iter() {
        mm_out.push_str(&format!("{i},{:.1}\n", us / (STEPS as f64)));
    }
    std::fs::write("ar_prof_matmul.csv", mm_out)?;
    println!("MatMul 明细写入 ar_prof_matmul.csv（{} 个）", mm_sorted.len());
    Ok(())
}
