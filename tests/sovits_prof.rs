//! P5.1 SoVITS 彻底拆开（只剖析不改代码）：
//!   1) 整体 decode 墙钟（含输入构造）
//!   2) ORT session profiling 抓算子时间线，按 op_type 聚合
//!   3) 按阶段分类：enc(text encoder) / flow / dec(conv decoder) / plumbing(shape 算子)
//!   4) 统计"shape/plumbing 算子"总占比 → 验证 P5.4 假设
//!
//! 运行：set ORT_DYLIB_PATH=...&& cargo test --release --test sovits_prof -- --nocapture

use std::time::Instant;

use gpt_sovits_rs::npz::load_npz;
use ndarray::Array;
use ort::session::Session;
use ort::value::Tensor;

fn load_session_profiled(path: &str, threads: &str) -> anyhow::Result<Session> {
    let b = ort::session::Session::builder().map_err(|_| anyhow::anyhow!("builder"))?;
    let b = b.with_config_entry("session.intra_op.num_threads", threads).map_err(|_| anyhow::anyhow!("cfg"))?;
    let b = b.with_profiling("sovits_prof").map_err(|_| anyhow::anyhow!("prof"))?;
    let mut b = b.with_execution_providers([ort::ep::CPU::default().build()]).map_err(|_| anyhow::anyhow!("ep"))?;
    b.commit_from_file(path).map_err(|_| anyhow::anyhow!("commit"))
}

fn build_input_feed<'a>(has_sv: bool, codes: &'a [i64], text: &'a [i64], refer: &'a [f32], sv_emb: &'a [f32], noise: &'a [f32], n: usize, t: usize, frames: usize) -> anyhow::Result<Vec<(String, ort::session::SessionInputValue<'a>)>> {
    let codes_t = Tensor::from_array(Array::from_shape_vec((1usize, 1, codes.len()), codes.to_vec())?)?;
    let text_t = Tensor::from_array(Array::from_shape_vec((1usize, n), text.to_vec())?)?;
    let refer_t = Tensor::from_array(Array::from_shape_vec((1usize, 1025, t), refer.to_vec())?)?;
    let sv_t = Tensor::from_array(Array::from_shape_vec((1usize, 20480), sv_emb.to_vec())?)?;
    let noise_t = Tensor::from_array(Array::from_shape_vec((1usize, 192, frames), noise.to_vec())?)?;
    let mut feed: Vec<(String, ort::session::SessionInputValue)> = vec![
        ("codes".into(), codes_t.into()),
        ("text".into(), text_t.into()),
        ("refer".into(), refer_t.into()),
    ];
    if has_sv { feed.push(("sv_emb".into(), sv_t.into())); }
    feed.push(("noise".into(), noise_t.into()));
    Ok(feed)
}

#[test]
fn sovits_prof() -> anyhow::Result<()> {
    println!("== 环境 ==");
    println!("SOVITS_THREADS={:?}", std::env::var("SOVITS_THREADS"));

    // ---------- 输入（与 sovits_parity / bench 一致） ----------
    let snap = "testcases/zh_case1/snapshots".to_string();
    let c1 = load_npz(&format!("{snap}/C1_phones.npz")).unwrap();
    let c2 = load_npz(&format!("{snap}/C2_semantic.npz")).unwrap();
    let ref_ = load_npz(&format!("{snap}/REF_side.npz")).unwrap();
    let sov = load_npz(&format!("{snap}/SOVITS.npz")).unwrap();
    let codes: Vec<i64> = c2["pred_semantic"].as_i64();
    let text: Vec<i64> = c1["text_phones_id"].as_i64();
    let refer: Vec<f32> = ref_["refer_spec"].as_f32();
    let sv_emb: Vec<f32> = ref_["sv_emb"].as_f32();
    let m_p = sov["m_p"].as_f32();
    let logs_p = sov["logs_p"].as_f32();
    let z_p = sov["z_p"].as_f32();
    let noise: Vec<f32> = z_p.iter().zip(m_p.iter()).zip(logs_p.iter()).map(|((z, m), l)| (z - m) / (l.exp() * 0.5)).collect();
    let l = codes.len();
    let n = text.len();
    let t = refer.len() / 1025;
    let frames = 2 * l;
    println!("codes={l} text={n} refer={t} frames={frames}");

    // ---------- 线程矩阵扫描（SOVITS_PROF_SCAN=1 时，进程内逐个线程配置计时） ----------
    if std::env::var("SOVITS_PROF_SCAN").map(|v| v == "1").unwrap_or(false) {
        println!("== SOVITS_THREADS 扫描（每次新建 session，min/med/max ×5） ==");
        for th in ["1", "2", "4", "6", "8", "12", "16"] {
            let mut session = load_session_profiled("models/onnx/sovits_decode.onnx", th)?;
            let has_sv = session.inputs().iter().any(|i| i.name() == "sv_emb");
            let feed0 = build_input_feed(has_sv, &codes, &text, &refer, &sv_emb, &noise, n, t, frames)?;
            let _ = session.run(feed0)?; // warmup（含图优化）
            let mut times = Vec::new();
            for _ in 0..5 {
                let feed = build_input_feed(has_sv, &codes, &text, &refer, &sv_emb, &noise, n, t, frames)?;
                let t0 = Instant::now();
                let out = session.run(feed)?;
                times.push(t0.elapsed().as_secs_f64() * 1000.0);
                let (_s, data) = out[0].try_extract_tensor::<f32>()?;
                std::hint::black_box(data.len());
            }
            times.sort_by(|a, b| a.partial_cmp(b).unwrap());
            println!("  SOVITS_THREADS={th:>2}: min={:7.1}  med={:7.1}  max={:7.1} ms", times[0], times[2], times[4]);
        }
        println!("== SCAN DONE ==");
        return Ok(());
    }

    // ---------- 整体 decode 墙钟（含输入构造，与生产 decode() 一致） ----------
    let threads = std::env::var("SOVITS_THREADS").unwrap_or("8".to_string());
    let mut session = load_session_profiled("models/onnx/sovits_decode.onnx", &threads)?;
    let has_sv = session.inputs().iter().any(|i| i.name() == "sv_emb");

    // 预热（含首跑图优化/懒加载）
    let feed0 = build_input_feed(has_sv, &codes, &text, &refer, &sv_emb, &noise, n, t, frames)?;
    let _ = session.run(feed0)?;

    // 计时跑（profiling 开）
    const RUNS: usize = 5;
    let mut times = Vec::new();
    for _ in 0..RUNS {
        let feed = build_input_feed(has_sv, &codes, &text, &refer, &sv_emb, &noise, n, t, frames)?;
        let t0 = Instant::now();
        let out = session.run(feed)?;
        times.push(t0.elapsed().as_secs_f64() * 1000.0);
        let (_s, data) = out[0].try_extract_tensor::<f32>()?;
        std::hint::black_box(data.len());
    }
    times.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let med = times[RUNS / 2];
    println!("== SoVITS decode 墙钟（{RUNS} 次, min/med/max） ==");
    println!("  min={:.1}  med={:.1}  max={:.1} ms", times[0], med, times[times.len() - 1]);

    // ---------- 结束 profiling，解析算子时间线 ----------
    let prof_file = session.end_profiling()?;
    println!("prof file: {prof_file}");
    let raw = std::fs::read_to_string(&prof_file)?;
    let v: serde_json::Value = serde_json::from_str(&raw)?;
    let arr = v.as_array().ok_or_else(|| anyhow::anyhow!("prof not array"))?;

    use std::collections::HashMap;
    let mut by_op: HashMap<String, f64> = HashMap::new();
    let mut by_cnt: HashMap<String, usize> = HashMap::new();
    let mut total_us = 0.0f64;
    let mut samples: HashMap<String, Vec<String>> = HashMap::new(); // op -> node name 样例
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
        let s = samples.entry(op.clone()).or_default();
        if s.len() < 3 {
            s.push(name.trim_end_matches("_kernel_time").to_string());
        }
    }

    // ---------- 阶段分类：enc / flow / dec / plumbing ----------
    // 按节点名前缀粗略归阶段（GPT-SoVITS 图命名惯例）
    fn classify(name: &str) -> &'static str {
        let n = name.to_ascii_lowercase();
        if n.contains("enc") || n.contains("text_encoder") || n.contains("bert") || n.contains("phones") { "enc" }
        else if n.contains("flow") || n.contains("cfm") || n.contains("prior") { "flow" }
        else if n.contains("dec") || n.contains("conv") || n.contains("upsample") || n.contains("resblock") { "dec" }
        else { "other" }
    }
    let mut by_stage: HashMap<&'static str, f64> = HashMap::new();
    let mut stage_samples: HashMap<&'static str, Vec<String>> = HashMap::new();
    for e in arr {
        if e.get("cat").and_then(|c| c.as_str()) != Some("Node") { continue; }
        let name = e.get("name").and_then(|x| x.as_str()).unwrap_or("");
        if !name.ends_with("_kernel_time") { continue; }
        let du = e.get("dur").and_then(|x| x.as_f64()).unwrap_or(0.0);
        let st = classify(name);
        *by_stage.entry(st).or_insert(0.0) += du;
        let s = stage_samples.entry(st).or_default();
        if s.len() < 5 { s.push(name.trim_end_matches("_kernel_time").to_string()); }
    }

    // ---------- plumbing 统计 ----------
    let plumbing_ops = ["Unsqueeze", "Concat", "Reshape", "Slice", "Transpose", "Shape", "Gather", "Cast", "ConstantOfShape", "Expand", "Squeeze", "Pad", "Where", "Tile", "Split", "Equal", "Not", "If", "Constant", "Identity"];
    let mut plumbing_us = 0.0f64;
    let mut compute_us = 0.0f64;
    for (op, us) in by_op.iter() {
        if plumbing_ops.contains(&op.as_str()) { plumbing_us += us; } else { compute_us += us; }
    }

    println!("\n== 算子聚合（1 次 decode, 总 kernel dur {:.1} ms） ==", total_us / 1000.0);
    let mut ops: Vec<(String, f64, usize)> = by_op.into_iter().map(|(k, v)| { let c = by_cnt[&k]; (k, v, c) }).collect();
    ops.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
    for (op, us, cnt) in ops.iter().take(25) {
        println!("{op:22} cnt={cnt:4}  总={us:9.0}us  占比={:5.1}%", 100.0 * us / total_us);
    }

    println!("\n== 阶段分类（按节点名前缀） ==");
    let mut stages: Vec<(&str, f64)> = by_stage.into_iter().collect();
    stages.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
    for (st, us) in stages.iter() {
        println!("  {st:8} {:8.1} ms  占比={:5.1}%", us / 1000.0, 100.0 * us / total_us);
        for s in stage_samples.get(st).unwrap_or(&Vec::new()).iter().take(4) {
            println!("      e.g. {s}");
        }
    }

    println!("\n== plumbing vs compute ==");
    println!("  shape/plumbing 算子: {:7.1} ms ({:5.1}%)", plumbing_us / 1000.0, 100.0 * plumbing_us / total_us);
    println!("  计算算子           : {:7.1} ms ({:5.1}%)", compute_us / 1000.0, 100.0 * compute_us / total_us);
    println!("  （验证 P5.4：若 plumbing >10% 则静态化 shape 值得做）");
    println!("== DONE ==");
    Ok(())
}
