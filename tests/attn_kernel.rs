//! P3.1b：2-pass fused single-query attention + 16-head × 24 层 rayon 并行
//! 目标：验证"24 层并行化"能否把 fused 压到 <3ms（P3 完整接入的可行性证据）
//! 同时记录 K/V 实际读取量（P3 优势是 [H,L,Dh] 连续读取，不是 FLOPs）
use std::time::Instant;

const H: usize = 16;
const DH: usize = 32;
const L: usize = 351;
const LAYERS: usize = 24;

/// 2-pass fused（单 head 工作单元）：pass1 score+max 存数组；pass2 exp/sum + weighted V
/// q: [H,Dh]; k,v: [layers,H,L,Dh]; out: [layers,H,Dh]
fn fused_head(q: &[f32], k: &[f32], v: &[f32], lay: usize, hh: usize, out: &mut [f32]) {
    let qo = hh * DH;
    let ko = (lay * H + hh) * L * DH;
    let mut mx = -f32::INFINITY;
    let mut scores = [0.0f32; L];
    for li in 0..L {
        let row = ko + li * DH;
        let mut s = 0.0f32;
        for d in 0..DH {
            s += q[qo + d] * k[row + d];
        }
        scores[li] = s;
        if s > mx { mx = s; }
    }
    let mut sum = 0.0f32;
    for li in 0..L {
        sum += (scores[li] - mx).exp();
    }
    let oo = (lay * H + hh) * DH;
    for d in 0..DH { out[oo + d] = 0.0; }
    for li in 0..L {
        let w = (scores[li] - mx).exp() / sum;
        let vrow = ko + li * DH;
        for d in 0..DH {
            out[oo + d] += w * v[vrow + d];
        }
    }
}

/// 24 层 × 16 head rayon 并行（单次 spawn；out 按 head 分块做可变切片）
fn fused_all_parallel(q: &[f32], k: &[f32], v: &[f32], out: &mut [f32]) {
    use rayon::prelude::*;
    out.par_chunks_mut(DH).enumerate().for_each(|(t, o)| {
        let lay = t / H;
        let hh = t % H;
        let qo = hh * DH;
        let ko = (lay * H + hh) * L * DH;
        let mut mx = -f32::INFINITY;
        let mut scores = [0.0f32; L];
        for li in 0..L {
            let row = ko + li * DH;
            let mut s = 0.0f32;
            for d in 0..DH {
                s += q[qo + d] * k[row + d];
            }
            scores[li] = s;
            if s > mx { mx = s; }
        }
        let mut sum = 0.0f32;
        for li in 0..L {
            sum += (scores[li] - mx).exp();
        }
        for d in 0..DH { o[d] = 0.0; }
        for li in 0..L {
            let w = (scores[li] - mx).exp() / sum;
            let vrow = ko + li * DH;
            for d in 0..DH {
                o[d] += w * v[vrow + d];
            }
        }
    });
}

fn stat(tag: &str, iters: usize, mut f: impl FnMut()) -> (f64, f64, f64) {
    for _ in 0..8 { f(); }
    let mut ts = Vec::with_capacity(iters);
    for _ in 0..iters {
        let t0 = Instant::now();
        f();
        ts.push(t0.elapsed().as_secs_f64() * 1e3);
    }
    ts.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let min = ts[0];
    let median = ts[iters / 2];
    let mean = ts.iter().sum::<f64>() / iters as f64;
    println!("{tag:40} n={iters:4} min={min:8.4} median={median:8.4} mean={mean:8.4} ms");
    (min, median, mean)
}

#[test]
fn p31b_fused_parallel() {
    use rand::Rng;
    let mut rng = rand::thread_rng();
    let k_f: Vec<f32> = (0..LAYERS * H * L * DH).map(|_| rng.gen::<f32>() * 2.0 - 1.0).collect();
    let v_f: Vec<f32> = (0..LAYERS * H * L * DH).map(|_| rng.gen::<f32>() * 2.0 - 1.0).collect();
    let q: Vec<f32> = (0..H * DH).map(|_| rng.gen::<f32>() * 2.0 - 1.0).collect();
    let mut out = vec![0.0f32; LAYERS * H * DH];

    // KV 读取量（每 token 一次完整 24 层 attention）
    let kv_bytes = LAYERS * H * L * DH * 4 * 2; // K+V
    println!("KV 读取量/步: {:.1} MB（24 层 K+V，每层读 1 次）", kv_bytes as f64 / 1e6);

    // 1) 2-pass + rayon 并行（24 层）
    let (_, f_med, _) = stat("Fused 2-pass rayon (24 layers)", 300, || {
        fused_all_parallel(&q, &k_f, &v_f, &mut out);
        std::hint::black_box(&out);
    });

    // 2) 3-pass 单线程（baseline，24 层串行）
    let (_, s3_med, _) = stat("Fused 3-pass single-thread (24 layers)", 60, || {
        for lay in 0..LAYERS {
            for hh in 0..H {
                // 复用 2-pass？不：此处用 3-pass 语义的旧函数，为省代码直接调 fused_head 但统计串行开销
                fused_head(&q, &k_f, &v_f, lay, hh, &mut out);
            }
        }
        std::hint::black_box(&out);
    });
    let _ = s3_med;

    // 3) ORT 静态链 24 层计算参考（每层 0.045ms 级）
    let mut b = ort::session::Session::builder().unwrap()
        .with_config_entry("session.intra_op.num_threads", "6").unwrap()
        .with_execution_providers([ort::ep::CPU::default().build()]).unwrap();
    let mut sess = b.commit_from_file("models/onnx/attn_chain.onnx").unwrap();
    let k_new = vec![0.0f32; H * DH];
    let v_new = vec![0.1f32; H * DH];
    let (_, o_med, _) = stat("ORT static chain × 24 layers (compute ref)", 300, || {
        for lay in 0..LAYERS {
            let ko = lay * H * L * DH;
            let kt = ort::value::TensorRef::from_array_view(([1usize, H, DH, L], &k_f[ko..ko + H*L*DH])).unwrap();
            let vt = ort::value::TensorRef::from_array_view(([1usize, H, L, DH], &v_f[ko..ko + H*L*DH])).unwrap();
            let qt = ort::value::TensorRef::from_array_view(([1usize, H, 1, DH], &q[..])).unwrap();
            let knt = ort::value::TensorRef::from_array_view(([1usize, H, DH, 1], &k_new[..])).unwrap();
            let vnt = ort::value::TensorRef::from_array_view(([1usize, H, 1, DH], &v_new[..])).unwrap();
            let outs = sess.run(ort::inputs!["k_hist" => kt, "v_hist" => vt, "q" => qt, "k_new" => knt, "v_new" => vnt]).unwrap();
            std::hint::black_box(&outs);
        }
    });

    println!("结论窗口: fused-parallel {f_med:.3}ms vs ORT-24L {o_med:.3}ms（纯计算 ref，不含真正模型的 Concat/append 拷贝）");
    println!("P3.1b DONE");
}

// ============ P3.2: FusedAttn custom op（一次性完成"历史+新帧"attention，无 Concat） ============
use ort::operator::{BoxedKernel, ComputeContext, KernelContext, Operator, OperatorDomain, OperatorInput, OperatorOutput};
use ort::value::TensorElementType;

struct FusedAttnOp;
impl Operator for FusedAttnOp {
    type Kernel<'attr> = BoxedKernel<'attr>;
    fn name(&self) -> &str { "FusedAttn" }
    fn inputs(&self) -> impl IntoIterator<Item = OperatorInput> {
        [
            OperatorInput::required(TensorElementType::Float32),
            OperatorInput::required(TensorElementType::Float32),
            OperatorInput::required(TensorElementType::Float32),
            OperatorInput::required(TensorElementType::Float32),
            OperatorInput::required(TensorElementType::Float32),
        ]
    }
    fn outputs(&self) -> impl IntoIterator<Item = OperatorOutput> {
        [OperatorOutput::required(TensorElementType::Float32)]
    }
    fn create_kernel<'attr>(&self, _: &KernelContext<'attr>) -> ort::Result<Self::Kernel<'attr>> {
        Ok(Box::new(|ctx: &ComputeContext| {
            // 输入 [1,H,L,Dh]; [1,H,L,Dh]; [1,H,1,Dh]; [1,H,1,Dh]; [1,H,1,Dh]
            let k_in = ctx.input(0)?.ok_or_else(|| ort::Error::new("k"))?;
            let v_in = ctx.input(1)?.ok_or_else(|| ort::Error::new("v"))?;
            let q_in = ctx.input(2)?.ok_or_else(|| ort::Error::new("q"))?;
            let kn_in = ctx.input(3)?.ok_or_else(|| ort::Error::new("kn"))?;
            let vn_in = ctx.input(4)?.ok_or_else(|| ort::Error::new("vn"))?;
            let (k_s, kh) = k_in.try_extract_tensor::<f32>()?;
            let (_v_s, vh) = v_in.try_extract_tensor::<f32>()?;
            let (_q_s, qu) = q_in.try_extract_tensor::<f32>()?;
            let (_kn_s, kn) = kn_in.try_extract_tensor::<f32>()?;
            let (_vn_s, vn) = vn_in.try_extract_tensor::<f32>()?;
            let h = k_s[1] as usize;
            let l = k_s[2] as usize;
            let dh = k_s[3] as usize;
            let mut o = ctx.output(0, vec![1, h as i64, 1, dh as i64])?.ok_or_else(|| ort::Error::new("o"))?;
            let (_, oref) = o.try_extract_tensor_mut::<f32>()?;
            for hh in 0..h {
                let qo = hh * dh;
                let ko = hh * l * dh;
                let lp = l + 1;
                let mut mx = -f32::INFINITY;
                let mut scores = vec![0.0f32; lp];
                for li in 0..l {
                    let row = ko + li * dh;
                    let mut s = 0.0f32;
                    for d in 0..dh { s += qu[qo + d] * kh[row + d]; }
                    scores[li] = s;
                    if s > mx { mx = s; }
                }
                // 新帧 (H,1,Dh)
                let mut s = 0.0f32;
                let knrow = hh * dh;
                for d in 0..dh { s += qu[qo + d] * kn[knrow + d]; }
                scores[l] = s;
                if s > mx { mx = s; }
                let mut sum = 0.0f32;
                for li in 0..lp { sum += (scores[li] - mx).exp(); }
                for d in 0..dh { oref[hh * dh + d] = 0.0; }
                for li in 0..l {
                    let w = (scores[li] - mx).exp() / sum;
                    let vrow = ko + li * dh;
                    for d in 0..dh { oref[hh * dh + d] += w * vh[vrow + d]; }
                }
                let w = (scores[l] - mx).exp() / sum;
                let vnrow = hh * dh;
                for d in 0..dh { oref[hh * dh + d] += w * vn[vnrow + d]; }
            }
            Ok(())
        }))
    }
}

#[test]
fn p32_custom_op_fused() {
    use rand::Rng;
    let mut rng = rand::thread_rng();
    // P3 布局数据 [H,L,Dh]
    let k_f: Vec<f32> = (0..H * L * DH).map(|_| rng.gen::<f32>() * 2.0 - 1.0).collect();
    let v_f: Vec<f32> = (0..H * L * DH).map(|_| rng.gen::<f32>() * 2.0 - 1.0).collect();
    let q: Vec<f32> = (0..H * DH).map(|_| rng.gen::<f32>() * 2.0 - 1.0).collect();
    let k_new = vec![0.0f32; H * DH];
    let v_new = vec![0.1f32; H * DH];
    // ORT 旧布局 [H,Dh,L]（转置）用于 attn_chain 对拍
    let mut k_ort = vec![0.0f32; H * DH * L];
    for hh in 0..H { for li in 0..L { for d in 0..DH {
        k_ort[hh * (DH * L) + d * L + li] = k_f[hh * (L * DH) + li * DH + d];
    }}}
    let v_ort = v_f.clone();

    let mut b0 = ort::session::Session::builder().unwrap()
        .with_config_entry("session.intra_op.num_threads", "6").unwrap()
        .with_execution_providers([ort::ep::CPU::default().build()]).unwrap();
    let mut sess_chain = b0.commit_from_file("models/onnx/attn_chain.onnx").unwrap();

    let mut b1 = ort::session::Session::builder().unwrap()
        .with_config_entry("session.intra_op.num_threads", "6").unwrap()
        .with_operators(OperatorDomain::new("gpt_sovits.fused").unwrap().add(FusedAttnOp).unwrap()).unwrap()
        .with_execution_providers([ort::ep::CPU::default().build()]).unwrap();
    let mut sess_fused = b1.commit_from_file("models/onnx/attn_fused.onnx").unwrap();

    // 性能：单 run（5 节点 vs custom op 1 节点）
    let (_, c_med, _) = stat("ORT chain (5 nodes)", 300, || {
        let kt = ort::value::TensorRef::from_array_view(([1usize, H, DH, L], &k_ort[..])).unwrap();
        let vt = ort::value::TensorRef::from_array_view(([1usize, H, L, DH], &v_ort[..])).unwrap();
        let qt = ort::value::TensorRef::from_array_view(([1usize, H, 1, DH], &q[..])).unwrap();
        let knt = ort::value::TensorRef::from_array_view(([1usize, H, DH, 1], &k_new[..])).unwrap();
        let vnt = ort::value::TensorRef::from_array_view(([1usize, H, 1, DH], &v_new[..])).unwrap();
        let outs = sess_chain.run(ort::inputs!["k_hist" => kt, "v_hist" => vt, "q" => qt, "k_new" => knt, "v_new" => vnt]).unwrap();
        std::hint::black_box(&outs);
    });
    let (_, f_med, _) = stat("FusedAttn custom op (1 node)", 300, || {
        let kt = ort::value::TensorRef::from_array_view(([1usize, H, L, DH], &k_f[..])).unwrap();
        let vt = ort::value::TensorRef::from_array_view(([1usize, H, L, DH], &v_f[..])).unwrap();
        let qt = ort::value::TensorRef::from_array_view(([1usize, H, 1, DH], &q[..])).unwrap();
        let knt = ort::value::TensorRef::from_array_view(([1usize, H, 1, DH], &k_new[..])).unwrap();
        let vnt = ort::value::TensorRef::from_array_view(([1usize, H, 1, DH], &v_new[..])).unwrap();
        let outs = sess_fused.run(ort::inputs!["k_hist" => kt, "v_hist" => vt, "q" => qt, "k_new" => knt, "v_new" => vnt]).unwrap();
        std::hint::black_box(&outs);
    });
    println!("单层 run: ORT chain {c_med:.4}ms vs FusedAttn custom op {f_med:.4}ms");

    // Gate1 数值对拍（custom op vs ORT chain，同一数据不同布局）
    let kt = ort::value::TensorRef::from_array_view(([1usize, H, L, DH], &k_f[..])).unwrap();
    let vt = ort::value::TensorRef::from_array_view(([1usize, H, L, DH], &v_f[..])).unwrap();
    let qt = ort::value::TensorRef::from_array_view(([1usize, H, 1, DH], &q[..])).unwrap();
    let knt = ort::value::TensorRef::from_array_view(([1usize, H, 1, DH], &k_new[..])).unwrap();
    let vnt = ort::value::TensorRef::from_array_view(([1usize, H, 1, DH], &v_new[..])).unwrap();
    let of = sess_fused.run(ort::inputs!["k_hist" => kt, "v_hist" => vt, "q" => qt, "k_new" => knt, "v_new" => vnt]).unwrap();
    let (_, o_fused) = of[0].try_extract_tensor::<f32>().unwrap();
    let kt = ort::value::TensorRef::from_array_view(([1usize, H, DH, L], &k_ort[..])).unwrap();
    let vt = ort::value::TensorRef::from_array_view(([1usize, H, L, DH], &v_ort[..])).unwrap();
    let qt = ort::value::TensorRef::from_array_view(([1usize, H, 1, DH], &q[..])).unwrap();
    let knt = ort::value::TensorRef::from_array_view(([1usize, H, DH, 1], &k_new[..])).unwrap();
    let vnt = ort::value::TensorRef::from_array_view(([1usize, H, 1, DH], &v_new[..])).unwrap();
    let oc = sess_chain.run(ort::inputs!["k_hist" => kt, "v_hist" => vt, "q" => qt, "k_new" => knt, "v_new" => vnt]).unwrap();
    let (_, o_chain) = oc[0].try_extract_tensor::<f32>().unwrap();
    let mut mx = 0.0f64; let mut sum = 0.0f64;
    for i in 0..H * DH {
        let d = (o_fused[i] as f64 - o_chain[i] as f64).abs();
        if d > mx { mx = d; }
        sum += d;
    }
    println!("Gate1 (custom op vs ORT chain): max_abs_diff={mx:.3e} mean={:.3e}", sum / (H * DH) as f64);
    println!("P3.2 custom op DONE");
}