//! P3 diagnostic: fixed-MAX + FusedAttn custom op 单步/两步对拍（vs NKV 完整模型），Gate2 logits
use gpt_sovits_rs::ar::{ArModel, KvLayout};
use gpt_sovits_rs::fused_attn::FusedAttnOp;
use gpt_sovits_rs::npz::load_npz;
use ndarray::Array;
use ort::operator::OperatorDomain;
use ort::value::{Tensor, TensorRef};

fn load_session(path: &str) -> anyhow::Result<ort::session::Session> {
    let b = ort::session::Session::builder().map_err(|_| anyhow::anyhow!("b"))?;
    let b = b.with_config_entry("session.intra_op.num_threads", "6").map_err(|_| anyhow::anyhow!("c"))?;
    let mut b = b.with_execution_providers([ort::ep::CPU::default().build()]).map_err(|_| anyhow::anyhow!("e"))?;
    b.commit_from_file(path).map_err(|_| anyhow::anyhow!("commit"))
}

fn load_session_p3(path: &str) -> anyhow::Result<ort::session::Session> {
    let b = ort::session::Session::builder().map_err(|_| anyhow::anyhow!("b"))?;
    let b = b.with_config_entry("session.intra_op.num_threads", "6").map_err(|_| anyhow::anyhow!("c"))?;
    let b = b.with_operators(OperatorDomain::new("gpt_sovits.fused")?.add(FusedAttnOp)?).map_err(|_| anyhow::anyhow!("op"))?;
    let mut b = b.with_execution_providers([ort::ep::CPU::default().build()]).map_err(|_| anyhow::anyhow!("e"))?;
    b.commit_from_file(path).map_err(|e| anyhow::anyhow!("commit: {e:?}"))
}

const H: usize = 16;
const DH: usize = 32;
const MAXL: usize = 2048;

#[test]
fn p3_2step() -> anyhow::Result<()> {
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
    println!("P3 检查: phones={} p={} l={l}", phones.len(), p);
    let mask = ArModel::build_mask(phones.len(), p, 16);

    let mut prompt_s = load_session("models/onnx/ar_prompt.onnx")?;
    let mut step_nkv = load_session("models/onnx/ar_step_nkv.onnx")?;
    let mut probe0 = load_session("models/onnx/_probe_attn0.onnx")?;
    let mut probe_q = load_session("models/onnx/_probe_q0.onnx")?;
    let mut probe_k = load_session("models/onnx/_probe_k0.onnx")?;
    let mut probe_sc = load_session("models/onnx/_probe_score.onnx")?;
    let mut step_p3 = load_session_p3("models/onnx/ar_step_p3.onnx")?;

    let phones_t = TensorRef::from_array_view(([1usize, phones.len()], &phones[..]))?;
    let bert_t = TensorRef::from_array_view(([1usize, 1024, phones.len()], &bert[..]))?;
    let prompts_t = TensorRef::from_array_view(([1usize, p], &prompts[..]))?;
    let mask_t = TensorRef::from_array_view(([1usize, 16, l, l], &mask[..]))?;
    let out = prompt_s.run(ort::inputs!["phones"=>phones_t,"bert"=>bert_t,"prompts"=>prompts_t,"attn_mask"=>mask_t])?;
    println!("prompt KV k_0 行数: {}", out[1].try_extract_tensor::<f32>().unwrap().1.len() / 512);
    let mut k3: Vec<Vec<f32>> = (0..24).map(|i| { let (_, d) = out[1+i].try_extract_tensor::<f32>().unwrap(); d.to_vec() }).collect();
    let mut v3: Vec<Vec<f32>> = (0..24).map(|i| { let (_, d) = out[1+24+i].try_extract_tensor::<f32>().unwrap(); d.to_vec() }).collect();

    // P3 cache [H,MAXL,Dh]
    let mut kc: Vec<Vec<f32>> = Vec::new();
    let mut vc: Vec<Vec<f32>> = Vec::new();
    for i in 0..24 {
        let (k, v) = ArModel::init_kv(H, 512, KvLayout::HLDh, &k3[i][..l*512], &v3[i][..l*512], MAXL);
        kc.push(k);
        vc.push(v);
    }
    let mut cur_len = l;

    // 固定 token 序列：t0=tok0(140), t1=570（与 golden 对齐便于参考）
    let tokens = [140i64, 570i64];
    for (idx, tok) in tokens.iter().enumerate() {
        let pos_v = p as i64 + idx as i64;
        // --- P3 ---
        let mut feed3: Vec<(String, ort::session::SessionInputValue)> = Vec::new();
        let token_t = Tensor::from_array(Array::from_shape_vec((1usize, 1), vec![*tok])?)?;
        let pos_t = Tensor::from_array(Array::from_shape_vec((1usize,), vec![pos_v])?)?;
        feed3.push(("token".into(), token_t.into()));
        feed3.push(("pos".into(), pos_t.into()));
        for i in 0..24 {
            let kt = TensorRef::from_array_view(([1usize, H, MAXL, DH], &kc[i][..]))?;
            let vt = TensorRef::from_array_view(([1usize, H, MAXL, DH], &vc[i][..]))?;
            feed3.push((format!("in_k_{i}"), kt.into()));
            feed3.push((format!("in_v_{i}"), vt.into()));
        }
        let cl_t = Tensor::from_array(Array::from_shape_vec((1usize,), vec![cur_len as i64])?)?;
        feed3.push(("cur_len".into(), cl_t.into()));
        let o3 = step_p3.run(feed3)?;
        let (_, lg3) = o3[0].try_extract_tensor::<f32>()?;
        // debug: 层 0 fused attention 输出（图输出[1]）；帧交替排列 k_frame_reshape_i=2+2i, v=3+2i；q=50 s1=51
        let (_, attn0) = o3[1].try_extract_tensor::<f32>()?;
        // 帧 -> position write
        for i in 0..24 {
            let (_, kd) = o3[2 + 2 * i].try_extract_tensor::<f32>()?;
            ArModel::append_kv(H, 512, KvLayout::HLDh, &mut kc[i], kd, cur_len, false);
            let (_, vd) = o3[3 + 2 * i].try_extract_tensor::<f32>()?;
            ArModel::append_kv(H, 512, KvLayout::HLDh, &mut vc[i], vd, cur_len, true);
        }
        // --- NKV 对照（step1：把 p3 cache 前缀 [H,l,Dh] 转成 nkv 需要的 [H,Dh,l]）---
        if idx == 0 {
            // 每层 [H,Dh,l]（从 [H,MAXL,Dh] 转）
            let mut k_orts: Vec<Vec<f32>> = Vec::new();
            let mut v_orts: Vec<Vec<f32>> = Vec::new();
            for i in 0..24 {
                // 从 3D prompt 输出直接转 [H,Dh,l]（绕过 HLDh cache，验证 cache 转换正确性）
                let mut ko = vec![0.0f32; H * DH * l];
                for hh in 0..H {
                    for li in 0..l {
                        let base = hh * DH;
                        for d in 0..DH {
                            ko[hh * (DH * l) + d * l + li] = k3[i][li * 512 + base + d];
                        }
                    }
                }
                let mut vo = vec![0.0f32; H * l * DH];
                for hh in 0..H {
                    for li in 0..l {
                        let base = hh * DH;
                        for d in 0..DH {
                            vo[hh * (l * DH) + li * DH + d] = v3[i][li * 512 + base + d];
                        }
                    }
                }
                k_orts.push(ko);
                v_orts.push(vo);
            }
            let token_t = Tensor::from_array(Array::from_shape_vec((1usize, 1), vec![*tok])?)?;
            let pos_t = Tensor::from_array(Array::from_shape_vec((1usize,), vec![pos_v])?)?;
            let mut fn2: Vec<(String, ort::session::SessionInputValue)> = Vec::new();
            fn2.push(("token".into(), token_t.into()));
            fn2.push(("pos".into(), pos_t.into()));
            for i in 0..24 {
                let kt = TensorRef::from_array_view(([1usize, H, DH, l], &k_orts[i][..]))?;
                let vt = TensorRef::from_array_view(([1usize, H, l, DH], &v_orts[i][..]))?;
                fn2.push((format!("in_k_{i}"), kt.into()));
                fn2.push((format!("in_v_{i}"), vt.into()));
            }
            let o2 = step_nkv.run(fn2)?;
            let (_, lg_nkv) = o2[0].try_extract_tensor::<f32>()?;
            // nkv 层 0 attention 输出对比（probe）
            let mut fp: Vec<(String, ort::session::SessionInputValue)> = Vec::new();
            let token_t = Tensor::from_array(Array::from_shape_vec((1usize, 1), vec![*tok])?)?;
            let pos_t = Tensor::from_array(Array::from_shape_vec((1usize,), vec![pos_v])?)?;
            fp.push(("token".into(), token_t.into()));
            fp.push(("pos".into(), pos_t.into()));
            for i in 0..24 {
                let kt = TensorRef::from_array_view(([1usize, H, DH, l], &k_orts[i][..]))?;
                let vt = TensorRef::from_array_view(([1usize, H, l, DH], &v_orts[i][..]))?;
                fp.push((format!("in_k_{i}"), kt.into()));
                fp.push((format!("in_v_{i}"), vt.into()));
            }
            let op = probe0.run(fp)?;
            let (_, attn_nkv) = op[0].try_extract_tensor::<f32>()?;
            // q 对比（p3 图输出 [2] = /Transpose_output_0；nkv probe 输出 [0] = q）
            let (_, q_p3) = o3[50].try_extract_tensor::<f32>()?;
            let mut fq: Vec<(String, ort::session::SessionInputValue)> = Vec::new();
            let token_t = Tensor::from_array(Array::from_shape_vec((1usize, 1), vec![*tok])?)?;
            let pos_t = Tensor::from_array(Array::from_shape_vec((1usize,), vec![pos_v])?)?;
            fq.push(("token".into(), token_t.into()));
            fq.push(("pos".into(), pos_t.into()));
            for i in 0..24 {
                let kt = TensorRef::from_array_view(([1usize, H, DH, l], &k_orts[i][..]))?;
                let vt = TensorRef::from_array_view(([1usize, H, l, DH], &v_orts[i][..]))?;
                fq.push((format!("in_k_{i}"), kt.into()));
                fq.push((format!("in_v_{i}"), vt.into()));
            }
            let oq = probe_q.run(fq)?;
            let (_, q_nkv) = oq[0].try_extract_tensor::<f32>()?;
            // probe 可信度：probe_q 的 logits（[1]）vs 完整 nkv logits
            let (_, lg_probe) = oq[1].try_extract_tensor::<f32>()?;
            let mut pmx = 0.0f64;
            for a in 0..1025 {
                let d = (lg_probe[a] as f64 - lg_nkv[a] as f64).abs();
                if d > pmx { pmx = d; }
            }
            println!("probe logits vs full nkv logits: max_abs_diff={pmx:.3e}");
            let mut qmx = 0.0f64;
            for a in 0..H * DH {
                let d = (q_p3[a] as f64 - q_nkv[a] as f64).abs();
                if d > qmx { qmx = d; }
            }
            println!("Layer0 q: p3 vs nkv max_abs_diff={qmx:.3e}");
            // --- 手算 head3（kernel 相同公式）：历史 + 新帧 → softmax → out ---
            let (_, kf0) = o3[2].try_extract_tensor::<f32>()?;      // k 新帧 (1,H,1,Dh)
            let (_, vf0) = o3[3].try_extract_tensor::<f32>()?;     // v 新帧
            // nkv 新帧对比：probe_k0 输出 [0]=k_0(1,H,Dh,300) [1]=/Slice_1_output_0 [2]=/Slice_2_output_0
            let mut fk: Vec<(String, ort::session::SessionInputValue)> = Vec::new();
            let token_t = Tensor::from_array(Array::from_shape_vec((1usize, 1), vec![*tok])?)?;
            let pos_t = Tensor::from_array(Array::from_shape_vec((1usize,), vec![pos_v])?)?;
            fk.push(("token".into(), token_t.into()));
            fk.push(("pos".into(), pos_t.into()));
            for i in 0..24 {
                let kt = TensorRef::from_array_view(([1usize, H, DH, l], &k_orts[i][..]))?;
                let vt = TensorRef::from_array_view(([1usize, H, l, DH], &v_orts[i][..]))?;
                fk.push((format!("in_k_{i}"), kt.into()));
                fk.push((format!("in_v_{i}"), vt.into()));
            }
            // nkv score/softmax 链（head3）——fk 先给 score 探针（一次性消费）
            let osc = probe_sc.run(fk)?;
            let (_, dv_nkv) = osc[1].try_extract_tensor::<f32>()?;   // /Div 后 (1,H,1,300)
            let (_, sm_nkv) = osc[2].try_extract_tensor::<f32>()?;   // softmax
            println!("nkv head3 score(dv)[0..3]={:?} 末3={:?}", &dv_nkv[3 * 300..3 * 300 + 3], &dv_nkv[3 * 300 + 297..3 * 300 + 300]);
            let mut sm_max = 0.0f64; let mut sm_arg = 0usize;
            for li in 0..300 {
                let v = sm_nkv[3 * 300 + li] as f64;
                if v > sm_max { sm_max = v; sm_arg = li; }
            }
            println!("nkv head3 softmax argmax={sm_arg} val={sm_max:.4}");
            // probe_k：重建 feed（fk 已消费）
            let mut fk2: Vec<(String, ort::session::SessionInputValue)> = Vec::new();
            let token_t = Tensor::from_array(Array::from_shape_vec((1usize, 1), vec![*tok])?)?;
            let pos_t = Tensor::from_array(Array::from_shape_vec((1usize,), vec![pos_v])?)?;
            fk2.push(("token".into(), token_t.into()));
            fk2.push(("pos".into(), pos_t.into()));
            for i in 0..24 {
                let kt = TensorRef::from_array_view(([1usize, H, DH, l], &k_orts[i][..]))?;
                let vt = TensorRef::from_array_view(([1usize, H, l, DH], &v_orts[i][..]))?;
                fk2.push((format!("in_k_{i}"), kt.into()));
                fk2.push((format!("in_v_{i}"), vt.into()));
            }
            let ok = probe_k.run(fk2)?;
            let (_, k0_nkv) = ok[0].try_extract_tensor::<f32>()?;   // (1,H,Dh,300)
            let (_, s1_nkv) = ok[1].try_extract_tensor::<f32>()?;   // (1,512) K 帧原始
            // p3 的 /Slice_1_output_0（图输出末尾）
            let p3_out_count = o3.len();
            let (_, s1_p3) = o3[p3_out_count - 1].try_extract_tensor::<f32>()?;
            let mut smx = 0.0f64;
            for a in 0..512 {
                let d = (s1_p3[a] as f64 - s1_nkv[a] as f64).abs();
                if d > smx { smx = d; }
            }
            println!("Slice_1 (K帧raw) p3 vs nkv: max_abs_diff={smx:.3e}");
            // p3 kf0 head3 vs nkv k0 最后列 head3 vs nkv s1 的 head3 段
            let mut kmx = 0.0f64;
            for d in 0..DH {
                let a = kf0[3 * DH + d] as f64;
                let b = k0_nkv[3 * DH * 300 + d * 300 + 299] as f64;
                let c = s1_nkv[3 * DH + d] as f64;
                let db = (a - b).abs();
                if db > kmx { kmx = db; }
                if d == 0 { println!("head3 k_new: p3={a:.6} nkv_k0_last={b:.6} nkv_slice1={c:.6}"); }
            }
            println!("head3 新帧 p3 vs nkv(k0 末列): max_abs_diff={kmx:.3e}");
            let hh3 = 3usize;
            let qo = hh3 * DH;
            let ko = hh3 * MAXL * DH;
            // 两版 K 读取：A=kc[0][H,MAXL,Dh]；B=k_orts[0][H,Dh,l]（nkv 实际输入）
            let ko_b = hh3 * DH * l;
            let mut scores = vec![0.0f32; l + 1];
            let mut scores_b = vec![0.0f32; l + 1];
            let mut mx = -f32::INFINITY;
            let mut mx_b = -f32::INFINITY;
            for li in 0..l {
                let row = ko + li * DH;
                let mut s = 0.0f32;
                for d in 0..DH { s += q_p3[qo + d] * kc[0][row + d]; }
                scores[li] = s / 5.656854152679443_f32;
                if scores[li] > mx { mx = scores[li]; }
                let mut sb = 0.0f32;
                for d in 0..DH { sb += q_p3[qo + d] * k_orts[0][ko_b + d * l + li]; }
                scores_b[li] = sb / 5.656854152679443_f32;
                if scores_b[li] > mx_b { mx_b = scores_b[li]; }
            }
            let mut s = 0.0f32;
            for d in 0..DH { s += q_p3[qo + d] * kf0[hh3 * DH + d]; }
            scores[l] = s / 5.656854152679443_f32;
            scores_b[l] = scores[l];
            if scores[l] > mx { mx = scores[l]; }
            if scores[l] > mx_b { mx_b = scores[l]; }
            let sum_a: f32 = scores.iter().map(|v| (v - mx).exp()).sum();
            let sum_b: f32 = scores_b.iter().map(|v| (v - mx_b).exp()).sum();
            let mut o3_manual = 0.0f32;
            let mut o3_manual_b = 0.0f32;
            for li in 0..l {
                let vrow = ko + li * DH;
                o3_manual += (scores[li] - mx).exp() / sum_a * vc[0][vrow + 12];
                o3_manual_b += (scores_b[li] - mx_b).exp() / sum_b * vc[0][vrow + 12];
            }
            o3_manual += (scores[l] - mx).exp() / sum_a * vf0[hh3 * DH + 12];
            o3_manual_b += (scores_b[l] - mx_b).exp() / sum_b * vf0[hh3 * DH + 12];
            let k_attn = attn0[hh3 * DH + 12];
            let n_attn = attn_nkv[hh3 * DH + 12];
            let argmax = (0..l + 1).max_by(|&a, &b| scores[a].partial_cmp(&scores[b]).unwrap()).unwrap();
            println!("head3 d=12: manualA(kc)={o3_manual} manualB(k_orts)={o3_manual_b} kernel={k_attn} nkv={n_attn}");
            println!("head3 scores: maxA={mx:.3} maxB={mx_b:.3} argmax={argmax} new={:.3}", scores[l]);
            // V 数据对比（手算用 vc[0][H,MAXL,Dh] 第298行 vs nkv v_orts[0][H,l,Dh] 第298行）
            let v_mine = vc[0][3 * MAXL * DH + 298 * DH + 12];
            let v_nkv = v_orts[0][3 * l * DH + 298 * DH + 12];
            println!("V[head3][298][12]: 手算(vc)={v_mine:.6} nkv(v_orts)={v_nkv:.6}");
            let mut amx = 0.0f64; let mut amxi = 0;
            for a in 0..H * DH {
                let d = (attn0[a] as f64 - attn_nkv[a] as f64).abs();
                if d > amx { amx = d; amxi = a; }
            }
            println!("Layer0 FusedAttn vs NKV attn-out: max_abs_diff={amx:.3e} @idx={amxi} (head={}) fused={} nkv={}", amxi / DH, attn0[amxi], attn_nkv[amxi]);
            println!("  fused[:4]={:?}", &attn0[..4.min(attn0.len())]);
            println!("  nkv[:4]  ={:?}", &attn_nkv[..4.min(attn_nkv.len())]);
            let mut mx = 0.0f64; let mut same_top1 = true;
            let mut i3 = 0; let mut in3 = 0;
            for a in 0..1025 {
                let d = (lg3[a] as f64 - lg_nkv[a] as f64).abs();
                if d > mx { mx = d; }
                if lg3[a] > lg3[i3] { i3 = a; }
                if lg_nkv[a] > lg_nkv[in3] { in3 = a; }
            }
            same_top1 = i3 == in3;
            println!("Gate2 step1: max_abs_diff={mx:.3e} top1(p3={i3}, nkv={in3}) same={same_top1}");
            println!("  p3 logits[:4]={:?}", &lg3[..4]);
            println!("  nkv logits[:4]={:?}", &lg_nkv[..4]);
        }
        // ---
        cur_len += 1;
    }
    Ok(())
}