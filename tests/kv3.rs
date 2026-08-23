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
    let mask = ArModel::build_mask(phones.len(), p, 16);

    let mut prompt_s = load_session("models/onnx/ar_prompt.onnx")?;
    let mut step_nkv = load_session("models/onnx/ar_step_nkv.onnx")?;
    let mut probe0 = load_session("models/onnx/_probe_attn0.onnx")?;
    let mut step_p3 = load_session_p3("models/onnx/ar_step_p3.onnx")?;

    let phones_t = TensorRef::from_array_view(([1usize, phones.len()], &phones[..]))?;
    let bert_t = TensorRef::from_array_view(([1usize, 1024, phones.len()], &bert[..]))?;
    let prompts_t = TensorRef::from_array_view(([1usize, p], &prompts[..]))?;
    let mask_t = TensorRef::from_array_view(([1usize, 16, l, l], &mask[..]))?;
    let out = prompt_s.run(ort::inputs!["phones"=>phones_t,"bert"=>bert_t,"prompts"=>prompts_t,"attn_mask"=>mask_t])?;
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
        // debug: 层 0 fused attention 输出（图输出[1]）；k/v 帧在 [2..25]/[26..48]
        let (_, attn0) = o3[1].try_extract_tensor::<f32>()?;
        // 帧 -> position write
        for i in 0..24 {
            let (_, kd) = o3[2 + i].try_extract_tensor::<f32>()?;
            ArModel::append_kv(H, 512, KvLayout::HLDh, &mut kc[i], kd, cur_len, false);
            let (_, vd) = o3[26 + i].try_extract_tensor::<f32>()?;
            ArModel::append_kv(H, 512, KvLayout::HLDh, &mut vc[i], vd, cur_len, true);
        }
        // --- NKV 对照（step1：把 p3 cache 前缀 [H,l,Dh] 转成 nkv 需要的 [H,Dh,l]）---
        if idx == 0 {
            // 每层 [H,Dh,l]（从 [H,MAXL,Dh] 转）
            let mut k_orts: Vec<Vec<f32>> = Vec::new();
            let mut v_orts: Vec<Vec<f32>> = Vec::new();
            for i in 0..24 {
                let mut ko = vec![0.0f32; H * DH * l];
                for hh in 0..H {
                    for li in 0..l {
                        let src = hh * (MAXL * DH) + li * DH;
                        for d in 0..DH {
                            ko[hh * (DH * l) + d * l + li] = kc[i][src + d];
                        }
                    }
                }
                k_orts.push(ko);
                v_orts.push(vc[i][..H * l * DH].to_vec());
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