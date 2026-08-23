//! P0 诊断：固定 token 2 步（3D 与 4D 对拍），定位 Rust adapter 错误
use gpt_sovits_rs::ar::{ArModel, KvLayout};
use gpt_sovits_rs::npz::load_npz;
use ndarray::Array;
use ort::value::{Tensor, TensorRef};

fn load_session(path: &str) -> anyhow::Result<ort::session::Session> {
    let b = ort::session::Session::builder().map_err(|_| anyhow::anyhow!("b"))?;
    let b = b.with_config_entry("session.intra_op.num_threads", "6").map_err(|_| anyhow::anyhow!("c"))?;
    let mut b = b.with_execution_providers([ort::ep::CPU::default().build()]).map_err(|_| anyhow::anyhow!("e"))?;
    b.commit_from_file(path).map_err(|_| anyhow::anyhow!("commit"))
}

#[test]
fn kv2() -> anyhow::Result<()> {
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
    println!("l={l} p={p}");

    let mut prompt_s = load_session("models/onnx/ar_prompt.onnx")?;
    let mut step3_s = load_session("models/onnx/ar_step.onnx")?;
    let mut step4_s = load_session("models/onnx/ar_step_nkv.onnx")?;

    let phones_t = TensorRef::from_array_view(([1usize, phones.len()], &phones[..]))?;
    let bert_t = TensorRef::from_array_view(([1usize, 1024, phones.len()], &bert[..]))?;
    let prompts_t = TensorRef::from_array_view(([1usize, p], &prompts[..]))?;
    let mask_t = TensorRef::from_array_view(([1usize, 16, l, l], &mask[..]))?;
    let out = prompt_s.run(ort::inputs!["phones"=>phones_t,"bert"=>bert_t,"prompts"=>prompts_t,"attn_mask"=>mask_t])?;
    let mut k3: Vec<Vec<f32>> = (0..24).map(|i| { let (_, d) = out[1+i].try_extract_tensor::<f32>().unwrap(); d.to_vec() }).collect();
    let mut v3: Vec<Vec<f32>> = (0..24).map(|i| { let (_, d) = out[1+24+i].try_extract_tensor::<f32>().unwrap(); d.to_vec() }).collect();

    // ---- 3D 路径 2 步（与 generate 第 1/2 步一致的 token/pos：tok0=140, pos=174/175） ----
    let token_t = Tensor::from_array(Array::from_shape_vec((1usize,1), vec![140i64])?)?;
    let pos_t = Tensor::from_array(Array::from_shape_vec((1usize,), vec![174i64])?)?;
    let cur_len = l;
    let mut feed3: Vec<(String, ort::session::SessionInputValue)> = Vec::new();
    feed3.push(("token".into(), token_t.into()));
    feed3.push(("pos".into(), pos_t.into()));
    for i in 0..24 {
        let kt = TensorRef::from_array_view(([1usize, cur_len, 512usize], &k3[i][..]))?;
        let vt = TensorRef::from_array_view(([1usize, cur_len, 512usize], &v3[i][..]))?;
        feed3.push((format!("in_k_{i}"), kt.into()));
        feed3.push((format!("in_v_{i}"), vt.into()));
    }
    let o1 = step3_s.run(feed3)?;
    let (_, lg1) = o1[0].try_extract_tensor::<f32>()?;
    println!("RS step3-1 logits[:4] = {:?} (token=140 pos=174)", &lg1[..4]);
    for i in 0..24 {
        let (_, kd) = o1[1+i].try_extract_tensor::<f32>()?;
        k3[i] = kd.to_vec();
        let (_, vd) = o1[1+24+i].try_extract_tensor::<f32>()?;
        v3[i] = vd.to_vec();
    }
    drop(o1);
    // step3-2 (token=570=generate tok1, pos=175)
    let token_t = Tensor::from_array(Array::from_shape_vec((1usize,1), vec![570i64])?)?;
    let pos_t = Tensor::from_array(Array::from_shape_vec((1usize,), vec![175i64])?)?;
    let mut feed3: Vec<(String, ort::session::SessionInputValue)> = Vec::new();
    feed3.push(("token".into(), token_t.into()));
    feed3.push(("pos".into(), pos_t.into()));
    for i in 0..24 {
        let kt = TensorRef::from_array_view(([1usize, cur_len+1, 512usize], &k3[i][..]))?;
        let vt = TensorRef::from_array_view(([1usize, cur_len+1, 512usize], &v3[i][..]))?;
        feed3.push((format!("in_k_{i}"), kt.into()));
        feed3.push((format!("in_v_{i}"), vt.into()));
    }
    let o2 = step3_s.run(feed3)?;
    let (_, lg2) = o2[0].try_extract_tensor::<f32>()?;
    println!("RS step3-2 logits[:4] = {:?}", &lg2[..4]);

    // ---- 4D 路径 2 步（与 3D 同 token/pos，K 整层替换 / V 尾部追加） ----
    let mut k4: Vec<Vec<f32>> = Vec::new();
    let mut v4: Vec<Vec<f32>> = Vec::new();
    for i in 0..24 {
        let (k, v) = ArModel::init_kv(16, 512, KvLayout::HdhL, &k3[i][..l*512], &v3[i][..l*512], 0);
        k4.push(k);
        v4.push(v);
    }
    let token_t = Tensor::from_array(Array::from_shape_vec((1usize,1), vec![140i64])?)?;
    let pos_t = Tensor::from_array(Array::from_shape_vec((1usize,), vec![174i64])?)?;
    let cur_len = l;
    let mut feed4: Vec<(String, ort::session::SessionInputValue)> = Vec::new();
    feed4.push(("token".into(), token_t.into()));
    feed4.push(("pos".into(), pos_t.into()));
    for i in 0..24 {
        let kt = TensorRef::from_array_view(([1usize, 16usize, 32usize, cur_len], &k4[i][..]))?;
        let vt = TensorRef::from_array_view(([1usize, 16usize, cur_len, 32usize], &v4[i][..]))?;
        feed4.push((format!("in_k_{i}"), kt.into()));
        feed4.push((format!("in_v_{i}"), vt.into()));
    }
    let o1 = step4_s.run(feed4)?;
    let (_, lg1) = o1[0].try_extract_tensor::<f32>()?;
    println!("RS step4-1 logits[:4] = {:?} (token=140 pos=174)", &lg1[..4]);
    let mut kk4 = k4.clone();
    let mut vv4 = v4.clone();
    for i in 0..24 {
        let (_, kd) = o1[1+i].try_extract_tensor::<f32>()?;
        // 精确复刻 generate 的 append_kv（K 整层替换 / V 尾部追加）
        ArModel::append_kv(16, 512, KvLayout::HdhL, &mut kk4[i], kd, l, false);
        let (_, vd) = o1[1+24+i].try_extract_tensor::<f32>()?;
        ArModel::append_kv(16, 512, KvLayout::HdhL, &mut vv4[i], vd, l, true);
        if i == 0 {
            println!("RS kv2 append k0[..8]={:?} v0[..8]={:?}", &kk4[0][..8], &vv4[0][..8]);
            // V 输出是否为 [输入V; 新帧] 结构：vd 前 v4.len() 是否 == v4
            let v4len = v4[0].len();
            let prefix_eq = vd[..v4len] == v4[0][..];
            println!("RS vd len={} v4 len={} vd[:v4]==v4: {prefix_eq}", vd.len(), v4len);
            let kdlen = kd.len();
            let k4len = k4[0].len();
            let kprefix_eq = kd[..k4len] == k4[0][..];
            println!("RS kd len={} k4 len={} kd[:k4]==k4: {kprefix_eq}", kdlen, k4len);
        }
    }
    drop(o1);
    // step4-2 (token=570, pos=175)
    let token_t = Tensor::from_array(Array::from_shape_vec((1usize,1), vec![570i64])?)?;
    let pos_t = Tensor::from_array(Array::from_shape_vec((1usize,), vec![175i64])?)?;
    let mut feed4: Vec<(String, ort::session::SessionInputValue)> = Vec::new();
    feed4.push(("token".into(), token_t.into()));
    feed4.push(("pos".into(), pos_t.into()));
    for i in 0..24 {
        let kt = TensorRef::from_array_view(([1usize, 16usize, 32usize, cur_len+1], &kk4[i][..]))?;
        let vt = TensorRef::from_array_view(([1usize, 16usize, cur_len+1, 32usize], &vv4[i][..]))?;
        feed4.push((format!("in_k_{i}"), kt.into()));
        feed4.push((format!("in_v_{i}"), vt.into()));
    }
    let o2 = step4_s.run(feed4)?;
    let (_, lg2) = o2[0].try_extract_tensor::<f32>()?;
    println!("RS step4-2 logits[:4] = {:?}", &lg2[..4]);
    Ok(())
}