//! /text 端到端对拍：Rust 归一化 + 音素化 vs C1_phones.npz
use gpt_sovits_rs::g2pw::G2PW;
use gpt_sovits_rs::jieba::Jieba;
use gpt_sovits_rs::npz::load_npz;
use gpt_sovits_rs::text_norm;
use gpt_sovits_rs::text_proc::{CorrectDict, chinese2_g2p_rust};
use std::collections::HashMap;

#[test]
fn text_e2e_parity() {
    // 载入 golden
    let np = load_npz("../REFACTOR_ASSETS/testcases/zh_case1/snapshots/C1_phones.npz").unwrap();
    let gold_norm: Vec<i64> = np["text_norm"].as_i64();
    let gold_w2ph: Vec<i64> = np["text_word2ph"].as_i64();
    // gold_norm 是 unicode 码点
    let gold_norm_str: String = gold_norm.iter().map(|&c| char::from_u32(c as u32).unwrap_or('?')).collect();
    println!("gold_norm = {:?}", gold_norm_str);
    // 1) Rust text_norm
    let t2s = text_norm::make_t2s_from_source();
    let sents = text_norm::normalize_zh("你好，我今年25岁，住在北京。今天气温20摄氏度，我买了3个苹果花了5块钱。", &t2s);
    let mut norm_joined: String = sents.join("");
    norm_joined = gpt_sovits_rs::text_norm::replace_punctuation_zh(&norm_joined);
    println!("rust_norm = {:?}", norm_joined);
    // 比较（误：gold 含39 char? 实际 37 个）——先看对齐
    let mine_norm_codes: Vec<i64> = norm_joined.chars().map(|c| c as i64).collect();
    if mine_norm_codes != gold_norm {
        println!("DIFF norm
  mine={:?}
  gold={:?}", mine_norm_codes, gold_norm);
    } else {
        println!("NORM OK");
    }
    // 2) phones + word2ph
    let j = Jieba::load("../TEMP/jieba_export/dict.json", "../TEMP/jieba_export").unwrap();
    let correct = CorrectDict::load("../TEMP/jieba_export/polyphonic_rep.json");
    let mut g = G2PW::load(
        "../GPT_SoVITS/text/G2PWModel",
        "../GPT_SoVITS/text/G2PWModel",
        "../GPT_SoVITS/pretrained_models/chinese-roberta-wwm-ext-large/tokenizer.json",
    ).unwrap();
    let (phones, w2ph) = chinese2_g2p_rust(&norm_joined, &j, &mut g, &correct);
    println!("rust phones={:?}", phones);
    println!("rust w2ph={:?}", w2ph);
    println!("gold w2ph={:?}", gold_w2ph);
    // word2ph 比较（数量）
    let mine_w2ph_i: Vec<i64> = w2ph.iter().map(|&x| x as i64).collect();
    if mine_w2ph_i != gold_w2ph {
        println!("DIFF w2ph
  mine={:?}
  gold={:?}", mine_w2ph_i, gold_w2ph);
    } else { println!("W2PH OK"); }

    // BERT 特征对比
    let bert_path = "../REFACTOR_ASSETS/onnx/bert_zh.onnx";
    let mut bs = {
        let b = ort::session::Session::builder().map_err(|e| anyhow::anyhow!("{:?}", e)).unwrap();
        let b = b.with_optimization_level(ort::session::builder::GraphOptimizationLevel::All).map_err(|e| anyhow::anyhow!("{:?}", e)).unwrap();
        let mut b = b.with_execution_providers([ort::ep::CPU::default().build()]).map_err(|e| anyhow::anyhow!("{:?}", e)).unwrap();
        b.commit_from_file(bert_path).map_err(|e| anyhow::anyhow!("{:?}", e)).unwrap()
    };
    let tok = gpt_sovits_rs::tokenizer::BertTokenizer::from_tokenizer_json(
        "../GPT_SoVITS/pretrained_models/chinese-roberta-wwm-ext-large/tokenizer.json"
    ).unwrap();
    let phone_feat = gpt_sovits_rs::text_proc::bert_feature_zh(&norm_joined, &w2ph, &mut bs, &tok).unwrap();
    let np2 = load_npz("../REFACTOR_ASSETS/testcases/zh_case1/snapshots/C1_phones.npz").unwrap();
    let gold_bert: Vec<f32> = np2["text_bert"].as_f32();
    println!("bert mine: {} gold: {}", phone_feat.len(), gold_bert.len());
    // 比较形状（gold bert [1024, 69]）
    if phone_feat.len() != gold_bert.len() {
        println!("BERT SIZE DIFF: mine={} gold={}", phone_feat.len(), gold_bert.len());
    } else {
        let mut max_abs = 0.0f32;
        for (a, b) in phone_feat.iter().zip(gold_bert.iter()) {
            let d = (a - b).abs();
            if d > max_abs { max_abs = d; }
        }
        println!("BERT max_abs_diff = {}", max_abs);
        if max_abs < 1e-3 { println!("BERT OK"); }
        else { println!("BERT DIFF (over 1e-3)"); }
    }
    // phones -> symbols2 id 对比
    let sid_raw = std::fs::read_to_string("../TEMP/jieba_export/symbols2_id.json").unwrap();
    let sidv: serde_json::Value = serde_json::from_str(&sid_raw).unwrap();
    let mut sid: HashMap<String, i64> = HashMap::new();
    if let Some(o) = sidv.as_object() { for (k, v) in o { sid.insert(k.clone(), v.as_i64().unwrap_or(0)); } }
    let mut mine_ids: Vec<i64> = Vec::new();
    for sym in &phones {
        if let Some(&id) = sid.get(sym) { mine_ids.push(id); }
        else { println!("MISSING SYMBOL: {:?}", sym); mine_ids.push(-1); }
    }
    let gold_ids: Vec<i64> = load_npz("../REFACTOR_ASSETS/testcases/zh_case1/snapshots/C1_phones.npz").unwrap()["text_phones_id"].as_i64();
    if mine_ids != gold_ids {
        println!("DIFF phones_id");
        println!("  mine={:?}", mine_ids);
        println!("  gold={:?}", gold_ids);
    } else {
        println!("PHONES_ID OK");
    }
}
