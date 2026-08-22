//! BERT 差异定位
use gpt_sovits_rs::npz::load_npz;
use gpt_sovits_rs::tokenizer::BertTokenizer;
use gpt_sovits_rs::text_proc::bert_feature_zh;

#[test]
fn bert_diff_loc() {
    let ng = load_npz("../REFACTOR_ASSETS/testcases/zh_case1/snapshots/C1_phones.npz").unwrap();
    let gold: Vec<f32> = ng["text_bert"].as_f32();
    let tok = BertTokenizer::from_tokenizer_json("../GPT_SoVITS/pretrained_models/chinese-roberta-wwm-ext-large/tokenizer.json").unwrap();
    let mut bs = {
        let b = ort::session::Session::builder().unwrap();
        let b = b.with_optimization_level(ort::session::builder::GraphOptimizationLevel::All).unwrap();
        let mut b = b.with_execution_providers([ort::ep::CPU::default().build()]).unwrap();
        b.commit_from_file("../REFACTOR_ASSETS/onnx/bert_zh.onnx").unwrap()
    };
    let norm = "你好,我今年二十五岁,住在北京.今天气温二十度,我买了三个苹果花了五块钱.";
    let w2ph = vec![2usize,2,1,2,2,2,2,2,2,2,1,2,2,2,2,1,2,2,2,2,2,2,2,1,2,2,2,2,2,2,2,2,2,2,2,2,1];
    let mine = bert_feature_zh(norm, &w2ph, &mut bs, &tok).unwrap();
    // 找前 5 个差异位置
    let mut cnt = 0;
    for (k, (a, b)) in mine.iter().zip(gold.iter()).enumerate() {
        if (a - b).abs() > 0.01 {
            println!("diff at linear {}: phone={} mine={} gold={}", k, k / 1024, a, b);
            cnt += 1;
            if cnt > 5 { break; }
        }
    }
    // 段落分布
    let nphone = mine.len() / 1024;
    for p in 0..nphone {
        let seg_m = &mine[p*1024..(p+1)*1024];
        let seg_g = &gold[p*1024..(p+1)*1024];
        let mut bad = 0;
        for (a, b) in seg_m.iter().zip(seg_g.iter()) { if (a-b).abs() > 0.01 { bad += 1; } }
        if bad > 100 { println!("phone {} bad dims: {}", p, bad); }
    }
    std::process::exit(0);
}
