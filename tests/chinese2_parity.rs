//! chinese2 端到端对拍：Rust chinese2_g2p_rust vs Python g2p
use gpt_sovits_rs::g2pw::G2PW;
use gpt_sovits_rs::jieba::Jieba;
use gpt_sovits_rs::text_proc::{CorrectDict, chinese2_g2p_rust};

#[test]
fn chinese2_e2e_parity() {
    let j = Jieba::load("../TEMP/jieba_export/dict.json", "../TEMP/jieba_export").unwrap();
    let mut g = G2PW::load(
        "../GPT_SoVITS/text/G2PWModel",
        "../GPT_SoVITS/text/G2PWModel",
        "../GPT_SoVITS/pretrained_models/chinese-roberta-wwm-ext-large/tokenizer.json",
    ).unwrap();
    let correct = CorrectDict::load("../TEMP/jieba_export/polyphonic_rep.json");
    let raw = std::fs::read_to_string("../TEMP/chinese2_golden.json").unwrap();
    let v: serde_json::Value = serde_json::from_str(&raw).unwrap();
    let mut pass = true;
    if let Some(obj) = v.as_object() {
        for (sent, data) in obj {
            if let Some(err) = data["err"].as_str() {
                println!("PY ERR {:?}: {}", sent, err);
                continue;
            }
            let gold_phones: Vec<String> = data["phones"].as_array().unwrap().iter().map(|x| x.as_str().unwrap().to_string()).collect();
            let gold_w2ph: Vec<usize> = data["word2ph"].as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as usize).collect();
            let (phones, w2ph) = chinese2_g2p_rust(sent, &j, &mut g, &correct);
            if phones != gold_phones || w2ph != gold_w2ph {
                println!("DIFF {:?}", sent);
                println!("  mine phones={:?}", phones);
                println!("  gold phones={:?}", gold_phones);
                println!("  mine w2ph={:?}", w2ph);
                println!("  gold w2ph={:?}", gold_w2ph);
                pass = false;
            } else {
                println!("OK {:?} -> {} phones", sent, phones.len());
            }
        }
    }
    assert!(pass, "chinese2 不一致");
    println!("CHINESE2 PARITY: PASS");
}
