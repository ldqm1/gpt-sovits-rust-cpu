//! jieba 词性标注对拍：Rust lcut vs Python posseg.lcut
use gpt_sovits_rs::jieba::Jieba;

#[test]
fn jieba_posseg_parity() {
    let j = Jieba::load("models/jieba_export/dict.json", "models/jieba_export").unwrap();
    let raw = std::fs::read_to_string("models/golden/posseg_golden.json").unwrap();
    let v: serde_json::Value = serde_json::from_str(&raw).unwrap();
    let mut pass = true;
    if let Some(obj) = v.as_object() {
        for (sent, gold_arr) in obj {
            let gold: Vec<(String, String)> = gold_arr.as_array().unwrap().iter()
                .map(|p| (p[0].as_str().unwrap().to_string(), p[1].as_str().unwrap().to_string()))
                .collect();
            let mine = j.lcut(sent);
            if mine != gold {
                println!("DIFF {:?}", sent);
                println!("  mine={:?}", mine);
                println!("  gold={:?}", gold);
                pass = false;
            } else {
                println!("OK {:?} -> {} tokens", sent, mine.len());
            }
        }
    }
    assert!(pass, "posseg 不一致");
    println!("JIEBA POSSEG PARITY: PASS");
}
