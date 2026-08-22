//! 文本规范化对拍：Rust normalize_zh vs Python TextNormalizer
use gpt_sovits_rs::text_norm;

#[test]
fn normalization_parity() {
    let t2s = text_norm::make_t2s_from_source();
    let raw = std::fs::read_to_string("models/golden/norm_golden.json").unwrap();
    let v: serde_json::Value = serde_json::from_str(&raw).unwrap();
    let mut pass = true;
    if let Some(obj) = v.as_object() {
        for (sent, gold_arr) in obj {
            let gold: Vec<String> = gold_arr.as_array().unwrap().iter().map(|x| x.as_str().unwrap().to_string()).collect();
            let mine = text_norm::normalize_zh(sent, &t2s);
            if mine != gold {
                println!("DIFF input={:?}", sent);
                println!("  mine={:?}", mine);
                println!("  gold={:?}", gold);
                pass = false;
            } else {
                println!("OK {:?} -> {:?}", sent, mine);
            }
        }
    }
    assert!(pass, "规范化不一致");
    println!("NORMALIZATION PARITY: PASS");
}
