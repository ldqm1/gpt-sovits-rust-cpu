//! G2PW 多音字消歧对拍：Rust predict_char vs Python g2pw.lazy_pinyin
use gpt_sovits_rs::g2pw::G2PW;

#[test]
fn g2pw_parity() {
    let mut g = G2PW::load(
        "../GPT_SoVITS/text/G2PWModel",
        "../GPT_SoVITS/text/G2PWModel",
        "../GPT_SoVITS/pretrained_models/chinese-roberta-wwm-ext-large/tokenizer.json",
    ).unwrap();
    let raw = std::fs::read_to_string("../TEMP/g2pw_golden.json").unwrap();
    let v: serde_json::Value = serde_json::from_str(&raw).unwrap();
    let mut pass = true;
    if let Some(obj) = v.as_object() {
        for (sent, gold_arr) in obj {
            let gold: Vec<String> = gold_arr.as_array().unwrap().iter().map(|x| x.as_str().unwrap().to_string()).collect();
            // 短语级 lazy_pinyin（对齐 pypinyin G2PW）
            let mine = g.lazy_pinyin_full(sent);
            if sent.contains("银行") { eprintln!("mmseg 银行行长 = {:?}", g.mmseg_cut("银行行长")); }
            if sent.contains("音乐") { eprintln!("mmseg 音乐使人快乐 = {:?}", g.mmseg_cut("音乐使人快乐")); eprintln!("phrases 音乐 = {:?}", g.phrases.get("音乐")); }
            if mine != gold {
                println!("DIFF {:?}", sent);
                println!("  mine={:?}", mine);
                println!("  gold={:?}", gold);
                pass = false;
            } else {
                println!("OK {:?} -> {:?}", sent, mine);
            }
        }
    }
    assert!(pass, "g2pw 不一致");
    println!("G2PW PARITY: PASS");
}
