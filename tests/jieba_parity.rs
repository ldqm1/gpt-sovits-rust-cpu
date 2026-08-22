//! jieba 分词对拍：Rust DAG+DP vs Python jieba.cut
use gpt_sovits_rs::jieba::Jieba;

#[test]
fn jieba_cut_parity() {
    let j = Jieba::load(
        "models/jieba_export/dict.json",
        "models/jieba_export",
    ).unwrap();
    let raw = std::fs::read_to_string("models/golden/jieba_golden.json").unwrap();
    let v: serde_json::Value = serde_json::from_str(&raw).unwrap();
    let mut pass = true;
    if let Some(obj) = v.as_object() {
        for (sent, gold_arr) in obj {
            let gold: Vec<String> = gold_arr.as_array().unwrap().iter().map(|x| x.as_str().unwrap().to_string()).collect();
            let mine = j.cut(sent);
            if sent.contains("零零零") {
                eprintln!("cut_hmm 零零零 = {:?}", j.cut_hmm("零零零"));
                eprintln!("DAG 零零零 = {:?}", j.get_dag("零零零"));
            }
            if sent.contains("存亡之秋") || sent.contains("手机号") {
                eprintln!("DAG_test = {:?}", j.get_dag("存亡之秋也"));
                eprintln!("freq 存亡之秋={:?} 存亡={:?} 之秋={:?} 存亡之={:?} 存={:?}", j.freq.get("存亡之秋"), j.freq.get("存亡"), j.freq.get("之秋"), j.freq.get("存亡之"), j.freq.get("存"));
            }
            if mine != gold {
                println!("DIFF {:?}", sent);
                println!("  mine={:?}", mine);
                println!("  gold={:?}", gold);
                pass = false;
            } else {
                println!("OK {:?} -> {} words", sent, mine.len());
            }
        }
    }
    assert!(pass, "jieba cut 不一致");
    println!("JIEBA CUT PARITY: PASS");
}
