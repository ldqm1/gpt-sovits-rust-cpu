//! WordPiece tokenizer 对拍：vs HF BertTokenizer（tokenizer_golden.json）
use gpt_sovits_rs::tokenizer::BertTokenizer;

#[test]
fn tokenizer_parity() {
    let tok = BertTokenizer::from_tokenizer_json(
        "../GPT_SoVITS/pretrained_models/chinese-roberta-wwm-ext-large/tokenizer.json"
    ).unwrap();
    let raw = std::fs::read_to_string("../TEMP/tokenizer_golden.json").unwrap();
    let v: serde_json::Value = serde_json::from_str(&raw).unwrap();
    let mut all_ok = true;
    if let Some(obj) = v.as_object() {
        for (sent, data) in obj {
            let gold_tokens: Vec<String> = data["tokens"].as_array().unwrap()
                .iter().map(|t| t.as_str().unwrap().to_string()).collect();
            let mine = tok.tokenize(sent);
            if mine != gold_tokens {
                println!("MISMATCH {:?}", sent);
                println!("  mine: {:?}", &mine);
                println!("  gold: {:?}", &gold_tokens);
                all_ok = false;
            } else {
                println!("OK {:?} -> {} tokens", sent, mine.len());
            }
        }
    }
    assert!(all_ok, "tokenizer 不一致");
    println!("TOKENIZER PARITY: PASS");
}
