//! 临时 tone3 测试
use gpt_sovits_rs::g2pw::G2PW;

#[test]
fn tone3_mini() {
    let g = G2PW::load("../GPT_SoVITS/text/G2PWModel", "../GPT_SoVITS/text/G2PWModel", "../GPT_SoVITS/pretrained_models/chinese-roberta-wwm-ext-large/tokenizer.json").unwrap();
    println!("yuè -> {:?}", g.tone_symbol_to_tone3("yuè"));
    println!("le -> {:?}", g.tone_symbol_to_tone3("le"));
    println!("yīn -> {:?}", g.tone_symbol_to_tone3("yīn"));
    std::process::exit(0);
}
