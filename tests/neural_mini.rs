//! 临时 neural 测试
use gpt_sovits_rs::tone_sandhi::ToneSandhi;

#[test]
fn neural_mini() {
    let ts = ToneSandhi::new();
    let mut f = vec!["i4".to_string(), "i1".to_string(), "e4".to_string()];
    ts.modified_tone("第一个", "m", &mut f);
    println!("{}", serde_json::to_string(&f).unwrap());
    std::process::exit(0);
}
