//! 临时音素转换测试
use gpt_sovits_rs::text_proc::{to_finals_tone3, to_initials, convert_finals};

#[test]
fn proc_mini() {
    for p in ["yi1", "ni3","ni3", "hao2", "hao3", "wo3", "jin1", "nian2", "er4", "shi2", "wu3", "sui4", "yin2", "hang2", "zhang3", "gong1", "zuo4", "ge5", "de5"] {
        println!("{} -> ini={} fin={}", p, to_initials(p), to_finals_tone3(p));
    }
    std::process::exit(0);
}
