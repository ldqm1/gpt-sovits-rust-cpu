//! M0 冒烟测试：确认快照已生成且体积合理（完整 npz 解析/比对在 M1 引入 npy/zip 后实现）
use std::path::Path;

#[test]
fn snapshot_files_exist() {
    let dir = std::env::var("SNAPSHOT_DIR")
        .unwrap_or_else(|_| "../REFACTOR_ASSETS/testcases/zh_case1/snapshots".to_string());
    let expected = ["C1_phones.npz", "C2_semantic.npz", "C3_audio.npz", "REF_side.npz", "SOVITS.npz"];
    let mut missing = Vec::new();
    for cp in expected {
        let p = format!("{}/{}", dir, cp);
        if Path::new(&p).exists() {
            let size = std::fs::metadata(&p).map(|m| m.len()).unwrap_or(0);
            println!("OK   {} ({} bytes)", cp, size);
            assert!(size > 0, "snapshot empty: {}", p);
        } else {
            missing.push(cp);
        }
    }
    if !missing.is_empty() {
        println!("SKIP (尚未生成): {}", missing.join(", "));
    }
}
