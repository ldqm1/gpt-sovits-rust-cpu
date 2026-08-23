//! 分级调试日志：--verbose 0|1|2|3（命令行参数，见 main.rs）
//!   0 = 默认：仅错误与启动信息（eprintln）
//!   1 = 请求级摘要：每次请求的耗时 / token / 音频时长
//!   2 = 阶段级：ref/text/AR/SoVITS 各阶段耗时与张量尺寸
//!   3 = 详细级：逐 chunk / 逐 token / 中间量（诊断用，量大）
//!
//! 用法：任何模块 `crate::logd!(level, "format", args...)`，
//! 仅当全局级别 >= level 时输出到 stderr。
use std::sync::atomic::{AtomicU8, Ordering};

static LOG_LEVEL: AtomicU8 = AtomicU8::new(0);

/// 设置全局调试级别（main.rs 从 --verbose 解析后调用）
pub fn set_log_level(level: u8) {
    LOG_LEVEL.store(level, Ordering::Relaxed);
}

/// 当前全局调试级别
pub fn log_level() -> u8 {
    LOG_LEVEL.load(Ordering::Relaxed)
}

/// 条件日志宏：`logd!(2, "AR step {} done", i)` 在级别 >=2 时 eprintln
#[macro_export]
macro_rules! logd {
    (0, $($arg:tt)*) => {
        eprintln!($($arg)*)
    };
    ($lvl:expr, $($arg:tt)*) => {
        if $crate::debug_log::log_level() >= $lvl {
            eprintln!($($arg)*);
        }
    };
}
