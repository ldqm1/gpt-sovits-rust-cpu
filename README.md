# GPT-SoVITS-RS

> 用 **Rust + ONNX Runtime** 实现的 [GPT-SoVITS](https://github.com/RVC-Boss/GPT-SoVITS) v2/v2ProPlus **纯 CPU 推理服务**。
> 相比 Python 原版快约 **1.9×**（AR 自回归经 KV 布局重构 + fused attention 优化 -38%），全程保持 token 逐位一致与音频对拍无损。

![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)
![Platform: Windows x64](https://img.shields.io/badge/Platform-Windows%20x64-blue)
![CPU-only](https://img.shields.io/badge/CPU-only-green)

---

## 目录

- [简介](#简介)
- [项目结构](#项目结构)
- [与上游 GPT-SoVITS 的关系](#与上游-gpt-sovits-的关系)
- [特性](#特性)
- [支持范围与局限性](#支持范围与局限性)
- [编译](#编译)
- [运行](#运行)
- [模型准备](#模型准备)
- [测试](#测试)
- [调试](#调试)
- [文档索引](#文档索引)
- [性能](#性能)
- [许可](#许可)

---

## 简介

本项目是 GPT-SoVITS 推理链路的 **Rust 重实现**：文本前端（归一化/音素化/BERT）、参考特征（HuBERT/声纹）、AR 自回归、SoVITS 解码、流式合成全部在 Rust 内完成，仅依赖 ONNX Runtime 做矩阵运算。纯 CPU 即可运行，无 GPU 依赖。

## 项目结构

```
gpt-sovits-rs/
├── src/                  # Rust 源码
│   ├── main.rs           # 入口（参数解析 / 模型池 / 预热 / HTTP 服务）
│   ├── api.rs            # HTTP API（/tts 普通 + 流式、/set_*、/control）
│   ├── ar.rs             # AR 自回归（KV cache、采样、generate/generate_streaming）
│   ├── sovits.rs         # SoVITS 解码（整段 / 变速 / 流式拆图 / 多参考）
│   ├── fused_attn.rs     # P3 fused attention 自定义算子
│   ├── ref_feat.rs       # 参考特征（HuBERT/声纹/STFT）
│   ├── text_model.rs     # 文本特征（jieba/g2pw/BERT）
│   ├── text_norm.rs / text_proc.rs / g2pw.rs / jieba.rs / tokenizer.rs  # 文本前端
│   └── audio/            # 音频 DSP（重采样/STFT/fbank/wav）
├── tests/                # 保留：纯文本前端对拍（与模型无关）
├── testdata/             # 文本对拍 golden（json）
├── scripts/              # 模型图编辑 / 打包 / 测试脚本
├── docs/                 # 详细文档（见「文档索引」）
├── archive/              # 归档：模型绑定测试与数据（git 排除）
├── start_server.bat      # 一键启动（release 程序 + 工作区模型）
├── Cargo.toml / LICENSE / README.md
└── models/               # 模型（大文件 git 排除，自行放置）
```


## 与上游 GPT-SoVITS 的关系

- 本项目是 **[GPT-SoVITS](https://github.com/RVC-Boss/GPT-SoVITS)（MIT）的独立 Rust 移植**，API 语义与 `api_v2.py` 对齐。
- 行为与数值经对拍验证：token 逐位一致、音频 parity（见 `docs/REFACTOR_VERIFICATION_PLAN.md`）。
- **模型权重不属于本项目**：GPT/SoVITS 模型由你自备（训练或下载），受其各自版权约束，请勿随本仓库分发。
- 参考实现与模型转换工具保留在上游仓库，本项目不包含原 Python 代码。

## 特性

- 🚀 **CPU 优先**：无需 GPU，16 核机器 AR 生成 ~20ms/token
- ⚡ **性能优化**：KV 原生布局（P0）、fused attention + 固定 KV（P3）、双线程 AR∥SoVITS 流水线、线程调优 → 端到端比 Python 快 ~1.9×
- 📦 **全链路 Rust 化**：文本/参考/AR/SoVITS/流式，无 Python 依赖（HTTP 服务形态）
- 🔄 **流式合成**：边生成边返回，首音频 ~1.7s
- 🎛️ **三态模型开关**：`AR_MODEL_NKV=1` / `AR_MODEL_P3=1` 可切换模型变体（需对应 onnx）
- 🧵 **并发池**：`TTS_INSTANCES` 控制模型实例数（1~4）

## 支持范围与局限性

### ✅ 完整支持：**GPT-SoVITS v2ProPlus（中文）**
本项目**完整本地化推理仅针对 v2ProPlus 版本的中文模型**（作者只训练/验证了该版本模型），即：
- 文本特征（归一化/音素化/BERT）、参考特征（HuBERT/声纹）、AR、SoVITS、流式全部在 Rust 内完成
- **无需任何 Python 服务**，仅依赖 ONNX Runtime

### ⚠️ 局限性与未支持项

| 项目 | 状态 | 说明 |
|---|---|---|
| **v2ProPlus 英文/日文等** | ❌ 本地不可用 | 文本本地化仅中文（`lang.contains("zh")`），其他语言回退 Python 前端（:9881） |
| **GPT-SoVITS v2（非 Pro）** | ⚠️ 部分支持 | AR/SoVITS 有模型，但**参考/文本特征仍需 Python 前端**（ref_model 仅 v2ProPlus 本地化） |
| **v3 / v4 模型** | ❌ 不支持 | 模型结构不同，未适配 |
| **GPU 推理** | ❌ 不支持 | 本项目为纯 CPU 设计 |
| **多说话人/多参考** | ⚠️ 有限 | 支持多参考音频拼接（`aux_ref_audio_paths`），但以单参考为验证主路径 |
| **参考音频格式** | 限定 | 48k/32k 单声道 wav，3~10 秒 |
| **流式实时性** | ⚠️ 需缓冲 | 生成速率略慢于播放（块间隔 ~1.2s vs 播放预算 0.96s），需 `PREBUFFER_MS≥1000` 保证流畅 |
| **平台** | 限定 | 分发包为 Windows x64；其他平台需自行编译 + 系统 onnxruntime |

> **重要**：`prompt_text`（参考音频对应的文本）必须提供且与音频内容一致，否则音质明显下降甚至缺字。模型必须转为 ONNX 格式（见「模型准备」），本仓库**不包含任何模型权重**。

## 编译

需要：**Rust toolchain**（stable）、[ONNX Runtime](https://github.com/microsoft/onnxruntime/releases) Windows x64 DLL（`onnxruntime.dll`，可用 pip 安装的 onnxruntime 中获取）。

```bash
# 1. 构建 release
cargo build --release

# 2. 准备 onnxruntime.dll（二选一）
#    方式 A：把 onnxruntime.dll 放到 exe 同目录
#    方式 B：设置环境变量
set ORT_DYLIB_PATH=C:\path\to\onnxruntime.dll
```

> 或直接使用分发包（`scripts/make_release.ps1` 可复现打包）：`dist/gpt_sovits_rs_release/` 已含 exe + dll + 开源模型，仅需放入你的模型。

## 运行

### 方式一：一键脚本（推荐）

`start_server.bat`（项目根）：用 release 程序 + 工作区模型启动。

```bat
start_server.bat
# 或
gpt_sovits_rs.exe v2ProPlus --models-dir models --verbose 1
```

### 方式二：手动

```bat
set AR_MODEL_P3=1          :: P3 优化模型（最快）
set AR_THREADS=8           :: AR 线程（=物理核数）
set SOVITS_THREADS=4       :: SoVITS 线程（带宽受限）
set RAYON_NUM_THREADS=4    :: rayon 池
set TTS_INSTANCES=1        :: 并发实例（每实例 ~4GB 内存）
set PREBUFFER_MS=1000      :: 流式预缓冲
gpt_sovits_rs.exe v2ProPlus --models-dir models
```

启动日志出现 `gpt_sovits_rs listening on http://127.0.0.1:9880` 即就绪。

### 调用

```bash
# 普通合成
curl -X POST http://127.0.0.1:9880/tts -H "Content-Type: application/json" -d '{
  "text": "你好，欢迎使用 GPT-SoVITS。",
  "ref_audio_path": "D:/ref_48k_mono.wav",
  "prompt_text": "参考音频对应的文本",
  "prompt_lang": "zh",
  "text_lang": "zh",
  "media_type": "wav"
}' -o out.wav

# 流式
curl -N -X POST http://127.0.0.1:9880/tts -H "Content-Type: application/json" -d '{
  "text": "这是一段流式语音合成的测试文本。",
  "ref_audio_path": "D:/ref_48k_mono.wav",
  "prompt_text": "参考音频对应的文本",
  "prompt_lang": "zh", "text_lang": "zh",
  "streaming_mode": true, "media_type": "wav"
}' -o stream.wav
```

> 参考音频要求 48k/32k 单声道 wav（3~10 秒）。`prompt_text` 必须与参考音频实际朗读内容一致，否则音质明显下降。

## 模型准备

你需要把 **GPT（AR）和 SoVITS 模型** 转为 ONNX 并放入 `models/`：

| 文件 | 说明 |
|---|---|
| `models/onnx/ar_prompt.onnx` | AR prompt 阶段 |
| `models/onnx/ar_step.onnx` | AR step 阶段（默认） |
| `models/onnx/ar_step_p3.onnx` | AR step 优化版（`AR_MODEL_P3=1`，推荐） |
| `models/onnx/sovits_decode.onnx` | SoVITS 解码 |
| `models/onnx/sovits_stream_prompt/step.onnx` | 流式拆图（流式必需） |
| `models/onnx/hubert/eres2net/bert_zh.onnx` | 开源特征模型（分发包已含） |

**从 PyTorch 权重导出 ONNX 的完整步骤见 [`docs/MODEL_CONVERSION.md`](docs/MODEL_CONVERSION.md)**（使用上游 `tools/onnx_export_v2pro.py`）。

> 大模型（>50MB）不入库：`models/onnx/*.onnx`、`models/g2pw/g2pW.onnx` 由你自行放置。开源特征模型（hubert/eres2net/bert_zh）可从分发包获取。

## 测试

```bash
# 纯文本前端对拍（jieba/分词/归一化/音素化/tokenizer）——需要 models/ 下的开源词典
cargo test --release --test norm_parity
cargo test --release --test jieba_parity
cargo test --release --test tokenizer_parity

# 需要 g2pW.onnx（606MB 开源模型，从 https://github.com/GitYCC/g2pW 获取后放 models/g2pw/）
cargo test --release --test g2pw_parity
cargo test --release --test chinese2_parity
```

- 保留的测试均为**纯文本处理对拍**（与具体模型无关），golden 数据在 `testdata/`。
- 依赖模型/快照的推理对拍测试（ar/sovits/stream/kv 等）已移入 `archive/tests/`，需自行准备模型后恢复。

## 调试

### 分级日志（`--verbose`）

```bash
gpt_sovits_rs.exe v2ProPlus --models-dir models --verbose 2
```

| 级别 | 输出 |
|---|---|
| 0（默认） | 仅错误/启动 |
| 1 | 请求级摘要（`[REQ]`/`[SPLIT]`/`[PERF]` 耗时/token/音频时长） |
| 2 | 阶段级（`[REF]`/`[TEXT]`/`[AR]`/`[SoVITS]`/`[STREAM]`/`[PACE]` 各阶段耗时与尺寸） |
| 3 | 详细级（完整请求参数、chunk 内部尺寸） |

### 常见排查

- **启动报错**：检查 `models/onnx/` 模型齐全、`onnxruntime.dll` 位置、内存（每实例 ~4GB）
- **输出缺字/截断**：确认 `prompt_text` 与参考音频一致；流式/非流式均已内置 AR 最小长度保护
- **`[REF-FAIL]` / `[TEXT-FAIL]`**：参考音频路径/格式或文本特征问题，日志会给出具体原因

## 文档索引

| 文档 | 内容 |
|---|---|
| [`docs/MODEL_CONVERSION.md`](docs/MODEL_CONVERSION.md) | PyTorch 权重 → ONNX 导出完整教程 |
| [`docs/PERFORMANCE_TUNING.md`](docs/PERFORMANCE_TUNING.md) | 性能优化路线（P0→P5）、线程调优、部署手册 |
| [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) | 架构与数据流 |
| [`docs/REFACTOR_VERIFICATION_PLAN.md`](docs/REFACTOR_VERIFICATION_PLAN.md) | 对拍验收标准（token/音频 parity） |
| [`docs/REFACTOR_NOTES.md`](docs/REFACTOR_NOTES.md) | 重构详细笔记 |

## 性能

### 与 Python CPU 模式对比

同文本（*"你好，我今年25岁，住在北京。今天气温20摄氏度，我买了3个苹果花了5块钱。"*）、同机器（16 逻辑核）、CPU 推理、3 次取平均：

| 实现 | 端到端耗时 | 加速比 |
|---|---|---|
| Python（`api.py` CPU，torch） | ~11.4s | 1.0× |
| **Rust（P3 优化 + 双线程流水线）** | **~6.2s** | **~1.85×** |

> 测试方法：两实现均用 HTTP 请求到完整 wav 的墙钟计时（同文本、同参考音频）。
> 注：Python 端为单请求串行；Rust 含 AR∥SoVITS 双线程流水线并行。

### 优化路线（AR 自回归，同模型）

| 阶段 | 关键改动 | AR 整段 | ms/token | vs 基线 |
|---|---|---|---|---|
| 基线 | 原始 3D KV | ~6092ms | 32.8 | — |
| P0/P1 | KV 原生布局（`ar_step_nkv.onnx`） | ~5918 | 31.8 | -3% |
| P3 | fused attention + 固定 KV（`ar_step_p3.onnx`） | ~4823 | 25.9 | -21% |
| P4 | FusedAttn rayon + 线程限流 | ~3780 | 20.3 | **-38%** |
| P5 | 启动预热 + 流水线线程平衡 | E2E 13.8→8.9s | — | -35% |

### 其他指标

- 流式首音频：~1.7s（`PREBUFFER_MS=1000` 时）
- 内存：单实例 ~4GB（全部模型常驻；`TTS_INSTANCES` 按倍数增加）
- 详细调优方法与线程矩阵见 [`docs/PERFORMANCE_TUNING.md`](docs/PERFORMANCE_TUNING.md)

## 许可

- 代码：**MIT**（见 [LICENSE](LICENSE)）
- 模型权重：**不随仓库分发**，由用户自备并遵守其各自许可
- 上游参考：[GPT-SoVITS](https://github.com/RVC-Boss/GPT-SoVITS)（MIT）
