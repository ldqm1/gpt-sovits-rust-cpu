# PowerShell 打包脚本：生成可分发的 release 包
# 用法：pwsh scripts/make_release.ps1 [-OutDir ..\dist]
# 说明：
#   - 包含：exe + onnxruntime.dll + 开源基础模型（hubert/extract_latent/eres2net/bert_zh/g2pw/jieba/tokenizer）
#   - 排除：用户私有 GPT/SoVITS 模型（ar_*.onnx / sovits_*.onnx）、测试数据、探针模型、golden 等
#   - 用户模型目录保留空占位 + README 说明

param(
    [string]$OutDir = "..\dist\gpt_sovits_rs_release"
)

$ErrorActionPreference = "Stop"
$root = Split-Path $PSScriptRoot -Parent
$out = if ([System.IO.Path]::IsPathRooted($OutDir)) { $OutDir } else { Join-Path (Split-Path $root -Parent) $OutDir }

Write-Host "== 打包 release -> $out =="

# 1) 确保已构建
if (-not (Test-Path (Join-Path $root "target\release\gpt_sovits_rs.exe"))) {
    Write-Host "未找到 release exe，请先运行: cargo build --release"
    exit 1
}

# 2) 清空并重建目录
if (Test-Path $out) { Remove-Item $out -Recurse -Force }
New-Item -ItemType Directory -Force -Path $out | Out-Null

# 3) exe + onnxruntime.dll（从 python runtime 复制；用户也可自行放置 onnxruntime.dll）
Copy-Item (Join-Path $root "target\release\gpt_sovits_rs.exe") $out
$ort_src = "E:\spirit\others\GPT-Sovitis\GPT-SoVITS-v2pro-20250604\runtime\Lib\site-packages\onnxruntime\capi\onnxruntime.dll"
if (Test-Path $ort_src) {
    Copy-Item $ort_src (Join-Path $out "onnxruntime.dll")
    Write-Host "  已复制 onnxruntime.dll"
} else {
    Write-Host "  [警告] 未找到 onnxruntime.dll，用户需自行放置到 exe 同目录"
}

# 4) 开源基础模型
$dirs = @(
    @{ src = "models\g2pw";        dst = "models\g2pw" },
    @{ src = "models\jieba_export"; dst = "models\jieba_export" },
    @{ src = "models\tokenizer";   dst = "models\tokenizer" }
)
foreach ($d in $dirs) {
    $s = Join-Path $root $d.src
    if (Test-Path $s) {
        Copy-Item $s (Join-Path $out $d.dst) -Recurse
        Write-Host "  复制 $($d.src)"
    } else {
        Write-Host "  [警告] 缺少 $($d.src)"
    }
}
# onnx 开源模型（显式白名单，排除用户私有与探针）
$onnx_src = Join-Path $root "models\onnx"
$onnx_dst = Join-Path $out "models\onnx"
New-Item -ItemType Directory -Force -Path $onnx_dst | Out-Null
foreach ($f in @("hubert.onnx", "extract_latent.onnx", "eres2net.onnx", "bert_zh.onnx")) {
    $s = Join-Path $onnx_src $f
    if (Test-Path $s) {
        Copy-Item $s (Join-Path $onnx_dst $f)
        Write-Host "  复制 models/onnx/$f"
    } else {
        Write-Host "  [警告] 缺少 models/onnx/$f"
    }
}

# 5) 用户模型占位目录（README 说明放置位置）
New-Item -ItemType Directory -Force -Path (Join-Path $out "models\onnx") | Out-Null
New-Item -ItemType Directory -Force -Path (Join-Path $out "models\onnx_v2") | Out-Null

# 6) 写 README
$readme = @'
# GPT-SoVITS-RS（Rust 推理服务，CPU）

用 Rust + ONNX Runtime 实现 GPT-SoVITS v2/v2ProPlus 的纯 CPU 推理服务。
本包为 **可运行分发包**：已含全部开源基础模型，只需放入你自己的 GPT/SoVITS 模型即可使用。

## 目录结构

```
gpt_sovits_rs_release/
├── gpt_sovits_rs.exe        # 推理服务（Rust release 构建）
├── onnxruntime.dll          # ONNX Runtime（Windows x64）
├── models/
│   ├── g2pw/                # ✅ 已含（开源，G2PW 中文拼音）
│   ├── jieba_export/        # ✅ 已含（开源，jieba 分词词典）
│   ├── tokenizer/           # ✅ 已含（开源，BERT tokenizer）
│   └── onnx/
│       ├── hubert.onnx      # ✅ 已含（开源，参考音频特征）
│       ├── extract_latent.onnx # ✅ 已含（开源）
│       ├── eres2net.onnx    # ✅ 已含（开源，声纹特征）
│       ├── bert_zh.onnx     # ✅ 已含（开源，中文 BERT）
│       ├── ar_prompt.onnx   # ❌ 需自行放置（你的 GPT 模型）
│       ├── ar_step_p3.onnx  # ❌ 需自行放置（优化版 GPT 步模型，见下）
│       └── sovits_decode.onnx # ❌ 需自行放置（你的 SoVITS 模型）
```

> `onnxruntime.dll` 若不在同目录，也可通过环境变量 `ORT_DYLIB_PATH` 指向任意位置的 onnxruntime.dll。

## 快速开始（3 步）

1. **放入你的模型**（默认 v2ProPlus，`models/onnx/` 下）：
   - `ar_prompt.onnx` —— GPT 的 prompt 阶段模型
   - `ar_step_p3.onnx` —— GPT 的 step 阶段模型（**性能优化版**，见下方"模型变体"；也可用 `ar_step.onnx`）
   - `sovits_decode.onnx` —— SoVITS 解码模型
2. **启动**：
   ```bat
   gpt_sovits_rs.exe v2ProPlus
   ```
3. **调用**（HTTP API，默认 `http://127.0.0.1:9880`）：

   普通（非流式）：
   ```bash
   curl -X POST http://127.0.0.1:9880/tts -H "Content-Type: application/json" -d '{
     "text": "你好，欢迎使用 GPT-SoVITS。",
     "ref_audio_path": "D:/ref.wav",
     "prompt_text": "参考音频对应的文本，必须提供",
     "text_lang": "zh",
     "media_type": "wav"
   }'
   ```

   流式：
   ```bash
   curl -N -X POST http://127.0.0.1:9880/tts -H "Content-Type: application/json" -d '{
     "text": "这是一段流式语音合成的测试文本。",
     "ref_audio_path": "D:/ref.wav",
     "prompt_text": "参考音频对应的文本，必须提供",
     "text_lang": "zh",
     "streaming_mode": true,
     "media_type": "wav"
   }'
   ```

## 模型变体（三态开关）

本项目对 GPT 的 step 模型做了性能优化（P0→P3 迭代，AR 生成 -38%）：

| 开关环境变量 | 使用的模型 | 说明 |
|---|---|---|
| （默认） | `ar_step.onnx` | 原始模型（3D KV 布局） |
| `AR_MODEL_NKV=1` | `ar_step_nkv.onnx` | 原生 KV 布局（bitwise 等价） |
| `AR_MODEL_P3=1` | `ar_step_p3.onnx` | **推荐**：fused attention + 固定 KV（最快，~20ms/token） |

启动时设环境变量即可：
```bat
set AR_MODEL_P3=1
gpt_sovits_rs.exe v2ProPlus
```

**模型转换脚本**在源码仓库 `scripts/` 下（需 Python onnx 环境），可将原始 `ar_step.onnx` 生成 `ar_step_nkv.onnx` / `ar_step_p3.onnx`。

## 性能配置（可选，按你的 CPU 核数调）

| 环境变量 | 推荐 | 说明 |
|---|---|---|
| `AR_THREADS` | 8 | AR step 线程数（计算密集，吃线程） |
| `SOVITS_THREADS` | 4 | SoVITS 线程数（带宽受限，4 已够） |
| `RAYON_NUM_THREADS` | 4 | 全局 rayon 池（FusedAttn + SOLA） |
| `PREBUFFER_MS` | 1000 | 流式预缓冲（越小首音频越快，<1000 可能卡顿） |
| `TTS_INSTANCES` | 2 | 并发模型实例数（1~4） |

启动示例（16 核机器）：
```bat
set AR_MODEL_P3=1
set AR_THREADS=8
set SOVITS_THREADS=4
set RAYON_NUM_THREADS=4
gpt_sovits_rs.exe v2ProPlus
```

## 模型与许可说明

- **已包含的开源模型**：hubert（CNHubert）、extract_latent、eres2net、bert_zh（chinese-roberta-wwm-ext-large）、g2pw、jieba、tokenizer —— 均来自开源项目，遵循各自原始许可。
- **未包含（需自备）**：GPT（`ar_prompt/ar_step*`）与 SoVITS（`sovits_*`）模型 —— 这些是你的训练/下载成果，因版权原因不随包分发。
- **v2 模型**：如使用 GPT-SoVITS v2，模型放 `models/onnx_v2/`，启动参数 `gpt_sovits_rs.exe v2`。

## API 参数

| 字段 | 说明 | 默认 |
|---|---|---|
| `text` | 合成文本（必填） | - |
| `ref_audio_path` | 参考音频 48k/32k 单声道 wav（必填） | - |
| `prompt_text` | 参考音频对应的文本（**强烈建议提供**，缺失时质量会明显下降） | "" |
| `text_lang` | 文本语言（zh/en/ja） | zh |
| `streaming_mode` | 是否流式 | false |
| `media_type` | wav / aac / ogg / raw | wav |
| `speed_factor` | 语速（0.5~2.0） | 1.0 |
| `top_k` / `top_p` / `temperature` | 采样参数 | 5 / 1.0 / 1.0 |
| `seed` | 随机种子（>=0 固定） | -1（随机） |
| `text_split_method` | cut0（不切分）/ cut5（按标点切段） | cut5 |

## 常见问题

- **启动报找不到模型**：检查 `models/onnx/` 下是否有 `ar_prompt.onnx`、`ar_step*.onnx`、`sovits_decode.onnx`（v2ProPlus）或 `models/onnx_v2/`（v2）。
- **输出音质差 / 缺字**：确认传了 `prompt_text`（必须等于参考音频实际朗读的文本）。
- **想用原始模型跑**：不设 `AR_MODEL_P3`，用 `ar_step.onnx` 即可（慢约 60%）。
- **Linux/macOS**：需自行编译（见源码仓库 README），onnxruntime 用系统安装版。
'@
$readmePath = Join-Path $out "README.md"
if (Test-Path $readmePath) {
    Write-Host "  README.md 已存在，保留现有版本（不覆盖）"
} else {
    Set-Content -Path $readmePath -Value $readme -Encoding UTF8
    Write-Host "  已写 README.md"
}

# 7) 用户模型放置说明（放 onnx 目录里的说明文件）
$model_readme = @'
# 用户模型放置说明

把以下模型放到本目录（默认 v2ProPlus）：

必需：
  ar_prompt.onnx         GPT prompt 阶段（~304 MB）
  ar_step.onnx 或 ar_step_p3.onnx   GPT step 阶段（~300 MB）
  sovits_decode.onnx     SoVITS 解码（~322 MB）

可选（性能优化）：
  ar_step_nkv.onnx       原生 KV 布局（AR_MODEL_NKV=1）
  ar_step_p3.onnx        fused attention 版（AR_MODEL_P3=1，推荐）

v2 版本放 ../onnx_v2/ 目录。

生成优化模型的脚本在源码 scripts/ 目录（build_nkv_step.py / build_step_p3.py）。
'@
Set-Content -Path (Join-Path $onnx_dst "README_放模型到这里.md") -Value $model_readme -Encoding UTF8

# 8) 汇总
Write-Host ""
Write-Host "== 打包完成 =="
$total = (Get-ChildItem $out -Recurse -File | Measure-Object -Property Length -Sum).Sum / 1MB
Write-Host "输出目录: $out"
Write-Host "总大小: $([math]::Round($total,1)) MB"
Get-ChildItem $out -Recurse -File | ForEach-Object { $_.FullName.Substring($out.Length+1) } | Sort-Object