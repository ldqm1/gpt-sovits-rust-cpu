@echo off
chcp 65001 >nul
REM ============================================================
REM  GPT-SoVITS-RS 启动脚本（GPT-sovitis 根版）
REM  用途：用 release 分发包的程序 + onnxruntime.dll 启动服务，
REM        模型通过 --models-dir 直接指向工作区 gpt-sovits-rs\models
REM        （release 只含开源模型，用户私有 GPT/SoVITS 模型从工作区加载，
REM          无需复制、无需软链接）。
REM  用法：双击本文件，或命令行运行 start_server.bat
REM ============================================================

REM ---------- 定位目录 ----------
set "BASE=%~dp0"
set "RELEASE=%BASE%dist\gpt_sovits_rs_release"
set "MODELS=%BASE%gpt-sovits-rs\models"
cd /d "%BASE%"

REM ---------- 检查 release 程序 ----------
if not exist "%RELEASE%\gpt_sovits_rs.exe" (
    echo [错误] 未找到 release 程序：%RELEASE%\gpt_sovits_rs.exe
    echo        请先运行 gpt-sovits-rs\scripts\make_release.ps1 打包。
    pause & exit /b 1
)
if not exist "%RELEASE%\onnxruntime.dll" (
    echo [错误] 未找到 %RELEASE%\onnxruntime.dll
    pause & exit /b 1
)

REM ---------- 检查工作区模型（用户私有） ----------
set "ONNX=%MODELS%\onnx"
if not exist "%ONNX%\ar_prompt.onnx" (
    echo [错误] 缺少 %ONNX%\ar_prompt.onnx
    pause & exit /b 1
)
if not exist "%ONNX%\sovits_decode.onnx" (
    echo [错误] 缺少 %ONNX%\sovits_decode.onnx
    pause & exit /b 1
)
if not exist "%ONNX%\bert_zh.onnx" (
    echo [提示] 工作区缺 bert_zh.onnx，将回退 Python 文本前端（不推荐）
)

REM ---------- ONNX Runtime DLL（release 自带） ----------
set "ORT_DYLIB_PATH=%RELEASE%\onnxruntime.dll"

REM ---------- 线程配置 ----------
set AR_THREADS=8
set SOVITS_THREADS=4
set RAYON_NUM_THREADS=4

REM ---------- 模型选择（P3 最优，可注释） ----------
set AR_MODEL_P3=1
REM set AR_MODEL_NKV=1

REM ---------- 并发 / 流式 ----------
set TTS_INSTANCES=1
set PREBUFFER_MS=1000
set VERSION=v2ProPlus

echo.
echo ============================================
echo  GPT-SoVITS-RS 启动
echo  Release : %RELEASE%
echo  模型目录: %MODELS%  （--models-dir）
echo  版本    : %VERSION%   P3: %AR_MODEL_P3%
echo ============================================
echo.

REM 在 release 目录运行（exe 同目录找 onnxruntime.dll）；模型用 --models-dir
cd /d "%RELEASE%"
"%RELEASE%\gpt_sovits_rs.exe" %VERSION% --models-dir "%MODELS%"

if errorlevel 1 (
    echo.
    echo [错误] 启动失败。请检查：
    echo   1. 工作区模型是否齐全（见上方检查）
    echo   2. 内存是否充足（约需 4GB/实例）
    pause
)
