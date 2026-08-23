@echo off
chcp 65001 >nul
REM ============================================================
REM  GPT-SoVITS-RS 服务端启动脚本（项目根版）
REM  用途：用 release 分发包里的程序（exe + onnxruntime.dll），
REM        模型直接使用本工作区的 models/（已含全部模型）。
REM  用法：双击本文件，或命令行运行 start_server.bat
REM ============================================================

REM ---------- 定位目录 ----------
REM 本脚本所在目录 = 项目根（gpt-sovits-rs）
set "ROOT=%~dp0"
cd /d "%ROOT%"

REM ---------- release 包位置（默认 dist\gpt_sovits_rs_release，可改） ----------
set "RELEASE_DIR=%ROOT%..\dist\gpt_sovits_rs_release"
if not exist "%RELEASE_DIR%\gpt_sovits_rs.exe" (
    echo [错误] 未找到 release 程序：%RELEASE_DIR%\gpt_sovits_rs.exe
    echo        请先构建并打包，或修改本脚本中的 RELEASE_DIR。
    pause & exit /b 1
)

REM ---------- 模型检查（用工作区 models/） ----------
if not exist "%ROOT%models\onnx\ar_prompt.onnx" (
    echo [错误] 缺少模型：%ROOT%models\onnx\ar_prompt.onnx
    echo        请把 GPT/SoVITS 模型放入 models\onnx\ 下。
    pause & exit /b 1
)
if not exist "%ROOT%models\onnx\sovits_decode.onnx" (
    echo [错误] 缺少模型：%ROOT%models\onnx\sovits_decode.onnx
    pause & exit /b 1
)

REM ---------- ONNX Runtime DLL（用 release 包里的） ----------
set "ORT_DYLIB_PATH=%RELEASE_DIR%\onnxruntime.dll"
if not exist "%ORT_DYLIB_PATH%" (
    echo [错误] 未找到 %ORT_DYLIB_PATH%
    pause & exit /b 1
)

REM ---------- 线程配置（按你的 CPU 核数） ----------
set AR_THREADS=8
set SOVITS_THREADS=4
set RAYON_NUM_THREADS=4

REM ---------- 模型选择（三态，默认 P3 最优） ----------
REM 注释掉下面这行则用原始 ar_step.onnx（慢约 60%）
set AR_MODEL_P3=1
REM set AR_MODEL_NKV=1

REM ---------- 并发实例数（1~4，每实例 ~4GB 内存） ----------
set TTS_INSTANCES=1

REM ---------- 流式预缓冲（毫秒）：越小首音频越快，<1000 可能卡顿 ----------
set PREBUFFER_MS=1000

REM ---------- 版本：v2ProPlus（默认）/ v2 ----------
set VERSION=v2ProPlus

echo.
echo ============================================
echo  GPT-SoVITS-RS 启动中
echo  工作区: %ROOT%
echo  Release: %RELEASE_DIR%
echo  版本: %VERSION%   P3: %AR_MODEL_P3%   AR线程: %AR_THREADS%   SoVITS线程: %SOVITS_THREADS%
echo ============================================
echo.

REM 在项目根运行：模型自动用工作区 models/，dll 用 release 的
"%RELEASE_DIR%\gpt_sovits_rs.exe" %VERSION%

if errorlevel 1 (
    echo.
    echo [错误] 启动失败。请检查：
    echo   1. models\onnx\ 下模型是否齐全
    echo   2. RELEASE_DIR 是否指向 release 包
    echo   3. 内存是否充足（约需 4GB/实例）
    pause
)
