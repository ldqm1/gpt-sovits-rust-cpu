@echo off
REM ============================================================
REM  GPT-SoVITS-RS Server Launcher (workspace root)
REM  Uses release package (exe + onnxruntime.dll) and points
REM  --models-dir to this workspace's models/ directory.
REM  Usage: double-click this file, or run start_server.bat
REM ============================================================

REM ---------- locate dirs ----------
set "ROOT=%~dp0"
cd /d "%ROOT%"

REM ---------- release location (default ..\dist\gpt_sovits_rs_release) ----------
set "RELEASE_DIR=%ROOT%..\dist\gpt_sovits_rs_release"
if not exist "%RELEASE_DIR%\gpt_sovits_rs.exe" (
    echo [ERROR] release exe not found: %RELEASE_DIR%\gpt_sovits_rs.exe
    echo         Build/package first, or edit RELEASE_DIR in this script.
    pause & exit /b 1
)

REM ---------- workspace models check ----------
if not exist "%ROOT%models\onnx\ar_prompt.onnx" (
    echo [ERROR] missing model: %ROOT%models\onnx\ar_prompt.onnx
    pause & exit /b 1
)
if not exist "%ROOT%models\onnx\sovits_decode.onnx" (
    echo [ERROR] missing model: %ROOT%models\onnx\sovits_decode.onnx
    pause & exit /b 1
)

REM ---------- ONNX Runtime DLL (from release) ----------
set "ORT_DYLIB_PATH=%RELEASE_DIR%\onnxruntime.dll"
if not exist "%ORT_DYLIB_PATH%" (
    echo [ERROR] onnxruntime.dll not found: %ORT_DYLIB_PATH%
    pause & exit /b 1
)

REM ---------- threads ----------
set AR_THREADS=8
set SOVITS_THREADS=4
set RAYON_NUM_THREADS=4

REM ---------- model variant (P3 default, fastest) ----------
set AR_MODEL_P3=1
REM set AR_MODEL_NKV=1

REM ---------- concurrency / streaming ----------
set TTS_INSTANCES=1
set PREBUFFER_MS=1000
set VERSION=v2ProPlus

echo.
echo ============================================
echo  GPT-SoVITS-RS starting
echo  Workspace: %ROOT%
echo  Release  : %RELEASE_DIR%
echo  Version  : %VERSION%   P3: %AR_MODEL_P3%
echo ============================================
echo.

REM run from release dir (exe finds onnxruntime.dll beside itself); models via --models-dir
cd /d "%RELEASE_DIR%"
"%RELEASE_DIR%\gpt_sovits_rs.exe" %VERSION% --models-dir "%ROOT%models"

if errorlevel 1 (
    echo.
    echo [ERROR] failed to start. Check:
    echo   1. models\onnx\ has required models
    echo   2. RELEASE_DIR points to the release package
    echo   3. enough memory (~4GB per instance)
    pause
)
