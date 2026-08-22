gpt-sovits-rs 独立 Rust 工作区

## 运行
1. ORT_DYLIB_PATH 指向 onnxruntime.dll（见原项目 runtime）
2. cargo run --release -- v2ProPlus  （启动 :9880）
3. ref_audio_path 用 testcases/ref_audio/ref_audio_48k_mono.wav（工作区内部路径）

## 数据布局
- models/onnx, models/onnx_v2 - ONNX 模型（大模型 git 排除，磁盘保留）
- models/g2pw - G2PW 模型 + 词表（g2pW.onnx 排除 git）
- models/jieba_export - jieba 词典 JSON（入库）
- models/golden - 测试 golden npz/json（入库）
- models/tokenizer - BERT tokenizer.json（入库）
- testcases - 参考音频 + 对拍 npz（入库，DEBUG_ar_sd.pt 排除）
- archive - 调试垃圾（大 onnx/pt，git 排除）

