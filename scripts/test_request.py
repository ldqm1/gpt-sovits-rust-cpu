# -*- coding: utf-8 -*-
"""
GPT-SoVITS-RS 测试脚本（根目录版，开箱即用）
- 默认使用项目内参考音频，无需改任何路径
- 普通模式 / 流式模式 / 自定义文本
- 校验 HTTP 状态 + wav 有效性 + 音频时长

用法:
    python test_request.py                    # 普通 + 流式（项目内音频）
    python test_request.py --stream           # 仅流式
    python test_request.py --text "自定义文本"
    python test_request.py --ref D:/my_ref.wav --prompt "参考文本"
    python test_request.py --base http://127.0.0.1:9880
"""
import argparse, json, os, sys, time, io, wave
import requests

# 项目内默认资源（相对于本脚本所在目录）
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
REF_AUDIO_DEFAULT = os.path.join(BASE_DIR, "gpt-sovits-rs", "testcases", "ref_audio", "ref_audio_48k_mono.wav")
PROMPT_DEFAULT = "这里的街道那么漂亮，还有大大的圣诞树，言叶都是第一次见到呢"
TEXT_DEFAULT = "你好，我今年25岁，住在北京。今天气温20摄氏度，我买了3个苹果花了5块钱。"
STREAM_TEXT_DEFAULT = "这是一段流式语音合成的测试文本，用来测量首个音频块的输出时间。"

def check_wav(data, label):
    """校验 wav：44 字节头 + RIFF/WAVE 魔数 + dataSize"""
    if len(data) < 44:
        print(f"  [错误] {label} 不是有效 wav（仅 {len(data)} 字节）")
        return False
    if data[0:4] != b"RIFF" or data[8:12] != b"WAVE":
        print(f"  [错误] {label} 缺少 RIFF/WAVE 魔数")
        return False
    data_size = int.from_bytes(data[40:44], "little")
    actual = len(data) - 44
    if data_size == 0xFFFFFFFF:
        print(f"  [提示] {label} 为流式 wav（dataSize=0xFFFFFFFF 占位），实际 data {actual} 字节")
    elif data_size != actual:
        print(f"  [警告] {label} dataSize 头={data_size} 实际={actual}（可能被截断）")
    # 非零样本检查
    nonzero = sum(1 for i in range(44, min(len(data), 44 + 40000), 2)
                  if data[i] != 0 or data[i + 1] != 0)
    if nonzero == 0:
        print(f"  [错误] {label} 前 40KB 无有效音频样本（全零）")
        return False
    dur = actual / 64000.0
    print(f"  [OK] {label}: {actual} 字节 ≈ {dur:.2f}s（32kHz 单声道 16bit）")
    return True

def send(url, body, stream):
    if stream:
        r = requests.post(url, json=body, timeout=600, stream=True)
        first = None
        t0 = time.perf_counter()
        data = bytearray()
        for chunk in r.iter_content(chunk_size=65536):
            if chunk:
                if first is None:
                    first = time.perf_counter() - t0
                data.extend(chunk)
        dt = time.perf_counter() - t0
        return r, bytes(data), dt, first
    t0 = time.perf_counter()
    r = requests.post(url, json=body, timeout=600)
    dt = time.perf_counter() - t0
    return r, r.content, dt, None

def main():
    ap = argparse.ArgumentParser(description="GPT-SoVITS-RS 测试（项目内音频）")
    ap.add_argument("--base", default="http://127.0.0.1:9880")
    ap.add_argument("--ref", default=REF_AUDIO_DEFAULT, help=f"参考音频（默认项目内: {REF_AUDIO_DEFAULT}）")
    ap.add_argument("--prompt", default=PROMPT_DEFAULT, help="参考音频对应文本")
    ap.add_argument("--text", default="", help="自定义正文（默认用两个内置文本）")
    ap.add_argument("--stream", action="store_true", help="仅流式模式")
    ap.add_argument("--out", default="", help="输出目录（默认脚本所在目录）")
    args = ap.parse_args()

    if not os.path.exists(args.ref):
        print(f"[错误] 参考音频不存在: {args.ref}")
        sys.exit(1)

    url = args.base + "/tts"
    out_dir = args.out or BASE_DIR
    os.makedirs(out_dir, exist_ok=True)

    def make_body(text, stream):
        return {
            "text": text, "text_lang": "zh", "prompt_lang": "zh",
            "ref_audio_path": args.ref, "prompt_text": args.prompt,
            "media_type": "wav", "streaming_mode": stream,
            "text_split_method": "cut5",
            "top_k": 5, "top_p": 1.0, "temperature": 1.0, "repetition_penalty": 1.35,
        }

    print(f"== 服务: {url}")
    print(f"== 参考音频: {args.ref}")
    print(f"== 提示文本: {args.prompt}")
    print()

    # 预热/就绪检查
    try:
        r0 = requests.post(url, json=make_body("你好。", False), timeout=120)
        if r0.status_code != 200:
            print(f"[错误] 服务就绪检查失败 HTTP {r0.status_code}: {r0.text[:200]}")
            sys.exit(1)
    except requests.exceptions.ConnectionError:
        print("[错误] 无法连接服务。请先运行 start_server.bat 启动服务。")
        sys.exit(1)

    tests = []
    if args.stream:
        tests.append(("stream", args.text or STREAM_TEXT_DEFAULT, True))
    elif args.text:
        tests.append(("normal", args.text, False))
    else:
        tests.append(("normal", TEXT_DEFAULT, False))
        tests.append(("stream", STREAM_TEXT_DEFAULT, True))

    for name, text, stream in tests:
        print(f"== {name} 模式 {'(流式)' if stream else ''}: {text[:40]}...")
        body = make_body(text, stream)
        try:
            r, data, dt, first = send(url, body, stream)
        except Exception as e:
            print(f"  [失败] {e}")
            continue
        if r.status_code != 200:
            print(f"  [失败] HTTP {r.status_code}: {data[:300]}")
            continue
        if stream and first is not None:
            print(f"  首音频输出: {first:.3f}s")
        print(f"  请求耗时: {dt:.3f}s")
        out = os.path.join(out_dir, f"{name}_out.wav")
        with open(out, "wb") as f:
            f.write(data)
        print(f"  已保存: {out}")
        check_wav(data, name)
        print()

    print("== 完成 ==")

if __name__ == "__main__":
    main()
