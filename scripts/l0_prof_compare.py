import onnxruntime as ort
import numpy as np
import json
import glob

# 对比：旧子图 vs 新子图的 profiling（看 Transpose kernel 是否消失）
for tag, path in [('OLD', r'E:\spirit\others\GPT-sovitis\gpt-sovits-rs\models\onnx\_l0_sub3.onnx'),
                  ('NEW4D', r'E:\spirit\others\GPT-sovitis\gpt-sovits-rs\models\onnx\_l0_sub4.onnx')]:
    sess = ort.InferenceSession(path, providers=['CPUExecutionProvider'])
    # 开启 session profiling
    sess.enable_profiling()  # python API: 生效到 end_profiling
    L = 351
    rng = np.random.default_rng(11)
    feeds = {'token': np.array([[3]], dtype=np.int64), 'pos': np.array([175], dtype=np.int64)}
    data_k = rng.standard_normal((1, L, 512)).astype(np.float32)
    data_v = rng.standard_normal((1, L, 512)).astype(np.float32)
    rng2 = np.random.default_rng(99)
    for i in range(24):
        feeds[f'in_k_{i}'] = rng2.standard_normal((1, L, 512)).astype(np.float32)
        feeds[f'in_v_{i}'] = rng2.standard_normal((1, L, 512)).astype(np.float32)
    feeds['in_k_0'] = data_k
    feeds['in_v_0'] = data_v
    if tag == 'NEW4D':
        feeds['in_k_0'] = data_k.reshape(L, 16, 32).transpose(1, 2, 0)[None].astype(np.float32)
        feeds['in_v_0'] = data_v.reshape(L, 16, 32).transpose(1, 0, 2)[None].astype(np.float32)
    # 预热 + 多次运行
    outs = sess.get_outputs()
    out_names = [o.name for o in outs]
    for _ in range(3):
        sess.run(out_names, feeds)
    prof = sess.end_profiling()
    data = json.load(open(prof))
    from collections import Counter
    ops = Counter()
    dur = {}
    for e in data:
        if e.get('cat') != 'Node':
            continue
        nm = e.get('name', '')
        if not nm.endswith('_kernel_time'):
            continue
        op = (e.get('args') or {}).get('op_name', '?')
        ops[op] += 1
        dur[op] = dur.get(op, 0.0) + e.get('dur', 0.0)
    print('=== %s 单次推理 kernel 时间（us）===' % tag)
    for op, us in sorted(dur.items(), key=lambda x: -x[1]):
        print('  %-22s x%-4d %8.0f us' % (op, ops[op], us))
    try:
        import os
        os.remove(prof)
    except Exception:
        pass