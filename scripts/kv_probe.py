import onnx
from onnx import numpy_helper
from onnx.utils import extract_model
import numpy as np

SRC = r'E:\spirit\others\GPT-sovitis\gpt-sovits-rs\models\onnx\ar_step.onnx'
DST = r'E:\spirit\others\GPT-sovitis\gpt-sovits-rs\models\onnx\ar_step_kv0_probe.onnx'
m = onnx.load(SRC)
g = m.graph

# 第 0 层 KV 路径关键中间张量（从探针输出拿名字）
probe_outputs = [
    'k_0', 'v_0',
    '/Concat_output_0',        # in_k_0 拼新帧后的完整 KV
    '/Reshape_1_output_0',
    '/Transpose_2_output_0',
    '/MatMul_1_output_0',
    '/Softmax_output_0',
    '/MatMul_2_output_0',
    '/Transpose_3_output_0',
    '/Reshape_3_output_0',
]
# 校验这些输出在图中存在
all_outputs = {n.output[0] for n in g.node}
ok = [o for o in probe_outputs if o in all_outputs]
missing = [o for o in probe_outputs if o not in all_outputs]
print('probe outputs present:', len(ok), ' missing:', missing)

try:
    extract_model(SRC, DST, input_names=[], output_names=probe_outputs, check_model=False)
    print('extracted ->', DST)
except Exception as e:
    print('extract failed (需指定输入):', e)

# 用 onnxruntime 跑 probe 模型，抓形状与数值
import onnxruntime as ort
sess = ort.InferenceSession(SRC, providers=['CPUExecutionProvider'])
L = 351
feeds = {'token': np.array([[1]], dtype=np.int64), 'pos': np.array([150], dtype=np.int64)}
for i in range(24):
    feeds[f'in_k_{i}'] = np.random.default_rng(42 + i).standard_normal((1, L, 512)).astype(np.float32)
    feeds[f'in_v_{i}'] = np.random.default_rng(240 + i).standard_normal((1, L, 512)).astype(np.float32)
try:
    res = sess.run(probe_outputs, feeds)
    for name, arr in zip(probe_outputs, res):
        print('%-24s shape=%s' % (name, list(arr.shape)))
except Exception as e:
    print('probe run error:', e)
    # 兜底：只请求图输出 k_0/v_0 + 前几个中间（若失败则说明中间输出不支持，改用 extract_model 子图跑）