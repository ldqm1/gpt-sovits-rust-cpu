import onnx
from onnx.utils import extract_model
import onnxruntime as ort
import numpy as np

SRC = r'E:\spirit\others\GPT-sovitis\gpt-sovits-rs\models\onnx\ar_step.onnx'
DST = r'E:\spirit\others\GPT-sovitis\gpt-sovits-rs\models\onnx\_probe_sub.onnx'
m = onnx.load(SRC)
g = m.graph

# 查 /Concat 输出名
cn = [n for n in g.node if n.name == '/Concat'][0]
concat_out = cn.output[0]
print('Concat output:', concat_out)
# 查 new frame 来源（/Slice_1_output_0 的上游）
frame_src = cn.input[1]
print('new frame tensor:', frame_src)

probe_outputs = [
    'k_0', 'v_0',
    concat_out,
    '/Reshape_1_output_0',
    '/Transpose_2_output_0',
    '/MatMul_1_output_0',
    '/Softmax_output_0',
    '/MatMul_2_output_0',
    '/Transpose_3_output_0',
    '/Reshape_3_output_0',
]
all_outputs = {n.output[0] for n in g.node}
missing = [o for o in probe_outputs if o not in all_outputs]
print('missing:', missing)
assert not missing, 'missing probe outputs'

all_inputs = [i.name for i in g.input]
extract_model(SRC, DST, input_names=all_inputs, output_names=probe_outputs, check_model=False)
print('extracted probe sub ->', DST, ' inputs kept:', len(all_inputs))

sess = ort.InferenceSession(DST, providers=['CPUExecutionProvider'])
# 用真实形状（L=299+p 实际 cur_len；探测用 L=351 与 profiler 一致）
L = 351
rng = np.random.default_rng(1)
feeds = {'token': np.array([[3]], dtype=np.int64), 'pos': np.array([175], dtype=np.int64)}
for i in range(24):
    feeds[f'in_k_{i}'] = rng.standard_normal((1, L, 512)).astype(np.float32)
    feeds[f'in_v_{i}'] = rng.standard_normal((1, L, 512)).astype(np.float32)

res = sess.run(probe_outputs, feeds)
golden = {}
for name, arr in zip(probe_outputs, res):
    golden[name] = arr
    print('%-28s shape=%s' % (name, list(arr.shape)))
# 保存 golden（供 P0.3 与改图后对比）
np.savez(r'E:\spirit\others\GPT-sovitis\gpt-sovits-rs\testcases\golden_kv0.npz',
         **{name.replace('/', '_').replace('.', '_'): arr for name, arr in golden.items()})
print('golden saved: testcases/golden_kv0.npz')