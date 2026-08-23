import onnx
from onnx import numpy_helper
import onnxruntime as ort
import numpy as np

SRC = r'E:\spirit\others\GPT-sovitis\gpt-sovits-rs\models\onnx\ar_step.onnx'
m = onnx.load(SRC)
g = m.graph
init = {i.name: numpy_helper.to_array(i) for i in g.initializer}

def astr(n):
    parts = []
    for a in n.attribute:
        if a.type == onnx.AttributeProto.INTS: parts.append('%s=%s' % (a.name, list(a.ints)))
        elif a.type == onnx.AttributeProto.INT: parts.append('%s=%d' % (a.name, a.i))
        elif a.type == onnx.AttributeProto.TENSOR:
            arr = numpy_helper.to_array(a.t)
            if arr.size < 24: parts.append('%s=%s' % (a.name, arr.tolist()))
    return ' '.join(parts)

# 第 0 层 K/V 相关节点全集
l0_names = {'/Slice_1','/Slice_2','/Slice','/MatMul_output_0','/Add_1','/Concat','/Concat_1','/Reshape_1','/Reshape_2','/Transpose_2','/Transpose_1','/Transpose'}
l0 = [n for n in g.node if n.name in l0_names]
print('=== 第 0 层 in_proj / 帧路径节点 ===')
for n in l0:
    ins = ', '.join(x[:24] + ('=init' if x in init else '') for x in n.input)
    print('%-22s %-10s in=[%s] %s' % (n.name[:22], n.op_type, ins, astr(n)))

# in_proj 输入来源 + 权重形状
matmul0 = [n for n in g.node if n.name == '/MatMul_output_0'][0]
print()
print('in_proj MatMul 输入:', matmul0.input)
for x in matmul0.input:
    if x in init: print('  weight %s shape=%s' % (x, init[x].shape))
# in_proj 第一个输入（hidden 来源）
first_in = matmul0.input[0]
print('in_proj 上游 tensor:', first_in[:40])

# onnxruntime 运行时抓 in_proj 输出 / Slice 输出形状（用形状探针，中间输出不行 -> 用 extract 子图）
from onnx.utils import extract_model
probe = ['/MatMul_output_0', '/Add_1_output_0', '/Slice_1_output_0', '/Slice_output_0']
if any(n.name == '/Slice_2' for n in g.node):
    probe.append('/Slice_2_output_0')
DST = r'E:\spirit\others\GPT-sovitis\gpt-sovits-rs\models\onnx\_probe_frames.onnx'
all_in = [i.name for i in g.input]
try:
    extract_model(SRC, DST, input_names=all_in, output_names=probe, check_model=False)
    sess = ort.InferenceSession(DST, providers=['CPUExecutionProvider'])
    L = 351
    rng = np.random.default_rng(7)
    feeds = {'token': np.array([[3]], dtype=np.int64), 'pos': np.array([175], dtype=np.int64)}
    for i in range(24):
        feeds[f'in_k_{i}'] = rng.standard_normal((1, L, 512)).astype(np.float32)
        feeds[f'in_v_{i}'] = rng.standard_normal((1, L, 512)).astype(np.float32)
    res = sess.run(probe, feeds)
    for name, arr in zip(probe, res):
        print('%-26s shape=%s' % (name, list(arr.shape)))
except Exception as e:
    print('probe error:', e)