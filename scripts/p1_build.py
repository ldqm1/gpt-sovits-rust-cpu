import onnx
from onnx import helper, numpy_helper, TensorProto
from onnx.utils import extract_model
import numpy as np

H, DH, MAXL = 16, 32, 2048
BASE = r'E:\spirit\others\GPT-sovitis\gpt-sovits-rs\models\onnx'
SRC_NKV = BASE + r'\ar_step_nkv.onnx'
FRAME = BASE + r'\ar_frame.onnx'
STEP1 = BASE + r'\ar_step_p1.onnx'

# ---------- run1：ar_frame.onnx（token,pos -> 48 帧 + 24 q） ----------
frame_outs = ([f'k_frame_reshape_{i}' for i in range(24)] +
              [f'v_frame_reshape_{i}' for i in range(24)] +
              ['/Transpose_output_0'] +
              [f'/Transpose_{4*i}_output_0' for i in range(1, 24)])
# 直接在原始 nkv 图上反向保活（extract_model 对"同时被内部消费的输出张量"会意外保留全图）
m0 = onnx.load(SRC_NKV)
g0 = m0.graph
all_o0 = {n.output[0] for n in g0.node}
miss = [o for o in frame_outs if o not in all_o0]
print('frame outs missing:', miss)

def reverse_keep(mx, output_names):
    prod = {}
    for n in mx.graph.node:
        for o in n.output:
            prod[o] = n
    alive_t = set(output_names)
    frontier = list(output_names)
    while frontier:
        t = frontier.pop()
        p = prod.get(t)
        if p is None:
            continue
        for ins in p.input:
            if ins not in alive_t:
                alive_t.add(ins)
                frontier.append(ins)
    return [n for n in mx.graph.node if any(o in alive_t for o in n.output)]

keep_n = reverse_keep(m0, frame_outs)
mf = onnx.ModelProto()
mf.ir_version = m0.ir_version
mf.graph.name = 'ar_frame'
mf.graph.node.extend(keep_n)
used = set()
for n in mf.graph.node:
    for x in n.input:
        used.add(x)
keep_in = [i for i in g0.input if i.name in used]
mf.graph.input.extend(keep_in)
# copy 相关 initializer
used_init = [t for t in g0.initializer if t.name in used]
mf.graph.initializer.extend(used_init)
onnx.save(mf, FRAME)
print('ar_frame onnx inputs:', [i.name for i in mf.graph.input], ' nodes:', len(mf.graph.node))
sp = None

# ---------- run2：ar_step_p1.onnx（in_k/in_v 固定 MAXL + q_i + cur_len -> logits） ----------
m = onnx.load(SRC_NKV)
g = m.graph

def producer(t):
    for n in g.node:
        if t in n.output: return n
    return None

# 1) graph inputs：in_k/in_v 固定 MAXL，加 q_i 与 cur_len，删 token/pos
new_inputs = []
for inp in g.input:
    if inp.name.startswith('in_k_'):
        i = int(inp.name[5:])
        del inp.type.tensor_type.shape.dim[:]
        for v in (1, H, DH, MAXL):
            d = inp.type.tensor_type.shape.dim.add(); d.dim_value = v
        new_inputs.append(inp)
    elif inp.name.startswith('in_v_'):
        i = int(inp.name[5:])
        del inp.type.tensor_type.shape.dim[:]
        for v in (1, H, MAXL, DH):
            d = inp.type.tensor_type.shape.dim.add(); d.dim_value = v
        new_inputs.append(inp)
    # token/pos 丢弃
# 加 q inputs（层 0..23）
for i in range(24):
    vi = helper.make_tensor_value_info(f'q_{i}', TensorProto.FLOAT, [1, H, 1, DH])
    new_inputs.append(vi)
# 加 cur_len（1D int64，供 Slice ends）
ci = helper.make_tensor_value_info('cur_len', TensorProto.INT64, [1])
new_inputs.append(ci)
del g.input[:]
g.input.extend(new_inputs)

# 2) 每层：Slice 前缀 + score/attn-out 输入重连
axes_k = numpy_helper.from_array(np.array([3], dtype=np.int64), name='axes_k')
axes_v = numpy_helper.from_array(np.array([2], dtype=np.int64), name='axes_v')
starts0 = numpy_helper.from_array(np.array([0], dtype=np.int64), name='starts0')
g.initializer.append(axes_k); g.initializer.append(axes_v); g.initializer.append(starts0)
for i in range(24):
    kp = helper.make_node('Slice', [f'in_k_{i}', 'starts0', 'cur_len', 'axes_k'], [f'k_prefix_{i}'], name=f'k_slice_p1_{i}')
    vp = helper.make_node('Slice', [f'in_v_{i}', 'starts0', 'cur_len', 'axes_v'], [f'v_prefix_{i}'], name=f'v_slice_p1_{i}')
    g.node.append(kp); g.node.append(vp)
    score = producer(f'/MatMul_{6*i+1}_output_0' if i > 0 else '/MatMul_1_output_0') or producer(f'/MatMul_{1}_output_0')
    attn = producer(f'/MatMul_{6*i+2}_output_0' if i > 0 else '/MatMul_2_output_0') or producer(f'/MatMul_{2}_output_0')
    # 修正：分数/attn MatMul 名
    score = next(n for n in g.node if n.name == ('/MatMul_1' if i == 0 else '/MatMul_%d' % (6*i+1)))
    attn = next(n for n in g.node if n.name == ('/MatMul_2' if i == 0 else '/MatMul_%d' % (6*i+2)))
    # q 位（input[0]原 /Transpose_{4i}_output_0）-> q_{i}
    score.input[0] = f'q_{i}'
    # K 位（input[1]原 k_{i}）-> k_prefix_{i}
    score.input[1] = f'k_prefix_{i}'
    # V 位（input[1]原 v_{i}）-> v_prefix_{i}
    attn.input[1] = f'v_prefix_{i}'

# 3) 输出仅 logits
keep_out = {o.name for o in g.output if o.name == 'logits'}
del g.output[:]
for o in all_o:
    pass
g.output.extend([o for o in m.graph.output if o.name == 'logits'][:1])

# 4) 反向可达清理（保活 logits + 图输入链；token/in_proj/Concat 自然删除）
alive = set(keep_out) | set(i.name for i in g.input)
frontier = list(keep_out)
while frontier:
    t = frontier.pop()
    p = producer(t)
    if p is None: continue
    for ins in p.input:
        if ins not in alive and producer(ins) is not None:
            alive.add(ins); frontier.append(ins)
new_nodes = [n for n in g.node if any(o in alive for o in n.output)]
g.ClearField('node'); g.node.extend(new_nodes)
# 清理残留图输出（已被删的 k_i/v_i 等）
ao = {o for n in g.node for o in n.output}
keep_out_final = [o for o in g.output if o.name in ao or o.name in alive]
del g.output[:]; g.output.extend(keep_out_final)
print('ar_step_p1 nodes:', len(g.node), 'inputs:', [i.name for i in g.input][:4], '...')
onnx.save(m, STEP1)
print('saved', STEP1)