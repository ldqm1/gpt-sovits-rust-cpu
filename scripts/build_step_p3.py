import onnx
from onnx import helper, numpy_helper, TensorProto
import numpy as np

H, DH, MAXL = 16, 32, 2048
BASE = r'E:\spirit\others\GPT-sovitis\gpt-sovits-rs\models\onnx'
SRC = BASE + r'\ar_step_nkv.onnx'
DST = BASE + r'\ar_step_p3.onnx'
SCALE = 5.656854152679443

m = onnx.load(SRC)
g = m.graph

def producer(t):
    for n in g.node:
        if t in n.output: return n
    return None

def name_by(name):
    return next((n for n in g.node if n.name == name), None)

# 1) 输入：in_k/in_v -> 固定 [1,H,MAXL,Dh]（P3 终局：fixed MAX + position write）
for inp in g.input:
    if inp.name.startswith('in_k_') or inp.name.startswith('in_v_'):
        del inp.type.tensor_type.shape.dim[:]
        for v in (1, H, MAXL, DH):
            d = inp.type.tensor_type.shape.dim.add(); d.dim_value = v
# 加 cur_len 输入（int64 [1]，供 FusedAttn kernel 只读有效前缀）
ci = helper.make_tensor_value_info('cur_len', TensorProto.INT64, [1])
g.input.append(ci)

# 2) K 帧 reshape 目标 shape 改 [1,H,1,Dh]
for t in g.initializer:
    if t.name.startswith('l0_kframe_shape'):
        arr = numpy_helper.to_array(t)
        assert arr.tolist() == [1, H, DH, 1], t.name
        arr2 = numpy_helper.from_array(__import__('numpy').array([1, H, 1, DH], dtype='<i8'), name=t.name)
        t.CopyFrom(arr2)

# 3) 每层：加 FusedAttn、重连 trans3、删 Concat/score/div/softmax/attn-mm
drop = set()
for i in range(24):
    kconcat = name_by('/Concat' if i == 0 else '/Concat_%d' % (6 * i))
    vconcat = name_by('/Concat_1' if i == 0 else '/Concat_%d' % (6 * i + 1))
    score = name_by('/MatMul_1' if i == 0 else '/MatMul_%d' % (6 * i + 1))
    attn = name_by('/MatMul_2' if i == 0 else '/MatMul_%d' % (6 * i + 2))
    div = name_by('/Div_%d' % (2 * i + 1))
    soft = name_by('/Softmax' if i == 0 else '/Softmax_%d' % i)
    q = ('/Transpose_output_0' if i == 0 else '/Transpose_%d_output_0' % (4 * i))
    trans3 = name_by('/Transpose_%d' % (4 * i + 3))
    kf = f'k_frame_reshape_{i}'
    vf = f'v_frame_reshape_{i}'
    if kconcat is None or vconcat is None or score is None or attn is None or trans3 is None:
        raise RuntimeError('L%d missing node' % i)
    for n in (kconcat, vconcat, score, attn, div, soft):
        if n is not None:
            drop.add(n.name)
    # FusedAttn 节点（含 cur_len 输入；插入到 trans3 之前保证拓扑序）
    fa = helper.make_node('FusedAttn', [f'in_k_{i}', f'in_v_{i}', q, kf, vf, 'cur_len'], [f'attn_out_p3_{i}'],
                          domain='gpt_sovits.fused', name=f'fused_attn_{i}')
    nodes = list(g.node)
    idx_t3 = next(j for j, n in enumerate(nodes) if n.name == trans3.name)
    nodes.insert(idx_t3, fa)
    del g.node[:]
    g.node.extend(nodes)
    # 重新定位 trans3 并替换输入（extend 拷贝后旧引用失效）
    next(n for n in g.node if n.name == trans3.name).input[0] = f'attn_out_p3_{i}'

# 4) 删除节点
g.node.extend([])
new_nodes = [n for n in g.node if n.name not in drop]
g.ClearField('node')
g.node.extend(new_nodes)

# 5) 图输出：logits + 帧（输出名 = 节点实际张量名 k_frame_reshape_{i}/v_frame_reshape_{i}）
frame_outs = []
for i in range(24):
    ko = helper.make_tensor_value_info(f'k_frame_reshape_{i}', TensorProto.FLOAT, [1, H, 1, DH])
    vo = helper.make_tensor_value_info(f'v_frame_reshape_{i}', TensorProto.FLOAT, [1, H, 1, DH])
    frame_outs.extend([ko, vo])
keep_out = [o for o in g.output if o.name == 'logits'][:1]
# debug：附加第 0 层 FusedAttn 输出（供 Rust 提取对拍 nkv attention 输出）
dbg = helper.make_tensor_value_info('attn_out_p3_0', TensorProto.FLOAT, [1, H, 1, DH])
keep_out.append(dbg)
for o in frame_outs:
    keep_out.append(o)
del g.output[:]
g.output.extend(keep_out)

# 6) 反向保活清理（token/pos/in_k/in_v + 帧输出链）
def reverse_keep(mx):
    prod = {}
    for n in mx.graph.node:
        for o in n.output:
            prod[o] = n
    out_names = [o.name for o in mx.graph.output]
    alive = set(out_names)
    fr = list(out_names)
    while fr:
        t = fr.pop()
        p = prod.get(t)
        if p is None:
            continue
        for ins in p.input:
            if ins not in alive:
                alive.add(ins)
                fr.append(ins)
    keep = [n for n in mx.graph.node if any(o in alive for o in n.output)]
    return keep

keep = reverse_keep(m)
g.ClearField('node')
g.node.extend(keep)
# 清理未使用输入（token/pos/in_k/in_v 中不在图里的）
used = set()
for n in g.node:
    for x in n.input:
        used.add(x)
keep_in = [i for i in g.input if i.name in used]
del g.input[:]
g.input.extend(keep_in)

# opset imports 增加 custom domain
opset_id = helper.make_opsetid('gpt_sovits.fused', 1)
m.opset_import.append(opset_id)
onnx.save(m, DST)
print('saved', DST, 'nodes:', len(g.node), 'inputs:', [i.name for i in g.input][-4:])