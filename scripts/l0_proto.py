import onnx
from onnx import helper, numpy_helper, TensorProto
from onnx.utils import extract_model
import onnxruntime as ort
import numpy as np

SRC = r'E:\spirit\others\GPT-sovitis\gpt-sovits-rs\models\onnx\ar_step.onnx'
SUB3 = r'E:\spirit\others\GPT-sovitis\gpt-sovits-rs\models\onnx\_l0_sub3.onnx'
SUB4 = r'E:\spirit\others\GPT-sovitis\gpt-sovits-rs\models\onnx\_l0_sub4.onnx'
H, DH, D = 16, 32, 512

probe_out = ['k_0', 'v_0',
             '/MatMul_1_output_0', '/MatMul_2_output_0',
             '/Slice_1_output_0', '/Slice_2_output_0',
             '/Transpose_2_output_0', '/Transpose_1_output_0']

# ---------- 1) 提取 3D 第0层子图 ----------
m = onnx.load(SRC)
g = m.graph
all_in = [i.name for i in g.input]
extract_model(SRC, SUB3, input_names=all_in, output_names=probe_out, check_model=False)
m3 = onnx.load(SUB3)
print('SUB3 inputs:', [i.name for i in m3.graph.input])

# ---------- 2) 跑 3D golden ----------
L = 351
rng = np.random.default_rng(11)
data_k = rng.standard_normal((1, L, D)).astype(np.float32)
data_v = rng.standard_normal((1, L, D)).astype(np.float32)
s3 = ort.InferenceSession(SUB3, providers=['CPUExecutionProvider'])
feeds3 = {'token': np.array([[3]], dtype=np.int64), 'pos': np.array([175], dtype=np.int64),
          'in_k_0': data_k, 'in_v_0': data_v}
# 其他层 KV 输入（子图保留但第 0 层不依赖，喂 0 即可）
rng2 = np.random.default_rng(99)
for i in range(1, 24):
    feeds3[f'in_k_{i}'] = rng2.standard_normal((1, L, D)).astype(np.float32)
    feeds3[f'in_v_{i}'] = rng2.standard_normal((1, L, D)).astype(np.float32)
res3 = s3.run(probe_out, feeds3)
g3 = {n: a.copy() for n, a in zip(probe_out, res3)}

# ---------- 3) 编辑 -> 4D 双布局 ----------
# 注意：protobuf repeated field 的 extend() 会拷贝元素，对象必须实时从 m3.graph.node 取，
# 不能缓存旧对象再修改。

# 3a) 改输入形状
def set_shape_dims(shape, vals):
    del shape.dim[:]
    for v in vals:
        d = shape.dim.add()
        if v == 0:
            d.dim_param = 'dyn'
        else:
            d.dim_value = v

for inp in m3.graph.input:
    if inp.name == 'in_k_0':
        set_shape_dims(inp.type.tensor_type.shape, [1, H, DH, L])
    elif inp.name == 'in_v_0':
        set_shape_dims(inp.type.tensor_type.shape, [1, H, L, DH])

# 3b) 覆盖输出形状
for out in m3.graph.output:
    if out.name == 'k_0':
        set_shape_dims(out.type.tensor_type.shape, [1, H, DH, 0])
    elif out.name == 'v_0':
        set_shape_dims(out.type.tensor_type.shape, [1, H, 0, DH])

# 3c) 帧 reshape：Slice_1[512] -> (1,H,Dh,1) ; Slice_2[512] -> (1,H,1,Dh)
def add_const(name, arr):
    t = numpy_helper.from_array(np.asarray(arr, dtype=np.int64), name=name)
    m3.graph.initializer.append(t)
    return name

def node_by_name(g, name):
    for n in g.node:
        if n.name == name:
            return n
    return None

# Concat axis: K 4D axis=3 (L), V 4D axis=2 (L)
for att in node_by_name(m3.graph, '/Concat').attribute:
    if att.name == 'axis': att.i = 3
for att in node_by_name(m3.graph, '/Concat_1').attribute:
    if att.name == 'axis': att.i = 2

# 帧 reshape（插到 Concat 前）
add_const('l0_kframe_shape', [1, H, DH, 1])
add_const('l0_vframe_shape', [1, H, 1, DH])
kf = helper.make_node('Reshape', ['/Slice_1_output_0', 'l0_kframe_shape'], ['k_frame_reshape'], name='k_frame_reshape_n')
vf = helper.make_node('Reshape', ['/Slice_2_output_0', 'l0_vframe_shape'], ['v_frame_reshape'], name='v_frame_reshape_n')
nodes = list(m3.graph.node)
# K frame reshape 插在 /Concat 前；V frame reshape 插在 /Concat_1 前
def insert_before(nodes, anchor_name, new_node):
    idx = next(i for i, n in enumerate(nodes) if n.name == anchor_name)
    nodes.insert(idx, new_node)
insert_before(nodes, '/Concat', kf)
insert_before(nodes, '/Concat_1', vf)
del m3.graph.node[:]
m3.graph.node.extend(nodes)
node_by_name(m3.graph, '/Concat').input[1] = 'k_frame_reshape'
node_by_name(m3.graph, '/Concat_1').input[1] = 'v_frame_reshape'

# 3d) 删除输入侧 Reshape+Transpose，直连 Concat 输出 -> score/attn-out
mm1 = node_by_name(m3.graph, '/MatMul_1')
mm2 = node_by_name(m3.graph, '/MatMul_2')
mm1.input[1] = 'k_0'
mm2.input[1] = 'v_0'
# 删除节点
drop = {'/Reshape_1', '/Transpose_2', '/Reshape_2', '/Transpose_1'}
new_nodes = [n for n in m3.graph.node if n.name not in drop]
m3.graph.ClearField('node')
m3.graph.node.extend(new_nodes)

# 3e) 清理死节点（可达性）
live = {i.name for i in m3.graph.input} | {t.name for t in m3.graph.initializer} | {o.name for o in m3.graph.output}
changed = True
while changed:
    changed = False
    for n in list(m3.graph.node):
        if all(x in live for x in n.input):
            if all(o in live for o in n.output):
                continue
            for o in n.output: live.add(o)
            changed = True
new_nodes2 = [n for n in m3.graph.node if all(x in live for x in n.input)]
m3.graph.ClearField('node')
m3.graph.node.extend(new_nodes2)

# 清理残留图输出（被删节点的输出）
alive = {o for n in m3.graph.node for o in n.output}
alive |= {t.name for t in m3.graph.initializer}
keep_out = [o for o in m3.graph.output if o.name in alive]
del m3.graph.output[:]
m3.graph.output.extend(keep_out)
print('SUB4 outputs:', [o.name for o in keep_out])

# onnx.checker.check_model(m3)  # 严格 checker 对动态 shape 的 value_info 较苛刻，跳过（ORT 加载验证）
onnx.save(m3, SUB4)
print('SUB4 saved:', SUB4, 'nodes:', len(m3.graph.node))

# ---------- 4) 跑 4D & 对比 ----------
# 4D 输入 = 3D 底层数据按消费布局转置
k4 = data_k.reshape(L, H, DH).transpose(1, 2, 0)[None]  # (1,H,Dh,L)
v4 = data_v.reshape(L, H, DH).transpose(1, 0, 2)[None]  # (1,H,L,Dh) = transpose(1,0,2)
s4 = ort.InferenceSession(SUB4, providers=['CPUExecutionProvider'])
out4_names = [o.name for o in m3.graph.output] + ['/MatMul_1_output_0', '/MatMul_2_output_0']
# 4D 子图输出 = 图输出(k_0,v_0) + score/attn-out（若仍在图内）
all_out = {n.output[0] for n in m3.graph.node}
want = ['k_0', 'v_0', '/MatMul_1_output_0', '/MatMul_2_output_0']
present = [w for w in want if w in all_out or w in [o.name for o in m3.graph.output]]
feeds4 = {'token': np.array([[3]], dtype=np.int64), 'pos': np.array([175], dtype=np.int64),
          'in_k_0': k4.astype(np.float32), 'in_v_0': v4.astype(np.float32)}
rng3 = np.random.default_rng(99)
for i in range(1, 24):
    feeds4[f'in_k_{i}'] = rng3.standard_normal((1, L, D)).astype(np.float32)
    feeds4[f'in_v_{i}'] = rng3.standard_normal((1, L, D)).astype(np.float32)
res4 = s4.run(present, feeds4)
g4 = {n: a for n, a in zip(present, res4)}

# ---------- 5) 对比 ----------
def cmp(name, a4, a3):
    # a3: 3D 结果；a4: 4D 结果（对 k_0/v_0 先转回 (1,L',512)）
    b = a3
    eq = (a4.view(np.int32) == b.view(np.int32)).all()
    md = np.abs(a4.astype(np.float64) - b.astype(np.float64)).max()
    print('%-22s bitwise=%s max_abs_diff=%.3e (4d=%s 3d=%s)' % (name, eq, md, a4.shape, b.shape))
    return eq

ok = True
ok &= cmp('score(MatMul_1)', g4['/MatMul_1_output_0'], g3['/MatMul_1_output_0'])
ok &= cmp('attn_out(MatMul_2)', g4['/MatMul_2_output_0'], g3['/MatMul_2_output_0'])
# k_0: 4D (1,H,Dh,L') -> (1,L',512)  等价 3D (1,L',512)（head 连续 [L,H,Dh]）
k4_restored = g4['k_0'].transpose(0, 3, 1, 2).reshape(1, L + 1, D)
ok &= cmp('k_0', k4_restored, g3['k_0'])
# v_0: 4D (1,H,L',Dh) -> (1,L',512)  等价 3D（head 连续 [L,H,Dh]）
v4_restored = g4['v_0'].transpose(0, 2, 1, 3).reshape(1, L + 1, D)
ok &= cmp('v_0', v4_restored, g3['v_0'])
print()
print('P0 LAYER-0 PROTOTYPE:', 'PASS' if ok else 'FAIL')