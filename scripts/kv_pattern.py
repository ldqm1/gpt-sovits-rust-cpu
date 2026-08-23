import onnx
from onnx import numpy_helper
import sys

path = r'E:\spirit\others\GPT-sovitis\gpt-sovits-rs\models\onnx\ar_step.onnx'
m = onnx.load(path)
g = m.graph

def attrs(n):
    d = {}
    for a in n.attribute:
        if a.type == onnx.AttributeProto.INTS: d[a.name] = list(a.ints)
        elif a.type == onnx.AttributeProto.INT: d[a.name] = a.i
        elif a.type == onnx.AttributeProto.STRING: d[a.name] = a.s.decode()
        elif a.type == onnx.AttributeProto.TENSOR:
            arr = numpy_helper.to_array(a.t)
            d[a.name] = arr.tolist() if arr.size < 20 else ('tensor[%s]' % list(arr.shape))
    return d

# 找所有与 in_k_*/in_v_* 相关的 Reshape/Transpose（输入链），以及 KV 输出 k_*/v_* 的生产链 Transpose/Reshape
kv_in_names = {}
for i in g.input:
    if i.name.startswith('in_k_') or i.name.startswith('in_v_'):
        kv_in_names[i.name] = [d.dim_value for d in i.type.tensor_type.shape.dim]

print('KV 输入数量:', len(kv_in_names))
# 每层模式：从 in_k_i 出发到第一个 Transpose 的路径
for k in range(0, 1):  # 只查 in_k_0 与 in_v_0 的模式，验证对称
    pass

# 更系统：收集所有 Transpose/Reshape 节点及其 KV 关联（输入张量是否可达 KV 输入）
from collections import deque
MOVE = {'Reshape','Transpose','Slice','Concat','Unsqueeze','Gather','Squeeze'}
kv_src = set(kv_in_names.keys())
kv_t = set(kv_src); q = deque(kv_src)
while q:
    t = q.popleft()
    for n in g.node:
        if n.op_type in MOVE and t in n.input and n.output[0] not in kv_t:
            kv_t.add(n.output[0]); q.append(n.output[0])

print('=== KV 相关 Transpose / Reshape 节点（每层） ===')
tps = [n for n in g.node if n.op_type in ('Transpose','Reshape') and any(t in kv_t for t in n.input)]
# 按名字排序看每层序号
from collections import defaultdict
byprefix = defaultdict(list)
for n in tps:
    # 名字如 /Transpose_2、/Reshape_1
    import re
    mm = re.match(r'/(\w+)_(\d+)', n.name)
    if mm:
        byprefix[mm.group(1)].append(int(mm.group(2)))
for op, idxs in sorted(byprefix.items()):
    print(f'{op}: {sorted(idxs)}  (共{len(idxs)}个)')

# 打印每个 Transpose 的 perm 分布
print('=== Transpose perm 分布 ===')
perms = defaultdict(int)
for n in tps:
    if n.op_type == 'Transpose':
        p = tuple(attrs(n).get('perm', []))
        perms[p] += 1
for p, c in sorted(perms.items(), key=lambda x: -x[1]):
    print(f'perm={p} x{c}')

# 打印 Reshape 的 shape 常量分布
print('=== Reshape shape 常量（KV 相关） ===')
shapes = defaultdict(int)
for n in tps:
    if n.op_type == 'Reshape':
        s = None
        for inp in n.input[1:]:
            for init in g.initializer:
                if init.name == inp:
                    s = tuple(numpy_helper.to_array(init).tolist())
        shapes[str(s)] += 1
for s, c in sorted(shapes.items(), key=lambda x: -x[1]):
    print(f'shape={s} x{c}')

# 打印每层 KV 路径（in_k_0 的完整链，带节点名+perm）验证全层模式一致（in_k_i 用 i=0..3 抽查）
print('=== in_k_i 路径抽查（i=0..2） ===')
for ki in ['in_k_0','in_k_1','in_k_2']:
    print('--', ki)
    q = [(ki, 0)]
    seen = set()
    while q:
        t, d = q.pop(0)
        if d > 4: continue
        if t in seen: continue
        seen.add(t)
        for n in g.node:
            if t in n.input:
                a = attrs(n)
                print('  d=%d %-22s %-10s %s' % (d, n.name[:22], n.op_type, a))
                for o in n.output[:1]: q.append((o, d+1))
                break  # 只走第一个消费者（主链）