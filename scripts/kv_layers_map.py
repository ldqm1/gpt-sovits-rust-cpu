import onnx
import re

SRC = r'E:\spirit\others\GPT-sovitis\gpt-sovits-rs\models\onnx\ar_step.onnx'
m = onnx.load(SRC)
g = m.graph

# 每层模式：in_k_i -> Concat -> Reshape -> Transpose -> MatMul(score)；in_v_i -> Concat_1 -> Reshape_2? -> Transpose -> MatMul(attn-out)
# 层 i 的节点名规律：层0 /Concat,/Concat_1,/Reshape_1,/Reshape_2,/Transpose_1,/Transpose_2,/Slice_1,/Slice_2
# 层 i 的相应节点：/Concat_{6i}? 从 in_k_0->/Concat, in_k_1->/Concat_6 推：层 ix6？
# 打印每层 in_k_i/in_v_i 的直接消费者（Concat 名）
def print_layer_map(label, kv_in):
    print('=== %s ===' % label)
    for i in range(24):
        cons = [n for n in g.node if kv_in(i) in n.input]
        name = cons[0].name if cons else '?'
        print('  %-8s -> %s' % (kv_in(i), name))

print_layer_map('K inputs', lambda i: f'in_k_{i}')
print_layer_map('V inputs', lambda i: f'in_v_{i}')

# 每层 K/V 的 Reshape/Transpose 名（从 Concat 输出出发）
print()
print('=== 每层 K/V Reshape+Transpose（从 Concat 输出追踪） ===')
def producer(t):
    for n in g.node:
        if t in n.output: return n
    return None
for i in [0, 1, 5, 23]:
    k_concat = producer(f'in_k_{i}')
    v_concat = producer(f'in_v_{i}')
    kc = [n for n in g.node if f'in_k_{i}' in n.input]
    vc = [n for n in g.node if f'in_v_{i}' in n.input]
    if not kc or not vc: continue
    kc, vc = kc[0], vc[0]
    r1 = producer(kc.output[0])
    t2 = producer(r1.output[0]) if r1 else None
    r2 = producer(vc.output[0])
    t1 = producer(r2.output[0]) if r2 else None
    print('layer %2d: K: %s -> %s -> %s | V: %s -> %s -> %s' % (
        i, kc.name, r1.name if r1 else '?', t2.name if t2 else '?',
        vc.name, r2.name if r2 else '?', t1.name if t1 else '?'))
    # 帧 Slice 名
    s1 = [n for n in g.node if kc.input[1] == n.output[0] if n.name]
    s2 = [n for n in g.node if vc.input[1] == n.output[0] if n.name]
    print('         frames: K=%s V=%s' % (kc.input[1], vc.input[1]))