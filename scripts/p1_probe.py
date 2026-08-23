import onnx
from onnx import numpy_helper

SRC = r'E:\spirit\others\GPT-sovitis\gpt-sovits-rs\models\onnx\ar_step_nkv.onnx'
m = onnx.load(SRC)
g = m.graph
init = {i.name: numpy_helper.to_array(i) for i in g.initializer}

def consumers(t):
    return [n for n in g.node if t in n.input]

def producer(t):
    for n in g.node:
        if t in n.output: return n
    return None

# 第 0 层 in_proj 输出 /Add_1_output_0 的消费者：q/K/V 帧路径
add1 = producer('/Add_1_output_0')
print('Add_1 consumers:')
for n in consumers('/Add_1_output_0'):
    print('  ', n.name, n.op_type, 'in=', n.input)
    # 若 Slice，打印输出名
    print('    out=', n.output[0])

# q 路径：/Slice_output_0 -> /Reshape -> /Transpose -> score(/MatMul_1 input0)
print()
print('q path:')
t = '/Slice_output_0'
for d in range(4):
    p = producer(t)
    if p is None:
        print('  d%d %s <- leaf' % (d, t)); break
    print('  d%d %-20s %-10s in=%s out=%s' % (d, p.name[:20], p.op_type, p.input, p.output[0]))
    t = p.output[0]

# K 帧路径：/Slice_1_output_0 -> (P0 加的 reshape) -> Concat(in_k_0)
print()
kc = [n for n in g.node if n.name == '/Concat'][0]
print('K Concat in:', kc.input)
print('K frame (last input):', kc.input[-1])
t = kc.input[-1]
for d in range(4):
    p = producer(t)
    if p is None:
        print('  d%d %s <- leaf' % (d, t)); break
    print('  d%d %-20s %-10s in=%s out=%s' % (d, p.name[:20], p.op_type, p.input, p.output[0]))
    break

# in_proj 输入：hidden 来源（模型内部）
mm = producer('/MatMul_output_0')
print()
print('in_proj MatMul in:', mm.input[0], '(hidden/来自 token 链)')