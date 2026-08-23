import onnx
from onnx import numpy_helper

SRC = r'E:\spirit\others\GPT-sovitis\gpt-sovits-rs\models\onnx\ar_step_nkv.onnx'
m = onnx.load(SRC)
g = m.graph
init = {i.name: numpy_helper.to_array(i) for i in g.initializer}

def producer(t):
    for n in g.node:
        if t in n.output: return n
    return None

def consumers(t):
    return [n for n in g.node if t in n.input]

# 第 0 层：attention 链节点与 scale
mm1 = next(n for n in g.node if n.name == '/MatMul_1')
mm2 = next(n for n in g.node if n.name == '/MatMul_2')
print('score MatMul1 in:', mm1.input)
print('attn MatMul2 in:', mm2.input)
print('attn_out consumers:', [n.name + '/' + n.op_type for n in consumers('/MatMul_2_output_0')])
# Div scale 常量
div1 = next(n for n in g.node if n.name == '/Div_1')
print('Div_1 in:', div1.input)
for x in div1.input:
    if x in init:
        print('  scale const:', x, init[x].tolist())
# Softmax 名字
sm = next(n for n in g.node if n.op_type == 'Softmax' and n.output[0].startswith('/Softmax'))
print('Softmax:', sm.name, sm.input[0])
# Transpose_3 / Reshape_3
t3 = producer('/Transpose_3_output_0')
r3 = producer('/Reshape_3_output_0')
print('Transpose_3 in:', t3.input, 'out:', t3.output[0])
print('Reshape_3 in:', r3.input)
print('Reshape_3 consumers:', [n.name for n in consumers('/Reshape_3_output_0')][:2])
# k_i/v_i 输出名
oks = [o.name for o in g.output if o.name == 'k_0' or o.name == 'v_0']
print('outputs k_0/v_0 exist:', oks)
# 层 1 的对应节点名（验证规律）
mm1b = next(n for n in g.node if n.name == '/MatMul_7')
mm2b = next(n for n in g.node if n.name == '/MatMul_8')
print('L1 score in:', mm1b.input, ' attn in:', mm2b.input)