import onnx
from onnx import numpy_helper
import onnxruntime as ort
import numpy as np

SRC = r'E:\spirit\others\GPT-sovitis\gpt-sovits-rs\models\onnx\ar_step.onnx'
m = onnx.load(SRC)
g = m.graph
init = {i.name: numpy_helper.to_array(i) for i in g.initializer}

def attrs(n):
    parts = []
    for a in n.attribute:
        if a.type == onnx.AttributeProto.INTS: parts.append('%s=%s' % (a.name, list(a.ints)))
        elif a.type == onnx.AttributeProto.INT: parts.append('%s=%d' % (a.name, a.i))
        elif a.type == onnx.AttributeProto.TENSOR:
            arr = numpy_helper.to_array(a.t)
            if arr.size < 12: parts.append('%s=%s' % (a.name, arr.tolist()))
    return ' '.join(parts)

# /Add_1 的第一个输入是 in_proj MatMul 输出：找它的生产者
add1 = [n for n in g.node if n.name == '/Add_1'][0]
mm_in = add1.input[1]
print('Add_1 input[1]:', mm_in[:40])
# 找其 producer
for n in g.node:
    if mm_in in n.output:
        print('in_proj MatMul node:', n.name, n.op_type, 'in=', n.input)
        ins = []
        for x in n.input:
            if x in init:
                arr = init[x]
                ins.append('%s shape=%s' % (x, arr.shape))
            else:
                ins.append(x[:36])
        print('  inputs:', ins)

# Slice 参数（从 initializer 取 starts/ends/axes）
for sn in ['/Slice', '/Slice_1', '/Slice_2']:
    n = [x for x in g.node if x.name == sn][0]
    print('---', sn, '---')
    for inp, an in zip(n.input[1:], ['starts', 'ends', 'axes']):
        if inp in init:
            print('  %s=%s' % (an, init[inp].tolist()))
    print('  attrs:', attrs(n))

# in_proj 权重形状（确认 QKV 合体 512*3）
for ini in g.initializer:
    if 'in_proj_weight' in ini.name and 'layers.0' in ini.name:
        print('in_proj_weight shape:', numpy_helper.to_array(ini).shape)