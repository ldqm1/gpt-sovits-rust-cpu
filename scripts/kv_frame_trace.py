import onnx
from onnx import numpy_helper

path = r'E:\spirit\others\GPT-sovitis\gpt-sovits-rs\models\onnx\ar_step.onnx'
m = onnx.load(path)
g = m.graph
init_names = {i.name: numpy_helper.to_array(i) for i in g.initializer}

def astr(n):
    parts = []
    for a in n.attribute:
        if a.type == onnx.AttributeProto.INTS: parts.append('%s=%s' % (a.name, list(a.ints)))
        elif a.type == onnx.AttributeProto.INT: parts.append('%s=%d' % (a.name, a.i))
        elif a.type == onnx.AttributeProto.TENSOR:
            arr = numpy_helper.to_array(a.t)
            if arr.size < 24: parts.append('%s=%s' % (a.name, arr.tolist()))
    return ' '.join(parts)

def producer(t):
    for n in g.node:
        if t in n.output: return n
    return None

# 1) new frame: /Slice_1_output_0 上游链
print('=== new frame /Slice_1_output_0 上游链 (<=8) ===')
t = '/Slice_1_output_0'
for d in range(8):
    p = producer(t)
    if p is None:
        print('d=%d %s <- 输入/init' % (d, t)); break
    ins = []
    for x in p.input:
        ins.append(('%s%s' % (x[:20], '=init' if x in init_names else '')))
    print('d=%d %-24s %-10s in=[%s] %s' % (d, p.name[:24], p.op_type, ', '.join(ins), astr(p)))
    if not p.input: break
    t = p.input[0]

# 2) q: /Transpose_output_0 上游链（token 侧 q）
print()
print('=== q /Transpose_output_0 上游链 (<=6) ===')
t = '/Transpose_output_0'
for d in range(6):
    p = producer(t)
    if p is None:
        print('d=%d %s <- 输入/init' % (d, t)); break
    ins = []
    for x in p.input:
        ins.append(('%s%s' % (x[:20], '=init' if x in init_names else '')))
    print('d=%d %-24s %-10s in=[%s] %s' % (d, p.name[:24], p.op_type, ', '.join(ins), astr(p)))
    if not p.input: break
    t = p.input[0]

# 3) V 的输入侧：in_v_0 路径（应与 K 对称）
print()
print('=== in_v_0 消费链 (<=4, 与 K 对比) ===')
q = [('in_v_0', 0)]
seen = set()
while q:
    t, d = q.pop(0)
    if d > 4: continue
    if t in seen: continue
    seen.add(t)
    for n in g.node:
        if t in n.input:
            print('d=%d %-24s %-10s %s' % (d, n.name[:24], n.op_type, astr(n)))
            for o in n.output[:1]: q.append((o, d + 1))
            break