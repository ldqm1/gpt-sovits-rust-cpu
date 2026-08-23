import onnx
from onnx import numpy_helper

path = r'E:\spirit\others\GPT-sovitis\gpt-sovits-rs\models\onnx\ar_step.onnx'
m = onnx.load(path)
g = m.graph
init_names = {i.name: numpy_helper.to_array(i).tolist() for i in g.initializer}

def attrs(n):
    d = []
    for a in n.attribute:
        if a.type == onnx.AttributeProto.INTS: d.append('%s=%s' % (a.name, list(a.ints)))
        elif a.type == onnx.AttributeProto.INT: d.append('%s=%d' % (a.name, a.i))
        elif a.type == onnx.AttributeProto.TENSOR:
            arr = numpy_helper.to_array(a.t)
            if arr.size < 24: d.append('%s=%s' % (a.name, arr.tolist()))
    return ' '.join(d)

def producer(t):
    for n in g.node:
        if t in n.output: return n
    return None

# 完整路径 in_k_0 -> k_0：逐步展开（所有分支）
print('=== in_k_0 -> 全链（含所有分支，深度<=10） ===')
q = [('in_k_0', 0)]
seen = set()
while q:
    t, d = q.pop(0)
    if d > 10: continue
    if t in seen: continue
    seen.add(t)
    for n in g.node:
        if t not in n.input: continue
        ins = []
        for x in n.input:
            if x in init_names: ins.append('%s=%s' % (x[:14], str(init_names[x])[:40]))
            else: ins.append(x[:22])
        print('d=%d %-24s %-10s in=[%s] %s' % (d, n.name[:24], n.op_type, ', '.join(ins), attrs(n)))
        for o in n.output[:1]: q.append((o, d + 1))

# 输出侧：k_0 的完整反向链
print()
print('=== k_0 <- 反向全链 ===')
t = 'k_0'
for d in range(10):
    p = producer(t)
    if p is None:
        print('d=%d %s <- 输入' % (d, t)); break
    ins = []
    for x in p.input:
        if x in init_names: ins.append('%s=%s' % (x[:14], str(init_names[x])[:40]))
        else: ins.append(x[:22])
    print('d=%d %-24s %-10s in=[%s] %s' % (d, p.name[:24], p.op_type, ', '.join(ins), attrs(p)))
    if not p.input: break
    t = p.input[0]