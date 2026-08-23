import onnx
path = r'E:\spirit\others\GPT-sovitis\gpt-sovits-rs\models\onnx\ar_step.onnx'
m = onnx.load(path)
g = m.graph

def attrs(n):
    d = []
    for a in n.attribute:
        if a.type == onnx.AttributeProto.INTS: d.append('%s=%s' % (a.name, list(a.ints)))
        elif a.type == onnx.AttributeProto.INT: d.append('%s=%d' % (a.name, a.i))
        elif a.type == onnx.AttributeProto.STRING: d.append('%s=%s' % (a.name, a.s.decode()))
    return ' '.join(d)

def consumers(t): return [n for n in g.node if t in n.input]

print('=== in_k_0 消费链 ===')
q = [('in_k_0', 0)]
seen = set()
while q:
    t, d = q.pop(0)
    if d > 7: continue
    if t in seen: continue
    seen.add(t)
    for n in consumers(t):
        print('d=%d %-22s %-10s %s' % (d, n.name[:22], n.op_type, attrs(n)))
        for o in n.output[:1]: q.append((o, d + 1))

def producer(t):
    for n in g.node:
        if t in n.output: return n
    return None

print()
print('=== k_0 生产链（反向） ===')
t = 'k_0'
for d in range(8):
    p = producer(t)
    if p is None:
        print('d=%d %s <- 输入/常量' % (d, t)); break
    print('d=%d %-22s %-10s %s  in=%s' % (d, p.name[:22], p.op_type, attrs(p), p.input[0][:24]))
    t = p.input[0]