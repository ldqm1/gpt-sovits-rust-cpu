import onnx, csv
from collections import defaultdict

MODEL = r'E:\spirit\others\GPT-sovitis\gpt-sovits-rs\models\onnx\ar_step_p3.onnx'
CSV = r'E:\spirit\others\GPT-sovitis\gpt-sovits-rs\ar_prof_matmul.csv'
m = onnx.load(MODEL)
g = m.graph

matmuls = [(n.name, n) for n in g.node if n.op_type == 'MatMul']

def matmul_idx(name):
    if '_' in name:
        s = name.rsplit('_', 1)[1]
        if s.isdigit(): return int(s)
    return 0

def classify(name):
    i = matmul_idx(name)
    mod = i % 6
    if mod == 0: return 'QKV(in_proj)'
    if mod in (1, 2): return 'attention(DELETED)'
    if mod == 3: return 'out_proj'
    if mod == 4: return 'FFN1'
    if mod == 5: return 'FFN2'
    return '?'

us = defaultdict(float)
with open(CSV) as f:
    r = csv.reader(f)
    next(r)
    for row in r:
        us[int(row[0])] += float(row[1])

cat2 = defaultdict(float)
for name, n in matmuls:
    ix = matmul_idx(name)
    c = classify(name)
    if 'DELETED' in c: continue
    cat2[c] += us.get(ix, 0.0)
total = sum(cat2.values())
print('== GEMM breakdown（每类 = 24 层合计, us/token vs profiler 13.4ms） ==')
for k, v in sorted(cat2.items(), key=lambda x: -x[1]):
    print(f'{k:14s} {v:9.1f} us = {v/1000:6.3f} ms  {100*v/total:5.1f}%')
print(f'{"合计":14s} {total:9.1f} us = {total/1000:6.3f} ms')
print()
print('top 12 MatMul 明细:')
top = sorted(us.items(), key=lambda x: -x[1])[:12]
for ix, v in top:
    nm = next((n[0] for n in matmuls if matmul_idx(n[0]) == ix), '?')
    print(f'  idx={ix:3d} {nm:22s} {v/1000:6.3f}ms  {classify(nm)}')