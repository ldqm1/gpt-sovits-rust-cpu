import onnxruntime as ort
import numpy as np

OLD = r'E:\spirit\others\GPT-sovitis\gpt-sovits-rs\models\onnx\ar_step.onnx'
NEW = r'E:\spirit\others\GPT-sovitis\gpt-sovits-rs\models\onnx\ar_step_nkv.onnx'
H, DH, D = 16, 32, 512
L = 351
rng = np.random.default_rng(77)

# 底层 3D KV 数据
data = {}
for i in range(24):
    data[f'in_k_{i}'] = rng.standard_normal((1, L, D)).astype(np.float32)
    data[f'in_v_{i}'] = rng.standard_normal((1, L, D)).astype(np.float32)

feeds_old = {'token': np.array([[3]], dtype=np.int64), 'pos': np.array([175], dtype=np.int64)}
feeds_new = dict(feeds_old)
for i in range(24):
    feeds_old[f'in_k_{i}'] = data[f'in_k_{i}']
    feeds_old[f'in_v_{i}'] = data[f'in_v_{i}']
    feeds_new[f'in_k_{i}'] = data[f'in_k_{i}'].reshape(L, H, DH).transpose(1, 2, 0)[None].astype(np.float32)
    feeds_new[f'in_v_{i}'] = data[f'in_v_{i}'].reshape(L, H, DH).transpose(1, 0, 2)[None].astype(np.float32)

so = ort.InferenceSession(OLD, providers=['CPUExecutionProvider'])
sn = ort.InferenceSession(NEW, providers=['CPUExecutionProvider'])
outo = [o.name for o in so.get_outputs()]
outn = [o.name for o in sn.get_outputs()]
print('OLD outputs:', len(outo), ' NEW outputs:', len(outn))
ro = so.run(outo, feeds_old)
rn = sn.run(outn, feeds_new)
g_old = dict(zip(outo, ro))
g_new = dict(zip(outn, rn))

# logits 对比
lo = g_old['logits']; ln = g_new['logits']
print('logits bitwise:', (lo.view(np.int32) == ln.view(np.int32)).all(),
      ' max_abs_diff=%.3e' % np.abs(lo.astype(np.float64) - ln.astype(np.float64)).max())

# KV 输出对比（4D -> 3D）
kv_all_ok = True
for i in range(24):
    ko = g_old['k_%d' % i]   # (1,L+1,512)
    vo = g_old['v_%d' % i]
    kn = g_new['k_%d' % i]   # (1,H,Dh,L+1)
    vn = g_new['v_%d' % i]
    k_restored = kn.transpose(0, 3, 1, 2).reshape(1, L + 1, D)
    v_restored = vn.transpose(0, 2, 1, 3).reshape(1, L + 1, D)
    kb = (k_restored.view(np.int32) == ko.view(np.int32)).all()
    vb = (v_restored.view(np.int32) == vo.view(np.int32)).all()
    if not (kb and vb):
        kv_all_ok = False
        print('layer %2d K bitwise=%s V bitwise=%s' % (i, kb, vb))
        if not kb:
            print('   K max diff=%.3e' % np.abs(k_restored.astype(np.float64) - ko.astype(np.float64)).max())
        if not vb:
            print('   V max diff=%.3e' % np.abs(v_restored.astype(np.float64) - vo.astype(np.float64)).max())
print('KV 24层全部 bitwise:', kv_all_ok)
print('RESULT:', 'PASS' if kv_all_ok and (lo.view(np.int32) == ln.view(np.int32)).all() else 'FAIL')