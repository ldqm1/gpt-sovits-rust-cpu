import onnx
from onnx import helper, numpy_helper, TensorProto
import onnxruntime as ort
import numpy as np
import json, os

H, DH, L = 16, 32, 351
BASE = r'E:\spirit\others\GPT-sovitis\gpt-sovits-rs\models\onnx'

def build(path, dyn_k, dyn_v):
    def vinfo(name, shape, dyn_axis):
        vi = helper.make_tensor_value_info(name, TensorProto.FLOAT, shape)
        if dyn_axis is not None:
            d = vi.type.tensor_type.shape.dim[dyn_axis]
            d.ClearField('dim_value'); d.dim_param = 'L'
        return vi
    inp_k = vinfo('k_hist', [1, H, DH, L], dyn_k)
    inp_v = vinfo('v_hist', [1, H, L, DH], dyn_v)
    inp_q = vinfo('q', [1, H, 1, DH], None)
    inp_kn = vinfo('k_new', [1, H, DH, 1], None)
    inp_vn = vinfo('v_new', [1, H, 1, DH], None)
    out_o = vinfo('o', [1, H, 1, DH], None)
    nodes = [
        helper.make_node('Concat', ['k_hist', 'k_new'], ['k_all'], axis=3, name='concat_k'),
        helper.make_node('Concat', ['v_hist', 'v_new'], ['v_all'], axis=2, name='concat_v'),
        helper.make_node('MatMul', ['q', 'k_all'], ['score'], name='score_mm'),
        helper.make_node('Softmax', ['score'], ['s'], axis=-1, name='softmax'),
        helper.make_node('MatMul', ['s', 'v_all'], ['o'], name='attn_mm'),
    ]
    g = helper.make_graph(nodes, 'attn_chain', [inp_k, inp_v, inp_q, inp_kn, inp_vn], [out_o])
    m = helper.make_model(g, opset_imports=[helper.make_opsetid('', 17)])
    onnx.save(m, path)

for tag, dk, dv in [('static', None, None), ('dyn', 3, 2)]:
    p = BASE + f'\\attn_chain_{tag}.onnx'
    build(p, dk, dv)
    sess = ort.InferenceSession(p, providers=['CPUExecutionProvider'])
    sess.set_providers(['CPUExecutionProvider'])
    # ORT python session profiling
    feeds = {
        'k_hist': np.zeros((1, H, DH, L), np.float32),
        'v_hist': np.zeros((1, H, L, DH), np.float32),
        'q': np.zeros((1, H, 1, DH), np.float32),
        'k_new': np.zeros((1, H, DH, 1), np.float32),
        'v_new': np.zeros((1, H, 1, DH), np.float32),
    }
    outs = sess.get_outputs()
    runs = 50
    for _ in range(3):
        sess.run(None, feeds)
    t0 = __import__('time').time()
    for _ in range(runs):
        sess.run(None, feeds)
    dt = (__import__('time').time() - t0) / runs * 1e3
    print(f'{tag}: run={dt:.4f} ms/次')

# 进一步：Python session 级 profiling 拿 Concat kernel dur（若可用）
try:
    s = ort.InferenceSession(BASE + r'\attn_chain_dyn.onnx', providers=['CPUExecutionProvider'])
    # 1.19 python 无 enable_profiling；跳过
except Exception:
    pass