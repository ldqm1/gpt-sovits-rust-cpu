import onnx
from onnx import helper, TensorProto

H, DH, L = 16, 32, 351
BASE = r'E:\spirit\others\GPT-sovitis\gpt-sovits-rs\models\onnx'
DST = BASE + r'\attn_fused.onnx'

# P3 布局: k_hist/v_hist [1,H,L,Dh]; q [1,H,1,Dh]; k_new/v_new [1,H,1,Dh]; -> o [1,H,1,Dh]
inp_k = helper.make_tensor_value_info('k_hist', TensorProto.FLOAT, [1, H, L, DH])
inp_v = helper.make_tensor_value_info('v_hist', TensorProto.FLOAT, [1, H, L, DH])
inp_q = helper.make_tensor_value_info('q', TensorProto.FLOAT, [1, H, 1, DH])
inp_kn = helper.make_tensor_value_info('k_new', TensorProto.FLOAT, [1, H, 1, DH])
inp_vn = helper.make_tensor_value_info('v_new', TensorProto.FLOAT, [1, H, 1, DH])
out_o = helper.make_tensor_value_info('o', TensorProto.FLOAT, [1, H, 1, DH])

nodes = [
    helper.make_node('FusedAttn', ['k_hist', 'v_hist', 'q', 'k_new', 'v_new'], ['o'],
                     domain='gpt_sovits.fused', name='fused0'),
]
g = helper.make_graph(nodes, 'attn_fused', [inp_k, inp_v, inp_q, inp_kn, inp_vn], [out_o])
m = helper.make_model(g, opset_imports=[
    helper.make_opsetid('', 17),
    helper.make_opsetid('gpt_sovits.fused', 1),
])
onnx.save(m, DST)
print('saved', DST)