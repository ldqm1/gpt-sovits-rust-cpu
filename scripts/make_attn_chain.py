import onnx
from onnx import helper, numpy_helper, TensorProto

H, DH, L = 16, 32, 351
BASE = r'E:\spirit\others\GPT-sovitis\gpt-sovits-rs\models\onnx'
DST = BASE + r'\attn_chain.onnx'

# 输入（nkv 现状布局）
inp_k = helper.make_tensor_value_info('k_hist', TensorProto.FLOAT, [1, H, DH, L])
inp_v = helper.make_tensor_value_info('v_hist', TensorProto.FLOAT, [1, H, L, DH])
inp_q = helper.make_tensor_value_info('q', TensorProto.FLOAT, [1, H, 1, DH])
inp_kn = helper.make_tensor_value_info('k_new', TensorProto.FLOAT, [1, H, DH, 1])
inp_vn = helper.make_tensor_value_info('v_new', TensorProto.FLOAT, [1, H, 1, DH])
out_o = helper.make_tensor_value_info('o', TensorProto.FLOAT, [1, H, 1, DH])

nodes = [
    helper.make_node('Concat', ['k_hist', 'k_new'], ['k_all'], axis=3, name='concat_k'),
    helper.make_node('Concat', ['v_hist', 'v_new'], ['v_all'], axis=2, name='concat_v'),
    helper.make_node('MatMul', ['q', 'k_all'], ['score'], name='score_mm'),
    helper.make_node('Softmax', ['score'], ['s'], axis=-1, name='softmax'),
    helper.make_node('MatMul', ['s', 'v_all'], ['o'], name='attn_mm'),
]
g = helper.make_graph(nodes, 'attn_chain',
                      [inp_k, inp_v, inp_q, inp_kn, inp_vn], [out_o])
m = helper.make_model(g, opset_imports=[helper.make_opsetid('', 17)])
onnx.save(m, DST)
print('saved', DST, 'nodes:', len(nodes))