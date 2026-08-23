import onnx
SRC = r'E:\spirit\others\GPT-sovitis\gpt-sovits-rs\models\onnx\ar_step_nkv.onnx'
m = onnx.load(SRC)
g = m.graph
all_out = {n.output[0] for n in g.node}

# 层 i: K frame reshape 输出 k_frame_reshape_{i} / v_frame_reshape_{i}; q transpose = /Transpose_{4i+?}
# q 是 score MatMul input[0] 的 producer 链终点（/Transpose 输出）
# 更稳：score MatMul /MatMul_{6i+1} 的 input[0] 就是 q 张量名
q_names = []
for i in range(24):
    mm = [n for n in g.node if n.name == '/MatMul_%d' % (6 * i + 1) or (i == 0 and n.name == '/MatMul_1')]
    mm = [n for n in g.node if n.name == ('/MatMul_1' if i == 0 else '/MatMul_%d' % (6 * i + 1))]
    if mm:
        q_names.append(mm[0].input[0])
    else:
        q_names.append('?')
print('== 层 0..23 的 q 张量名 ==')
for i, q in enumerate(q_names):
    print('  L%02d q=%s' % (i, q))
print()
print('== frame reshape 输出存在性 ==')
kf_ok = all(n in all_out for n in [f'k_frame_reshape_{i}' for i in range(24)])
vf_ok = all(n in all_out for n in [f'v_frame_reshape_{i}' for i in range(24)])
print('k_frame_reshape_0..23 all present:', kf_ok)
print('v_frame_reshape_0..23 all present:', vf_ok)