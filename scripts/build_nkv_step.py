import onnx
from onnx import helper, numpy_helper
import numpy as np

H, DH, D = 16, 32, 512

def transform(model_path, out_path, n_layers):
    m = onnx.load(model_path)
    g = m.graph

    def node_by_name(name):
        for n in g.node:
            if n.name == name:
                return n
        return None

    def set_shape_dims(shape, vals, dyn_idx):
        del shape.dim[:]
        for v in vals:
            d = shape.dim.add()
            if v == 0:
                d.dim_param = 'dyn_%d' % dyn_idx
            else:
                d.dim_value = v

    # 0) 输入/输出形状
    for inp in g.input:
        if inp.name.startswith('in_k_'):
            i = int(inp.name[5:])
            set_shape_dims(inp.type.tensor_type.shape, [1, H, DH, 0], i)
        elif inp.name.startswith('in_v_'):
            i = int(inp.name[5:])
            set_shape_dims(inp.type.tensor_type.shape, [1, H, 0, DH], i)
    for out in g.output:
        if out.name.startswith('k_'):
            set_shape_dims(out.type.tensor_type.shape, [1, H, DH, 0], 99)
        elif out.name.startswith('v_'):
            set_shape_dims(out.type.tensor_type.shape, [1, H, 0, DH], 99)

    # 1) 帧 reshape 常量 + 插入
    added = []
    for i in range(n_layers):
        add_const(g, 'l0_kframe_shape%d' % i, [1, H, DH, 1])
        add_const(g, 'l0_vframe_shape%d' % i, [1, H, 1, DH])
        kc = node_by_name('/Concat_%d' % (6 * i) if i > 0 else '/Concat')
        vc = node_by_name('/Concat_%d' % (6 * i + 1))
        # frame 来源名（现 Slice 输出）
        k_frame_src = kc.input[1]
        v_frame_src = vc.input[1]
        kf = helper.make_node('Reshape', [k_frame_src, 'l0_kframe_shape%d' % i], ['k_frame_reshape_%d' % i], name='k_frame_reshape_n%d' % i)
        vf = helper.make_node('Reshape', [v_frame_src, 'l0_vframe_shape%d' % i], ['v_frame_reshape_%d' % i], name='v_frame_reshape_n%d' % i)
        # 插到 Concat 前
        nodes = list(g.node)
        kc_idx = next(j for j, n in enumerate(nodes) if n.name == kc.name)
        vc_idx = next(j for j, n in enumerate(nodes) if n.name == vc.name)
        nodes.insert(kc_idx, kf)
        # vc 索引可能因 kf 插入变化：重新定位
        vc_idx = next(j for j, n in enumerate(nodes) if n.name == vc.name)
        nodes.insert(vc_idx, vf)
        del g.node[:]
        g.node.extend(nodes)
        # Concat input[1] -> frame reshape 输出
        node_by_name(kc.name).input[1] = 'k_frame_reshape_%d' % i
        node_by_name(vc.name).input[1] = 'v_frame_reshape_%d' % i
        # Concat axis: K axis=3, V axis=2
        for att in node_by_name(kc.name).attribute:
            if att.name == 'axis': att.i = 3
        for att in node_by_name(vc.name).attribute:
            if att.name == 'axis': att.i = 2

    # 2) score/attn-out MatMul 的 K/V 输入直连 Concat 输出
    for i in range(n_layers):
        k_out = 'k_%d' % i
        v_out = 'v_%d' % i
        # score MatMul 名：/MatMul_1 (i=0), /MatMul_7 (i=1) -> 6i+1
        score_mm = node_by_name('/MatMul_%d' % (6 * i + 1))
        attn_mm = node_by_name('/MatMul_%d' % (6 * i + 2))
        # 替换 input 中旧 Transpose 输出为 Concat 输出
        k_tp = '/Transpose_%d_output_0' % (4 * i + 2)
        v_tp = '/Transpose_%d_output_0' % (4 * i + 1)
        if score_mm is not None:
            for j, x in enumerate(score_mm.input):
                if x == k_tp:
                    score_mm.input[j] = k_out
        if attn_mm is not None:
            for j, x in enumerate(attn_mm.input):
                if x == v_tp:
                    attn_mm.input[j] = v_out

    # 3) 删除输入侧 Reshape + Transpose
    drop = set()
    for i in range(n_layers):
        drop.add('/Reshape_%d' % (4 * i + 1))
        drop.add('/Transpose_%d' % (4 * i + 2))
        drop.add('/Reshape_%d' % (4 * i + 2))
        drop.add('/Transpose_%d' % (4 * i + 1))
    new_nodes = [n for n in g.node if n.name not in drop]
    g.ClearField('node')
    g.node.extend(new_nodes)

    # 4) 死节点清理
    live = {i.name for i in g.input} | {t.name for t in g.initializer} | {o.name for o in g.output}
    changed = True
    while changed:
        changed = False
        for n in list(g.node):
            if all(x in live for x in n.input):
                for o in n.output:
                    if o not in live:
                        live.add(o); changed = True
    new_nodes2 = [n for n in g.node if all(x in live for x in n.input)]
    g.ClearField('node')
    g.node.extend(new_nodes2)

    # 5) 清理残留输出
    alive = {o for n in g.node for o in n.output} | {t.name for t in g.initializer}
    keep = [o for o in g.output if o.name in alive]
    del g.output[:]
    g.output.extend(keep)

    onnx.save(m, out_path)
    print('saved:', out_path, 'nodes:', len(g.node))

def add_const(g, name, arr):
    g.initializer.append(numpy_helper.from_array(np.asarray(arr, dtype=np.int64), name=name))

if __name__ == '__main__':
    import sys
    src = r'E:\spirit\others\GPT-sovitis\gpt-sovits-rs\models\onnx\ar_step.onnx'
    dst = r'E:\spirit\others\GPT-sovitis\gpt-sovits-rs\models\onnx\ar_step_nkv.onnx'
    transform(src, dst, 24)