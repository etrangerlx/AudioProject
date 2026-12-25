"""silero-vad v5 ONNX → MNN 转换脚本。

步骤:
1. 静态内联: 官方 silero_vad.onnx 主图只有 Constant/Equal/If 三个节点，If 按 sr=16000
   选择 16k 分支。将 then_branch(16k) 拷贝进主图并删除控制流，消除对 MNN If/Loop
   运行时支持的依赖（v4 分支内还有 4 层嵌套 If，v5 分支是平铺的，选 v5）。
2. 固定输入形状: batch=1、chunk 512+64 context=576、state [2,1,128]
   （v5 原始维度标记为 0，MNNConvert 优化器会崩溃）。
3. 调用 MNNConvert 产出 silero_vad.mnn。

用法:
  python scripts/silero_vad_convert.py <silero_vad.onnx> <MNNConvert路径> <输出mnn>
前提: pip install onnx；模型可从
  https://github.com/snakers4/silero-vad/raw/master/src/silero_vad/data/silero_vad.onnx
下载（github 直连受限可走代理）。
"""
import subprocess
import sys

import onnx
from onnx import helper

SRC, MNNCONVERT, DST = sys.argv[1], sys.argv[2], sys.argv[3]
RENAME = {'16k/output': 'output', '16k/stateN': 'stateN'}

m = onnx.load(SRC)
g = m.graph
if_node = next(n for n in g.node if n.op_type == 'If')
then_branch = next(a.g for a in if_node.attribute if a.name == 'then_branch')

# 子图 initializer 提升为主图
for init in then_branch.initializer:
    ic = onnx.TensorProto(); ic.CopyFrom(init)
    ic.name = RENAME.get(init.name, init.name)
    g.initializer.append(ic)

# protobuf 整体拷贝节点（属性保留），仅重命名图级输入/输出
new_nodes = []
for n in then_branch.node:
    nn = onnx.NodeProto(); nn.CopyFrom(n)
    for field in ('output', 'input'):
        vals = list(getattr(nn, field))
        for i, v in enumerate(vals):
            if v in RENAME:
                vals[i] = RENAME[v]
        del getattr(nn, field)[:]; getattr(nn, field).extend(vals)
    new_nodes.append(nn)

keep = [n for n in g.node if n.op_type not in ('Constant', 'Equal', 'If')]
g.ClearField('node'); g.node.extend(keep); g.node.extend(new_nodes)

# 去掉 sr 输入并固定形状（16k / batch1 / 512+64）
new_inputs = []
for i in g.input:
    if i.name == 'sr':
        continue
    dims = i.type.tensor_type.shape.dim
    if i.name == 'input':
        dims[0].dim_value, dims[1].dim_value = 1, 576
    elif i.name == 'state':
        dims[0].dim_value, dims[1].dim_value, dims[2].dim_value = 2, 1, 128
    new_inputs.append(i)
g.ClearField('input'); g.input.extend(new_inputs)

onnx.checker.check_model(m)
onnx.save(m, DST + '.inline.onnx')
print('inlined ->', DST + '.inline.onnx')

ret = subprocess.call([MNNCONVERT, '--framework', 'ONNX', '--modelFile', DST + '.inline.onnx',
                       '--MNNModel', DST, '--bizCode', 'silero_vad'])
sys.exit(ret)
