"""Weight-only int8 storage for an ONNX model (to shrink the embedded bundle).

Every large float32 weight W becomes int8 Wq + per-channel scale, followed by a
DequantizeLinear node that rebuilds float32 W at run time. Activations and all
compute stay float32, so accuracy is practically unchanged (symmetric per-channel
int8 = max error 0.4% of each channel's largest weight).

usage: python quantize-weights.py <in.onnx> <out.onnx>
"""
import sys
import numpy as np
import onnx
from onnx import helper, numpy_helper

MIN_ELEMENTS = 1024  # small tensors (biases, norms, shapes) stay float32
WEIGHT_OPS = {"Conv", "ConvTranspose", "MatMul", "Gemm"}


def main(src, dst):
    model = onnx.load(src)
    g = model.graph
    opset = next(o.version for o in model.opset_import if o.domain in ("", "ai.onnx"))
    if opset < 13:
        raise SystemExit(f"opset {opset} < 13: per-axis DequantizeLinear not available")

    consumers = {}
    for n in g.node:
        for i, name in enumerate(n.input):
            consumers.setdefault(name, []).append((n.op_type, i))

    graph_inputs = {i.name for i in g.input}
    new_inits, dq_nodes, n_q, before, after = [], [], 0, 0, 0
    for init in g.initializer:
        w = numpy_helper.to_array(init)
        before += w.nbytes
        uses = consumers.get(init.name, [])
        # only real weights (Conv/MatMul/Gemm input 1): never constants such as YOLO anchor coordinates
        is_weight = bool(uses) and all(op in WEIGHT_OPS and i == 1 for op, i in uses)
        if init.data_type != onnx.TensorProto.FLOAT or w.size < MIN_ELEMENTS or w.ndim < 2 or init.name in graph_inputs or not is_weight:
            new_inits.append(init); after += w.nbytes
            continue
        # one scale per output channel: Conv weight [O, I, kh, kw] -> axis 0; MatMul B [K, N] -> axis 1
        axis = w.ndim - 1 if all(op == "MatMul" and i == 1 for op, i in uses) else 0
        red = tuple(a for a in range(w.ndim) if a != axis)
        scale = (np.abs(w).max(axis=red) / 127.0).astype(np.float32)
        scale[scale == 0] = 1.0
        shape = [1] * w.ndim; shape[axis] = -1
        q = np.clip(np.round(w / scale.reshape(shape)), -127, 127).astype(np.int8)
        base = init.name
        new_inits += [
            numpy_helper.from_array(q, base + "_q"),
            numpy_helper.from_array(scale, base + "_scale"),
            numpy_helper.from_array(np.zeros_like(scale, dtype=np.int8), base + "_zp"),
        ]
        dq_nodes.append(helper.make_node("DequantizeLinear", [base + "_q", base + "_scale", base + "_zp"], [base], name=base + "_dq", axis=axis))
        n_q += 1
        after += q.nbytes + scale.nbytes * 2

    del g.initializer[:]
    g.initializer.extend(new_inits)
    nodes = dq_nodes + list(g.node)  # DQ nodes first keeps the graph topologically sorted
    del g.node[:]
    g.node.extend(nodes)
    onnx.checker.check_model(model)
    onnx.save(model, dst)
    print(f"{src}: {n_q} weights -> int8, initializers {before / 1e6:.2f} MB -> {after / 1e6:.2f} MB")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
