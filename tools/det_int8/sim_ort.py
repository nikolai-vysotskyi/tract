"""Run the detector (or a simulated DQL variant of it) in ONNX Runtime to measure map accuracy.

Builds an ORT-loadable twin of northstar/models/det_g3d_T560_fp16.onnx with Resize_33's dynamic sizes replaced
by the constant for the given input shape, and optionally replaces 1x1 Convs by an exact float graph of the
DQL math (per-column asymmetric activation quant, per-row sym/asym i8 weights). Ref Conv weights are float32.
usage: sim_ort.py --input FILE --shape 1x3x800x704 --mode {none,sym,asym} [--out map.bin] [--float LIST]
"""
import argparse, math, sys
import numpy as np
import onnx
from onnx import helper as h, numpy_helper as nh


def resized(hw):
    h0, w0 = hw
    s = min(560.0 / max(h0, w0), 1.0)
    s = max(s, 0.69970703125)
    h2 = math.ceil((h0 / 32.0) * s - 0.00099945068359375) * 32
    w2 = math.ceil((w0 / 32.0) * s - 0.00099945068359375) * 32
    return h2, w2


def sym_rows(w):
    s = np.abs(w).max(axis=1, keepdims=True) / 127.0
    s = np.where(s == 0, 1.0, s).astype(np.float32)
    q = np.clip(np.round(w / s), -127, 127).astype(np.int8)
    return q, s.reshape(-1)


def asym_rows(w):
    lo = w.min(axis=1, keepdims=True)
    hi = w.max(axis=1, keepdims=True)
    rng = hi - lo
    s = np.where(rng > 0, rng / 255.0, 1.0).astype(np.float32)
    q = np.clip(np.round((w - lo) / s) - 128.0, -128, 127).astype(np.int8)
    c = (lo.reshape(-1) + 128.0 * s.reshape(-1)).astype(np.float32)
    return q, s.reshape(-1), c


class Builder:
    def __init__(self, g):
        self.g = g
        self.inits = list(g.initializer)
        self.nodes = []
        self.ctr = 0

    def name(self, p):
        self.ctr += 1
        return f'{p}__s{self.ctr}'

    def init(self, arr, tag):
        nm = self.name(tag)
        self.inits.append(nh.from_array(arr, nm))
        return nm

    def node(self, op, ins, p, **attrs):
        outs = [self.name(p)]
        self.nodes.append(h.make_node(op, ins, outs, **attrs))
        return outs[0]

    def dql(self, x, w, bias, mode, pfx):
        # w: [M,C,1,1]
        M, C = w.shape[0], w.shape[1]
        w2 = w.reshape(M, C).astype(np.float32)
        if mode == 'sym':
            wq, s = sym_rows(w2)
            c = None
        elif mode == 'asym':
            wq, s, c = asym_rows(w2)
        else:
            raise ValueError(mode)
        if bias is None:
            bias = np.zeros(M, np.float32)
        wf = self.init(wq.astype(np.float32), pfx + '_wq')
        s_col = self.init(s.reshape(M, 1).astype(np.float32), pfx + '_s')
        b_col = self.init(bias.reshape(M, 1).astype(np.float32), pfx + '_b')
        if c is not None:
            c_col = self.init(c.reshape(M, 1).astype(np.float32), pfx + '_c')
        zero = self.init(np.array(0.0, np.float32), pfx + '_zero')
        c255 = self.init(np.array(255.0, np.float32), pfx + '_255')
        cneg128 = self.init(np.array(-128.0, np.float32), pfx + '_lo')
        c127 = self.init(np.array(127.0, np.float32), pfx + '_hi')
        shrink = self.init(np.array([C, -1], np.int64), pfx + '_shp')
        # activation [1,C,H,W] -> [C,N]
        x2 = self.node('Reshape', [x, shrink], pfx + '_flat')
        lo = self.node('ReduceMin', [x2], pfx + '_lo_v', axes=[0], keepdims=1)
        hi = self.node('ReduceMax', [x2], pfx + '_hi_v', axes=[0], keepdims=1)
        eq = self.node('Equal', [hi, lo], pfx + '_eq')
        lo_w = self.node('Min', [lo, zero], pfx + '_low')
        hi_w = self.node('Max', [hi, zero], pfx + '_hiw')
        lo2 = self.node('Where', [eq, lo_w, lo], pfx + '_lo2')
        hi2 = self.node('Where', [eq, hi_w, hi], pfx + '_hi2')
        rng = self.node('Sub', [hi2, lo2], pfx + '_rng')
        pos = self.node('Greater', [rng, zero], pfx + '_pos')
        rng_safe = self.node('Where', [pos, rng, self.init(np.array(1.0, np.float32), pfx + '_one')], pfx + '_rngs')
        qs = self.node('Where', [pos, self.node('Div', [c255, rng_safe], pfx + '_255d'), zero], pfx + '_qs')
        sx = self.node('Where', [pos, self.node('Div', [rng_safe, c255], pfx + '_d255'), zero], pfx + '_sx')
        neg = self.node('Neg', [lo2], pfx + '_neg')
        mq = self.node('Mul', [neg, qs], pfx + '_mq')
        rd = self.node('Round', [mq], pfx + '_rd')
        m128 = self.node('Sub', [rd, self.init(np.array(128.0, np.float32), pfx + '_128')], pfx + '_zp0')
        zp = self.node('Where', [pos, m128, zero], pfx + '_zp')
        xq_m = self.node('Mul', [x2, qs], pfx + '_xqm')
        xq_a = self.node('Add', [xq_m, zp], pfx + '_xqa')
        xq_r = self.node('Round', [xq_a], pfx + '_xqr')
        xq = self.node('Clip', [xq_r, cneg128, c127], pfx + '_xq')
        xc = self.node('Sub', [xq, zp], pfx + '_xc')
        mm = self.node('MatMul', [wf, xc], pfx + '_mm')
        sc = self.node('Mul', [mm, s_col], pfx + '_sc')
        if c is not None:
            ax0 = self.init(np.array([0], np.int64), pfx + '_ax0')
            cs = self.node('ReduceSum', [xc, ax0], pfx + '_cs', keepdims=1)
            ct = self.node('Mul', [c_col, cs], pfx + '_ct')
            sc = self.node('Add', [sc, ct], pfx + '_sct')
        sy = self.node('Mul', [sc, sx], pfx + '_sy')
        y = self.node('Add', [sy, b_col], pfx + '_y')
        # shape back [1,M,H,W]
        shx = self.node('Shape', [x], pfx + '_shx')
        st = self.init(np.array([2], np.int64), pfx + '_st')
        en = self.init(np.array([4], np.int64), pfx + '_en')
        ax = self.init(np.array([0], np.int64), pfx + '_ax')
        hw = self.node('Slice', [shx, st, en, ax], pfx + '_hw')
        lead = self.init(np.array([1, M], np.int64), pfx + '_lead')
        osh = self.node('Concat', [lead, hw], pfx + '_osh', axis=0)
        out = self.node('Reshape', [y, osh], pfx + '_out')
        return out


def build_model(src, hw, mode, float_set):
    m = onnx.load(src)
    g = m.graph
    h2, w2 = resized(hw)
    for n in g.node:
        if n.name == 'Resize_33':
            g.initializer.append(nh.from_array(np.array([1, 3, h2, w2], np.int64), 'resize33_sizes_const'))
            n.input[3] = 'resize33_sizes_const'
    init = {i.name: nh.to_array(i) for i in g.initializer}
    b = Builder(g)
    for n in g.node:
        if mode != 'none' and n.op_type == 'Conv' and n.input[1] in init:
            w = init[n.input[1]]
            if w.shape[2:] == (1, 1) and n.name not in float_set and n.output[0] not in float_set:
                bias = init.get(n.input[2]) if len(n.input) > 2 and n.input[2] else None
                out = b.dql(n.input[0], w, bias, mode, n.name)
                # rename last output to original tensor name; all prior node outputs unique
                b.nodes[-1].output[0] = n.output[0]
                continue
        b.nodes.append(n)
    del g.node[:]
    g.node.extend(b.nodes)
    del g.initializer[:]
    g.initializer.extend(b.inits)
    del g.value_info[:]
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', default='northstar/models/det_g3d_T560_fp16.onnx')
    ap.add_argument('--input', required=True)
    ap.add_argument('--shape', required=True)
    ap.add_argument('--mode', choices=['none', 'sym', 'asym'], default='none')
    ap.add_argument('--float', default='')
    ap.add_argument('--out', default='')
    ap.add_argument('--threads', type=int, default=4)
    a = ap.parse_args()
    dims = [int(x) for x in a.shape.split('x')]
    hw = dims[2], dims[3]
    fs = set(x for x in a.float.split(',') if x)
    m = build_model(a.model, hw, a.mode, fs)
    tmp = f'/tmp/det_sim_{a.mode}_{hw[0]}x{hw[1]}.onnx'
    onnx.save(m, tmp)
    import onnxruntime as ort
    so = ort.SessionOptions()
    so.intra_op_num_threads = a.threads
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    s = ort.InferenceSession(tmp, so, providers=['CPUExecutionProvider'])
    x = np.fromfile(a.input, np.float32).reshape(dims)
    import time
    t = time.time()
    o = s.run(None, {s.get_inputs()[0].name: x})[0]
    print('out', o.shape, 'time', round(time.time() - t, 3), 'min/max/mean', float(o.min()), float(o.max()), float(o.mean()))
    if a.out:
        o.astype(np.float32).tofile(a.out)


if __name__ == '__main__':
    main()
