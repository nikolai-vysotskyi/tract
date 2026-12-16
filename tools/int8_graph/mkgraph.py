"""Graph/layout-aware int8 twin generator for tract (branch int8v3-graph).

Based on lanes/int8_work/mkdqg.py (1x1 Conv / const MatMul -> DynQuantLinear, per-row affine grid weights when the
float weights sit on one). Adds model-level graph passes, each toggleable:
  --fold-affine   fold per-channel Mul(scale)+Add(bias) after a Conv into the Conv weights/bias (exact for weights on
                  an affine int8 grid: scaling a row keeps it on the grid)
  --hardswish     rewrite decomposed x*(clip(x/6+0.5,0,1)) chains to ONNX HardSwish
  --pool2conv     rewrite AveragePool 2x2/stride2/pads0 (count_include_pad) as a grouped 2x2 stride2 Conv with 0.25
  --head-orig     default: keep original head (Transpose -> [frames,160] -> Conv 1x1 [frames,..])
  --head-rowmajor head Conv_148/175 run as 1x1 convs on the channel-first [1,C,1,W] tensor (DQL row-major layout),
                  Transpose only the final [1,1081,1,W] output to [1,W,1081]
  --fuse-head-conv keep? (reserved)
usage: mkgraph.py SRC DST [flags]
"""
import argparse
import sys
import numpy as np
import onnx
from onnx import helper as h, numpy_helper as nh


def sym_rows(w):
    s = np.abs(w).max(axis=1, keepdims=True) / 127.0
    s = np.where(s == 0, 1.0, s).astype(np.float32)
    return np.clip(np.round(w / s), -127, 127).astype(np.int8), s.reshape(-1)


def grid_rows(w):
    """(q i8, s f32, c f32, max |s*q+c - w| / s) when every row is on an affine grid of at most 256 levels, else None."""
    q = np.zeros(w.shape, np.int8)
    s = np.zeros(w.shape[0], np.float32)
    c = np.zeros(w.shape[0], np.float32)
    worst = 0.0
    for i, row in enumerate(w.astype(np.float64)):
        u = np.unique(row)
        if len(u) == 1:
            s[i], c[i] = 1.0, u[0]
            continue
        fit = None
        for j in range(1, 9):
            s0 = np.diff(u).min() / j
            top = int(round((u[-1] - u[0]) / s0))
            if top > 255:
                break
            sc = (u[-1] - u[0]) / top
            idx = np.round((row - u[0]) / sc)
            z = top // 2 if top <= 254 else 128
            s32, c32 = np.float32(sc), np.float32(u[0] + z * sc)
            qi = idx - z
            err = np.abs(np.float64(s32) * qi + np.float64(c32) - row).max() / sc
            if err < 1e-3:
                fit = (s32, c32, qi, err)
                break
        if fit is None:
            return None
        s32, c32, qi, err = fit
        worst = max(worst, err)
        q[i], s[i], c[i] = qi.astype(np.int8), s32, c32
    return q, s, c, worst


def attr(n, name, default=None):
    for t in n.attribute:
        if t.name == name:
            return onnx.helper.get_attribute_value(t)
    return default


def shape_map(m):
    from onnx import shape_inference
    mi = shape_inference.infer_shapes(m, strict_mode=False)
    vi = {}
    for v in list(mi.graph.value_info) + list(mi.graph.input) + list(mi.graph.output):
        tt = v.type.tensor_type
        if tt.HasField('shape'):
            vi[v.name] = [d.dim_value if d.HasField('dim_value') and d.dim_value > 0 else None for d in tt.shape.dim]
    return vi


def broadcast_channel_ok(cshape, xshape, ch_axis=1):
    """cshape (no leading 1s beyond rank) broadcasts onto xshape and only varies along ch_axis."""
    if len(cshape) > len(xshape):
        return False
    padded = (1,) * (len(xshape) - len(cshape)) + tuple(cshape)
    if any(p != 1 and p != d for p, d in zip(padded, xshape) if d is not None):
        return False
    for ax, p in enumerate(padded):
        if p != 1 and ax != ch_axis:
            return False
    return padded[ch_axis] in (1, xshape[ch_axis])


def consumers(nodes):
    c = {}
    for i, n in enumerate(nodes):
        for t in n.input:
            c.setdefault(t, []).append(i)
    return c


def pass_fold_affine(nodes, init, shapes, only=None, scalar=False):
    """Fold Mul(x, scale[C,1]) + Add(., bias[C,1]) after a Conv into the Conv weight/bias.

    only: optional set of Conv node names to fold (None = all).
    scalar: also fold scalar Mul+Add (SE hard-sigmoid scale/bias) into the Conv."""
    changed = 0
    while True:
        prod = {}
        for i, n in enumerate(nodes):
            for t in n.output:
                prod[t] = i
        cons = consumers(nodes)
        found = False
        for i, n in enumerate(nodes):
            if n.op_type != 'Mul':
                continue
            a, b = n.input[0], n.input[1]
            if a in init and b not in init:
                x, cname = b, a
            elif b in init and a not in init:
                x, cname = a, b
            else:
                continue
            if x not in prod or len(cons.get(n.output[0], [])) != 1:
                continue
            j = cons[n.output[0]][0]
            add = nodes[j]
            if add.op_type != 'Add':
                continue
            if add.input[0] == n.output[0] and add.input[1] in init:
                bname = add.input[1]
            elif add.input[1] == n.output[0] and add.input[0] in init:
                bname = add.input[0]
            else:
                continue
            # follow single-consumer view ops (Squeeze/Unsqueeze/Reshape/Identity) back to a Conv
            view_chain = []
            cur_t = x
            pnode = None
            while True:
                pi = prod.get(cur_t)
                if pi is None:
                    break
                pn = nodes[pi]
                if pn.op_type == 'Conv':
                    pnode = pn
                    break
                if pn.op_type in ('Squeeze', 'Unsqueeze', 'Reshape', 'Identity') and len(cons.get(cur_t, [])) == 1:
                    view_chain.append(pn)
                    cur_t = pn.input[0]
                    continue
                break
            if pnode is None or pnode.input[1] not in init:
                continue
            if only is not None and pnode.name not in only:
                continue
            w = init[pnode.input[1]]
            c = init[cname]
            bias = init[bname]
            C = w.shape[0]
            xs = shapes.get(x)
            if xs is None or len(xs) < 3 or xs[1] != C:
                continue
            is_scalar = (c.size == 1 and bias.size == 1)
            if is_scalar:
                if not scalar:
                    continue
                cf = c.reshape([1] * w.ndim).astype(np.float32)
                bf = bias.reshape([1]).astype(np.float32)
                w2 = (w.astype(np.float32) * cf).astype(np.float32)
                if len(pnode.input) > 2 and pnode.input[2] in init:
                    b0 = init[pnode.input[2]].astype(np.float32).reshape([C])
                else:
                    b0 = np.zeros(C, np.float32)
                b2 = (b0 * cf.reshape([1]) + bias.reshape([1]).astype(np.float32)).astype(np.float32)
            else:
                if not broadcast_channel_ok(c.shape, xs, 1) or not broadcast_channel_ok(bias.shape, xs, 1):
                    continue
                if np.prod([d for d in c.shape if d != 1]) != C or np.prod([d for d in bias.shape if d != 1]) != C:
                    continue
                cf = c.reshape([C] + [1] * (w.ndim - 1)).astype(np.float32)
                bf = bias.reshape([C]).astype(np.float32)
                w2 = (w.astype(np.float32) * cf).astype(np.float32)
                if len(pnode.input) > 2 and pnode.input[2] in init:
                    b0 = init[pnode.input[2]].astype(np.float32).reshape([C])
                else:
                    b0 = np.zeros(C, np.float32)
                b2 = (b0 * cf.reshape([C]) + bias.reshape([C]).astype(np.float32)).astype(np.float32)
            wn, bn = pnode.output[0] + '_foldw', pnode.output[0] + '_foldb'
            init[wn] = w2
            init[bn] = b2
            pnode.input[1] = wn
            if len(pnode.input) > 2:
                pnode.input[2] = bn
            else:
                pnode.input.append(bn)
            out = add.output[0]
            # the op feeding the Mul (view op or the Conv itself) now writes the Add output name
            last = view_chain[0] if view_chain else pnode
            last.output[0] = out
            new_shapes = dict(shapes)
            new_shapes[out] = xs
            shapes = new_shapes
            nodes_new = [nn for k, nn in enumerate(nodes) if k not in (i, j)]
            nodes[:] = nodes_new
            changed += 1
            found = True
            break
        if not found:
            break
    return changed


def pass_hardswish(nodes, init):
    """Mul(x,c=1/6) -> Add(.,0.5) -> Clip(0,1) -> Mul(.,x)  ==>  HardSwish(x)."""
    changed = 0
    while True:
        prod = {}
        for i, n in enumerate(nodes):
            for t in n.output:
                prod[t] = i
        cons = consumers(nodes)
        found = False
        for i, n in enumerate(nodes):
            if n.op_type != 'Mul':
                continue
            a, b = n.input[0], n.input[1]
            if a in init and b not in init:
                x, c = b, float(np.ravel(init[a])[0])
            elif b in init and a not in init:
                x, c = a, float(np.ravel(init[b])[0])
            else:
                continue
            if abs(c - 1.0 / 6.0) > 1e-4 or x in init:
                continue
            if len(cons.get(n.output[0], [])) != 1:
                continue
            add = nodes[cons[n.output[0]][0]]
            if add.op_type != 'Add':
                continue
            if add.input[0] == n.output[0] and add.input[1] in init:
                bb = float(np.ravel(init[add.input[1]])[0])
            elif add.input[1] == n.output[0] and add.input[0] in init:
                bb = float(np.ravel(init[add.input[0]])[0])
            else:
                continue
            if abs(bb - 0.5) > 1e-4 or len(cons.get(add.output[0], [])) != 1:
                continue
            clip = nodes[cons[add.output[0]][0]]
            if clip.op_type != 'Clip' or len(clip.input) != 3:
                continue
            lo, hi = init.get(clip.input[1]), init.get(clip.input[2])
            if lo is None or hi is None or abs(float(np.ravel(lo)[0])) > 1e-6 or abs(float(np.ravel(hi)[0]) - 1.0) > 1e-6:
                continue
            if len(cons.get(clip.output[0], [])) != 1:
                continue
            mul2 = nodes[cons[clip.output[0]][0]]
            if mul2.op_type != 'Mul':
                continue
            ins = [mul2.input[0], mul2.input[1]]
            if clip.output[0] not in ins or x not in ins:
                continue
            hs = h.make_node('HardSwish', [x], [mul2.output[0]], name='hs_' + mul2.output[0])
            idxs = {i, cons[n.output[0]][0], cons[add.output[0]][0], cons[clip.output[0]][0]}
            nodes[:] = [nn for k, nn in enumerate(nodes) if k not in idxs] + [hs]
            changed += 1
            found = True
            break
        if not found:
            break
    return changed


def pass_pool2conv(nodes, init, shapes):
    """AveragePool 2x2 stride 2 pads 0 count_include_pad -> grouped Conv 2x2 stride 2 weights 0.25."""
    changed = 0
    for i, n in enumerate(nodes):
        if n.op_type != 'AveragePool':
            continue
        ks = attr(n, 'kernel_shape')
        st = attr(n, 'strides', ks)
        pd = attr(n, 'pads', [0] * (2 * len(ks)))
        cm = attr(n, 'ceil_mode', 0)
        cip = attr(n, 'count_include_pad', 0)
        if list(ks) != [2, 2] or list(st) != [2, 2] or any(p != 0 for p in pd) or cm != 0:
            continue
        # pads 0 -> every window is full 2x2, so count_include_pad does not matter
        if cip not in (0, 1):
            continue
        xs = shapes.get(n.input[0])
        if xs is None or len(xs) != 4 or xs[1] is None:
            continue
        C = xs[1]
        wname = n.output[0] + '_p2w'
        init[wname] = np.full((C, 1, 2, 2), 0.25, np.float32)
        nn = h.make_node('Conv', [n.input[0], wname], list(n.output), name='p2c_' + n.output[0],
                         group=C, kernel_shape=[2, 2], strides=[2, 2], pads=[0, 0, 0, 0], dilations=[1, 1])
        nodes[i] = nn
        changed += 1
    return changed


def pass_resize2conv(nodes, init, shapes):
    """Resize linear half_pixel scales [1,1,0.5,1] on [N,C,H,W] with even H -> grouped Conv 2x1 stride (2,1) weights 0.5.

    With half_pixel and scale 0.5 on H, output row i samples input at 2*i+0.5, i.e. the mean of rows 2*i and 2*i+1.
    """
    changed = 0
    for i, n in enumerate(nodes):
        if n.op_type != 'Resize':
            continue
        if attr(n, 'mode') not in (b'linear', 'linear', None):
            continue
        ctm = attr(n, 'coordinate_transformation_mode')
        if ctm not in (b'half_pixel', 'half_pixel', None):
            continue
        # scales are either input 2 (X, roi, scales, ...) or input 3 (X, roi, scales)
        sc = None
        for idx in (2, 3):
            if len(n.input) > idx and n.input[idx] in init:
                sc = init[n.input[idx]].astype(np.float32).reshape(-1)
                break
        if sc is None or len(sc) != 4:
            continue
        if not (abs(sc[0] - 1) < 1e-6 and abs(sc[1] - 1) < 1e-6 and abs(sc[2] - 0.5) < 1e-6 and abs(sc[3] - 1) < 1e-6):
            continue
        xs = shapes.get(n.input[0])
        if xs is None or len(xs) != 4 or xs[1] is None or xs[2] is None or xs[2] % 2:
            continue
        C = xs[1]
        wname = n.output[0] + '_r2w'
        init[wname] = np.full((C, 1, 2, 1), 0.5, np.float32)
        nn = h.make_node('Conv', [n.input[0], wname], list(n.output), name='r2c_' + n.output[0],
                         group=C, kernel_shape=[2, 1], strides=[2, 1], pads=[0, 0, 0, 0], dilations=[1, 1])
        nodes[i] = nn
        changed += 1
    return changed


def pass_drop_identity_shapes(nodes, init):
    """Drop Squeeze(axes) + Unsqueeze(axes) pairs around a rank-4 tensor (H=1 view round trip)."""
    changed = 0
    while True:
        cons = consumers(nodes)
        prod = {}
        for n in nodes:
            for t in n.output:
                prod[t] = n
        found = False
        for i, sq in enumerate(nodes):
            if sq.op_type != 'Squeeze' or len(cons.get(sq.output[0], [])) != 1:
                continue
            us = nodes[cons[sq.output[0]][0]]
            if us.op_type != 'Unsqueeze' or sq.input[0] not in prod:
                continue
            ax_s = init.get(sq.input[1]) if len(sq.input) > 1 else None
            ax_u = init.get(us.input[1]) if len(us.input) > 1 else None
            if ax_s is None or ax_u is None or not np.array_equal(ax_s, ax_u):
                continue
            out = us.output[0]
            for n in nodes:
                n.input[:] = [sq.input[0] if x == out else x for x in n.input]
            nodes[:] = [n for n in nodes if n is not sq and n is not us]
            changed += 1
            found = True
            break
        if not found:
            break
    return changed


def pass_gap_split(nodes, shapes):
    """GlobalAveragePool [N,C,H,W] -> ReduceMean(axes=[3]) -> ReduceMean(axes=[2]) (contiguous-width pass first)."""
    changed = 0
    for i, n in enumerate(nodes):
        if n.op_type != 'GlobalAveragePool':
            continue
        xs = shapes.get(n.input[0])
        if xs is None or len(xs) != 4:
            continue
        out = n.output[0]
        mid = out + '_gm'
        n1 = h.make_node('ReduceMean', [n.input[0]], [mid], name=out + '_gap_w', axes=[3], keepdims=1)
        n2 = h.make_node('ReduceMean', [mid], [out], name=out + '_gap_h', axes=[2], keepdims=1)
        nodes[i] = n1
        nodes.append(n2)
        changed += 1
    return changed


def pass_head_rowmajor(nodes):
    """Keep head Conv_148/Conv_175 as 1x1 convs on [1,C,1,W] (row-major DQL), transpose only the final output."""
    byout = {}
    for n in nodes:
        for t in n.output:
            byout[t] = n
    # find the Conv nodes preceded by Transpose(perm=[0,2,1]) -> Reshape(...,[-1,C,1,1]) pattern
    # specifically the two head convs: the first 1x1 conv whose input comes through Transpose perm [0,2,1] then Reshape
    tgt = []
    for n in nodes:
        if n.op_type == 'Transpose' and list(attr(n, 'perm')) == [0, 2, 1]:
            src = n.input[0]
            tgt.append((n, src))
    if len(tgt) != 1:
        return False, None
    tr, x = tgt[0]
    # consumer chain: tr -> Reshape -> Conv_148 -> (Reshape -> Reshape?) -> Conv_175 -> shape ops -> Reshape_199 -> Softmax
    cons = consumers(nodes)
    # follow from tr.output[0]
    def single_next(nodes, tname):
        c = consumers(nodes).get(tname, [])
        return nodes[c[0]] if len(c) == 1 else None
    rs = next((nodes[k] for k in cons.get(tr.output[0], []) if nodes[k].op_type == 'Reshape'), None)
    if rs is None:
        return False, None
    c148 = single_next(nodes, rs.output[0])
    if c148 is None or c148.op_type != 'Conv':
        return False, None
    # from c148 output follow Reshape chain to c175 (other consumers are Shape arithmetic on the same tensor)
    cur = c148.output[0]
    chain = []
    while True:
        c = cons.get(cur, [])
        nn = next((nodes[k] for k in c if nodes[k].op_type in ('Conv', 'Reshape')), None)
        if nn is None:
            return False, None
        if nn.op_type == 'Conv':
            c175 = nn
            break
        chain.append(nn)
        cur = nn.output[0]
        if len(chain) > 6:
            return False, None
    # find Softmax downstream and the nodes on the path from c175 output to Softmax (exclusive)
    tail = []
    cur = c175.output[0]
    while True:
        c = consumers(nodes).get(cur, [])
        if len(c) != 1:
            return False, None
        nn = nodes[c[0]]
        if nn.op_type == 'Softmax':
            sm = nn
            break
        tail.append(nn)
        cur = nn.output[0]
        if len(tail) > 20:
            return False, None
    # rewrite: x [1,C,W] -> Unsqueeze axis2 -> c148 -> c175 -> Squeeze axis2 -> Transpose [0,2,1] -> softmax
    def fresh(p):
        k = 0
        while f'{p}_{k}' in byout:
            k += 1
        return f'{p}_{k}'
    ax2 = 'hrm_axis2'
    u = h.make_node('Unsqueeze', [x, ax2], [fresh('hrm_u')], name='hrm_unsq')
    shapes_ax = h.make_node('Constant', [], [ax2], name='hrm_ax2c', value=nh.from_array(np.array([2], np.int64)))
    sq = h.make_node('Squeeze', [c175.output[0], ax2], [fresh('hrm_sq')], name='hrm_sq')
    tp = h.make_node('Transpose', [sq.output[0]], [fresh('hrm_tp')], name='hrm_tr', perm=[0, 2, 1])
    c148.input[0] = u.output[0]
    c175.input[0] = c148.output[0]
    sm.input[0] = tp.output[0]
    drop = {id(tr), id(rs)}
    for nn in chain:
        drop.add(id(nn))
    for nn in tail:
        drop.add(id(nn))
    newnodes = [nn for nn in nodes if id(nn) not in drop] + [shapes_ax, u, sq, tp]
    nodes[:] = newnodes
    return True, None


def build(args):
    m = onnx.load(args.src)
    g = m.graph
    init = {i.name: nh.to_array(i).copy() for i in g.initializer}
    shapes = shape_map(m)
    nodes = list(g.node)
    log = []
    if args.fold_affine or args.fold_scalar:
        only = set(args.fold_convs.split(',')) if args.fold_convs else None
        n = pass_fold_affine(nodes, init, shapes, only=only, scalar=args.fold_scalar)
        log.append(f'fold_affine {n}')
        # refresh shapes for later passes (names preserved)
    if args.hardswish:
        n = pass_hardswish(nodes, init)
        log.append(f'hardswish {n}')
    if args.pool2conv:
        n = pass_pool2conv(nodes, init, shapes)
        log.append(f'pool2conv {n}')
    if args.resize2conv:
        n = pass_resize2conv(nodes, init, shapes)
        log.append(f'resize2conv {n}')
    if args.gap_split:
        n = pass_gap_split(nodes, shapes)
        log.append(f'gap_split {n}')
    if args.drop_identity_shapes:
        n = pass_drop_identity_shapes(nodes, init)
        log.append(f'drop_identity_shapes {n}')
    if args.head == 'rowmajor':
        ok, _ = pass_head_rowmajor(nodes)
        log.append(f'head_rowmajor {ok}')
        if not ok:
            raise SystemExit('head_rowmajor pattern not found')
    # drop dead nodes (e.g. shape arithmetic left unused by rewrites)
    prod = {}
    for n in nodes:
        for t in n.output:
            prod[t] = n
    keep = set()
    stack = [o.name for o in g.output]
    while stack:
        t = stack.pop()
        n = prod.get(t)
        if n is None or id(n) in keep:
            continue
        keep.add(id(n))
        stack.extend(i for i in n.input if i)
    nodes = [n for n in nodes if id(n) in keep]
    # now quantise 1x1 convs / const MatMuls
    new_nodes, new_init = [], []
    stats = []

    def emit(n, w2d, bias, k_axis):
        p = f'{n.output[0]}_dql'
        grid = grid_rows(w2d)
        if grid:
            wq, ws, wc, worst = grid
            stats.append((p, w2d.shape, 'grid', worst))
        else:
            wq, ws = sym_rows(w2d)
            stats.append((p, w2d.shape, 'sym', None))
        ins = [n.input[0], p + '_wq', p + '_ws']
        new_init.extend([nh.from_array(wq, p + '_wq'), nh.from_array(ws, p + '_ws')])
        if bias is None and grid:
            bias = np.zeros(w2d.shape[0], np.float32)
        if bias is not None:
            ins.append(p + '_b')
            new_init.append(nh.from_array(bias.astype(np.float32), p + '_b'))
        if grid:
            ins.append(p + '_wc')
            new_init.append(nh.from_array(wc, p + '_wc'))
        new_nodes.append(h.make_node('DynQuantLinear', ins, [n.output[0]], k_axis=k_axis, name=p))

    float_set = set(args.float_convs.split(',')) if args.float_convs else set()
    for n in nodes:
        a = {t.name: t for t in n.attribute}
        if not args.no_quant:
            if n.op_type == 'Conv' and n.input[1] in init:
                w = init[n.input[1]]
                grp = a['group'].i if 'group' in a else 1
                if grp == 1 and w.shape[2:] == (1, 1):
                    if n.name in float_set or n.output[0] in float_set:
                        new_nodes.append(n)
                        continue
                    bias = init.get(n.input[2]) if len(n.input) > 2 and n.input[2] else None
                    emit(n, w.reshape(w.shape[0], w.shape[1]), bias, 1)
                    continue
            if n.op_type == 'MatMul' and n.input[1] in init:
                w = init[n.input[1]]
                if w.ndim == 2:
                    if n.name in float_set or n.output[0] in float_set:
                        new_nodes.append(n)
                        continue
                    emit(n, np.ascontiguousarray(w.T), None, -1)
                    continue
        new_nodes.append(n)
    # rebuild graph
    del g.node[:]
    g.node.extend(new_nodes)
    del g.initializer[:]
    keep_names = set()
    for i in init:
        if any(i in n.input for n in g.node):
            g.initializer.append(nh.from_array(init[i], i))
            keep_names.add(i)
    g.initializer.extend(new_init)
    # drop stale value_info (shapes changed) to avoid loader confusion
    del g.value_info[:]
    for n in g.node:
        for t in n.output:
            if any(i.name == t for i in g.initializer):
                raise SystemExit(f'name clash {t}')
    onnx.save(m, args.dst)
    ng = sum(1 for s in stats if s[2] == 'grid')
    print(args.dst, 'nodes', len(g.node), 'quantised', len(stats), 'grid', ng, '; '.join(log))
    for s in stats:
        if s[2] != 'grid':
            print('  symmetric fallback', s[0], s[1])


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('src')
    ap.add_argument('dst')
    ap.add_argument('--fold-affine', action='store_true')
    ap.add_argument('--fold-convs', default='', help='comma separated Conv names to fold (default all)')
    ap.add_argument('--fold-scalar', action='store_true', help='also fold scalar Mul+Add (SE hard-sigmoid) into Conv')
    ap.add_argument('--hardswish', action='store_true')
    ap.add_argument('--pool2conv', action='store_true')
    ap.add_argument('--resize2conv', action='store_true', help='Resize linear half_pixel x0.5 on H -> grouped Conv 2x1')
    ap.add_argument('--gap-split', action='store_true')
    ap.add_argument('--drop-identity-shapes', action='store_true', help='drop Squeeze+Unsqueeze identity pairs')
    ap.add_argument('--head', choices=['orig', 'rowmajor'], default='orig')
    ap.add_argument('--float-convs', default='', help='comma separated Conv/MatMul node names or output tensors to leave float')
    ap.add_argument('--no-quant', action='store_true')
    build(ap.parse_args())
