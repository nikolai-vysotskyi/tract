import sys, os, glob, argparse
import numpy as np, onnx, onnxruntime as ort
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sim_ort

HIRES = ['Conv_50','Conv_67','Conv_79','Conv_84','Conv_96','Conv_434','Conv_453','Conv_472','Conv_475']
MID72 = ['Conv_101','Conv_113','Conv_129','Conv_141','Conv_146','Conv_158','Conv_399','Conv_418']
DQL4 = ['Conv_299','Conv_311','Conv_316','Conv_328']


def all_1x1(src):
    m = onnx.load(src)
    init = {i.name: onnx.numpy_helper.to_array(i) for i in m.graph.initializer}
    return [n.name for n in m.graph.node if n.op_type == 'Conv' and n.input[1] in init and init[n.input[1]].shape[2:] == (1, 1)]


def stats(o, r):
    d = np.abs(o - r)
    res = {'max': float(d.max()), 'mean': float(d.mean()), 'p999': float(np.quantile(d, .999))}
    for t in (.35, .4, .5):
        mo, mr = o > t, r > t
        res[f'x{t}'] = float((mo != mr).mean())
        res[f'iou{t}'] = float((mo & mr).sum()) / max(1, int((mo | mr).sum()))
    try:
        import cv2
        cc = []
        for t in (.35, .5):
            a = cv2.connectedComponentsWithStats((o[0,0] > t).astype(np.uint8), 8)[2][1:]
            b = cv2.connectedComponentsWithStats((r[0,0] > t).astype(np.uint8), 8)[2][1:]
            cc.append((int((a[:, cv2.CC_STAT_AREA] >= 4).sum()), int((b[:, cv2.CC_STAT_AREA] >= 4).sum())))
        res['cc'] = cc
    except Exception:
        res['cc'] = []
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--src', default='northstar/models/det_g3d_T560_fp16.onnx')
    ap.add_argument('--data', default='northstar/data')
    ap.add_argument('--threads', type=int, default=4)
    a = ap.parse_args()
    inputs = [('in_det_g3d_T560_fp16_0_1x3x608x384.bin', (1, 3, 608, 384)),
              ('in_det_g3d_T560_fp16_1_1x3x800x704.bin', (1, 3, 800, 704)),
              ('in_det_g3d_T560_fp16_2_1x3x800x704.bin', (1, 3, 800, 704))]
    allc = all_1x1(a.src)
    specs = [
        ('all_sym', 'sym', []),
        ('all_asym', 'asym', []),
        ('dql4', 'sym', [c for c in allc if c not in DQL4]),
        ('hires_float', 'sym', HIRES),
        ('small_only', 'sym', HIRES + MID72),
        ('mid_small', 'sym', HIRES),  # same as hires_float sanity
        ('late_only', 'sym', [c for c in allc if c not in ('Conv_271','Conv_283','Conv_299','Conv_311','Conv_316','Conv_328','Conv_331','Conv_348')]),
    ]
    # build per input shape once
    so = ort.SessionOptions(); so.intra_op_num_threads = a.threads
    base_sess = {}
    for mode, fl in [('none', [])]:
        for fn, dims in inputs:
            key = dims[2:]
            if key in base_sess:
                continue
            m = sim_ort.build_model(a.src, key, 'none', set())
            p = f'/tmp/simnone_{key[0]}x{key[1]}.onnx'; onnx.save(m, p)
            base_sess[key] = ort.InferenceSession(p, so, providers=['CPUExecutionProvider'])
    refs = {}
    for fn, dims in inputs:
        x = np.fromfile(os.path.join(a.data, fn), np.float32).reshape(dims)
        refs[fn] = base_sess[dims[2:]].run(None, {base_sess[dims[2:]].get_inputs()[0].name: x})[0]
        np.save(f'/tmp/ref_{dims[2]}x{dims[3]}_{fn.split("_")[5]}.npy', refs[fn])
    for name, mode, fl in specs:
        sess = {}
        for fn, dims in inputs:
            key = dims[2:]
            if key in sess:
                continue
            m = sim_ort.build_model(a.src, key, mode, set(fl))
            p = f'/tmp/sim_{name}_{key[0]}x{key[1]}.onnx'; onnx.save(m, p)
            sess[key] = ort.InferenceSession(p, so, providers=['CPUExecutionProvider'])
        print(f'=== {name} ({mode}, float {len(fl)})')
        for fn, dims in inputs:
            x = np.fromfile(os.path.join(a.data, fn), np.float32).reshape(dims)
            o = sess[dims[2:]].run(None, {sess[dims[2:]].get_inputs()[0].name: x})[0]
            np.save(f'/tmp/sim_{name}_{dims[2]}x{dims[3]}_{fn.split("_")[5]}.npy', o)
            s = stats(o, refs[fn])
            print(f'  in{fn.split("_")[5]} max {s["max"]:.3f} mean {s["mean"]:.5f} p999 {s["p999"]:.3f} '
                  f'd35 {s["x0.35"]*100:.3f}% d40 {s["x0.4"]*100:.3f}% d50 {s["x0.5"]*100:.3f}% '
                  f'iou35 {s["iou0.35"]:.4f} iou50 {s["iou0.5"]:.4f} cc {s["cc"]}')


if __name__ == '__main__':
    main()
