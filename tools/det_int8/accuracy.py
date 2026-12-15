"""Compare detector probability maps from ns_bench output bins.

usage: accuracy.py DIR [--ref-tag TAG] [--tags TAG,TAG,...] [--inputs INDEX,...]
Output files are DIR/<tag>_<idx>_<shape>.bin (f32 little endian, [1,1,H,W]).
"""
import argparse, glob, os, re
import numpy as np

SHAPES = {0: (1, 1, 576, 384), 1: (1, 1, 576, 512), 2: (1, 1, 576, 512)}


def load(path, idx):
    return np.fromfile(path, np.float32).reshape(SHAPES[idx])


def mask_stats(mask):
    try:
        import cv2
        n, lab, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
        # ignore background (0); components with area >= 4 px
        areas = stats[1:, cv2.CC_STAT_AREA]
        return int((areas >= 4).sum()), int((areas >= 16).sum()), int(mask.sum())
    except Exception:
        return -1, -1, int(mask.sum())


def compare(o, r):
    d = np.abs(o - r)
    res = {
        'max': float(d.max()),
        'mean': float(d.mean()),
        'p999': float(np.quantile(d, 0.999)),
    }
    for t in (0.35, 0.4, 0.5):
        mo, mr = o > t, r > t
        diff = int((mo != mr).sum())
        union = int((mo | mr).sum())
        res[f'x{t}'] = diff / max(1, o.size)
        res[f'iou{t}'] = float((mo & mr).sum()) / max(1, union)
    co, bo, ao = mask_stats(o[0,0] > 0.35)
    cr, br, ar = mask_stats(r[0,0] > 0.35)
    res['cc35'] = (co, cr)
    res['cc16_35'] = (bo, br)
    res['cc50'] = mask_stats(o[0,0] > 0.5)[0], mask_stats(r[0,0] > 0.5)[0]
    res['area35'] = (ao, ar)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('dir')
    ap.add_argument('--ref16', default='real_base_f16')
    ap.add_argument('--ref32', default='real_base_f32')
    ap.add_argument('--tags', required=True)
    ap.add_argument('--inputs', default='0,1,2')
    a = ap.parse_args()
    idxs = [int(x) for x in a.inputs.split(',')]
    for spec in a.tags.split(','):
        tag = spec
        print(f'--- {tag}')
        for i in idxs:
            fo = sorted(glob.glob(f'{a.dir}/{tag}_{i}_*.bin'))
            if not fo:
                print('missing', tag, i); continue
            o = load(fo[0], i)
            for rk, rtag in (('f16', a.ref16), ('f32', a.ref32)):
                fr = sorted(glob.glob(f'{a.dir}/{rtag}_{i}_*.bin'))
                if not fr:
                    continue
                r = load(fr[0], i)
                s = compare(o, r)
                print(f'in{i} vs {rk}: max {s["max"]:.4f} mean {s["mean"]:.6f} p99.9 {s["p999"]:.3f} '
                      f'd>0.5 {s["x0.5"]*100:.3f}% d>0.4 {s["x0.4"]*100:.3f}% d>0.35 {s["x0.35"]*100:.3f}% '
                      f'cc35 {s["cc35"]} cc50 {s["cc50"]} area35 {s["area35"]} iou35 {s["iou0.35"]:.4f} iou40 {s["iou0.4"]:.4f} iou50 {s["iou0.5"]:.4f}')


if __name__ == '__main__':
    main()
