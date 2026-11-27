#!/usr/bin/env python3
"""
진단: fps_flag=sub 클립에 수어 동작이 실제로 들어 있는지 ok 클립과 비교.

클립마다 계산:
  active : 한 손이라도 손목이 수어 위치(목 아래 rest_y=1.0 어깨너비 이내)로 올라온 프레임 비율
  motion : 프레임당 손목 이동량 평균 (어깨너비 단위)
sub 클립이 ok보다 둘 다 확연히 낮으면 → 잘라낸 구간에 수어가 없음 (keypoint가 영상 앞부분만 있는 등)

사용 예:  python check_sub_motion.py
"""
import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

from word_dataset import B_LWRI, B_RWRI, Config, interp_short_gaps, mask_low_conf, normalize


def clip_stats(arr, cfg):
    xy = normalize(interp_short_gaps(mask_low_conf(arr, cfg.conf_thr), cfg.max_gap))
    w = xy[:, [B_LWRI, B_RWRI]]                          # (T, 2, 2)
    y = np.nan_to_num(w[..., 1], nan=np.inf)
    active = float((y < cfg.rest_y).any(1).mean())
    d = np.linalg.norm(np.diff(w, axis=0), axis=-1)       # (T-1, 2)
    motion = float(np.nanmean(np.nanmax(d, axis=1))) if len(d) else 0.0
    return active, motion


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", default="data/word/manifest.csv")
    ap.add_argument("--max-per-group", type=int, default=400, help="그룹당 최대 클립 수 (속도)")
    args = ap.parse_args()

    cfg = Config()
    root = Path(args.manifest).parent
    with open(args.manifest, encoding="utf-8-sig") as f:
        rows = [r for r in csv.DictReader(f) if r.get("fps_flag") in ("ok", "sub", "near")]

    groups = defaultdict(list)
    for r in rows:
        groups[(r["signer"], r["fps_flag"])].append(r)

    rng = np.random.default_rng(0)
    print(f"{'수어자':8s} {'flag':5s} {'클립':>6s} | {'active 중앙값':>12s} {'motion 중앙값':>12s} | {'active<0.2 비율':>14s}")
    for (sg, fl), rs in sorted(groups.items()):
        if len(rs) > args.max_per_group:
            rs = [rs[i] for i in rng.choice(len(rs), args.max_per_group, replace=False)]
        st = []
        for r in rs:
            p = root / r["path"]
            if p.exists():
                st.append(clip_stats(np.load(p), cfg))
        if not st:
            continue
        a, m = np.array(st).T
        print(f"{sg:8s} {fl:5s} {len(st):6d} | {np.median(a):12.2f} {np.median(m):12.3f} | {(a < 0.2).mean():14.0%}")


if __name__ == "__main__":
    main()