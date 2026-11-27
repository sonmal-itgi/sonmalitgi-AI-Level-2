#!/usr/bin/env python3
"""
웹캠 테스트 분석: 서버가 KSL_SAVE_DIR에 저장한 시도들(<시각>_<목표>.json + .npy)을 집계한다.

출력
  - 콘솔: 단어별 시도 수·정답 수·정답률·평균 목표 확률·가장 많이 헷갈린 단어·평균 fps·손 보인 비율
  - <attempts>/summary.csv          단어별 집계
  - <attempts>/confusion.csv        목표(행) × 예측 1위(열) 횟수
  - <attempts>/gif/*.gif            (--gif) 틀린 시도의 스켈레톤 GIF (거울 모드, 따라 하기 GIF와 같은 방향)

사용 예 (ai_server 폴더에서 테스트했다면):
  python analyze_attempts.py --attempts ai_server/attempts
  python analyze_attempts.py --attempts ai_server/attempts --gif           # 틀린 시도 GIF까지
  python analyze_attempts.py --attempts ai_server/attempts --since 20261126_1900   # 이 시각 이후만
"""
import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np


def load(attempts, since):
    rows = []
    for jp in sorted(Path(attempts).glob("*.json")):
        if jp.name in ("summary.json",):
            continue
        stamp = "_".join(jp.stem.split("_")[:2])           # 20261126_191530
        if since and stamp < since:
            continue
        r = json.loads(jp.read_text(encoding="utf-8"))
        if r.get("type") != "result" or not r.get("target"):
            continue
        r["_name"] = jp.stem
        r["_npy"] = jp.with_suffix(".npy")
        rows.append(r)
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--attempts", default="ai_server/attempts")
    ap.add_argument("--since", default=None, help="YYYYMMDD_HHMM 형식. 이 시각 이후 시도만")
    ap.add_argument("--gif", action="store_true", help="틀린 시도의 스켈레톤 GIF 만들기")
    args = ap.parse_args()

    rows = load(args.attempts, args.since)
    if not rows:
        raise SystemExit(f"분석할 시도가 없습니다: {args.attempts} (서버를 KSL_SAVE_DIR로 켰는지, 목표 단어를 골랐는지 확인)")

    label = {}
    by = defaultdict(list)
    for r in rows:
        top1 = r["top"][0]
        for t in r["top"]:
            label[t["id"]] = t.get("label") or t["id"]
        r["_pred"] = top1["id"]
        by[r["target"]].append(r)
    name = lambda w: label.get(w, w)   # noqa: E731

    out_rows = []
    print(f"{'단어':8s} {'시도':>4s} {'정답':>4s} {'정답률':>6s} {'평균목표확률':>10s}  {'자주 헷갈린 단어':16s} {'fps':>5s}  손보임(왼/오)")
    tot = ok_tot = 0
    for wid in sorted(by, key=lambda w: name(w)):
        rs = by[wid]
        n = len(rs)
        ok = sum(bool(r.get("correct")) for r in rs)
        tp = np.mean([r.get("target_prob", 0) for r in rs])
        wrong = Counter(r["_pred"] for r in rs if r["_pred"] != wid)
        conf = ", ".join(f"{name(w)}×{c}" for w, c in wrong.most_common(2)) or "-"
        fps = np.mean([r["fps"] for r in rs if r.get("fps")]) if any(r.get("fps") for r in rs) else float("nan")
        hl = np.mean([r.get("hand_visible", {}).get("left", np.nan) for r in rs])
        hr = np.mean([r.get("hand_visible", {}).get("right", np.nan) for r in rs])
        print(f"{name(wid):8s} {n:4d} {ok:4d} {ok / n:6.0%} {tp:10.2f}  {conf:16s} {fps:5.1f}  {hl:.2f}/{hr:.2f}")
        out_rows.append(dict(word=name(wid), word_id=wid, attempts=n, correct=ok, accuracy=round(ok / n, 3),
                             mean_target_prob=round(float(tp), 3), confused_with=conf,
                             mean_fps=round(float(fps), 1), hand_left=round(float(hl), 2), hand_right=round(float(hr), 2)))
        tot += n
        ok_tot += ok
    print(f"\n전체: {ok_tot}/{tot} ({ok_tot / tot:.1%}), 단어 {len(by)}개")

    base = Path(args.attempts)
    with open(base / "summary.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(out_rows[0].keys()))
        w.writeheader()
        w.writerows(out_rows)
    words = sorted(set(by) | {r["_pred"] for r in rows}, key=lambda w: name(w))
    with open(base / "confusion.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["목표 \\ 예측"] + [name(x) for x in words])
        for t in words:
            if t in by:
                c = Counter(r["_pred"] for r in by[t])
                w.writerow([name(t)] + [c.get(p, 0) for p in words])
    print(f"저장: {base / 'summary.csv'}, {base / 'confusion.csv'}")

    if args.gif:
        from make_reference_gifs import render_gif
        gdir = base / "gif"
        gdir.mkdir(exist_ok=True)
        made = 0
        for r in rows:
            if r.get("correct") or not r["_npy"].exists():
                continue
            a = np.load(r["_npy"])
            s, e = r.get("used_frames", [0, len(a)])
            title = f"목표 {name(r['target'])} → 예측 {name(r['_pred'])} ({r['top'][0]['prob']:.2f})"
            render_gif(a[s:e], title, gdir / f"{r['_name']}.gif", fps=15, mirror=True)
            made += 1
        print(f"틀린 시도 GIF {made}개: {gdir}")


if __name__ == "__main__":
    main()