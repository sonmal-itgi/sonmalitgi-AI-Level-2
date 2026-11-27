#!/usr/bin/env python3
"""
웹캠 테스트용 '따라 하기' GIF 만들기: 모델이 아는 단어마다 학습 데이터 클립 하나를 스켈레톤 GIF로.

- 단어 목록은 학습 결과의 classes.json (예: runs/v3_no_sub/classes.json)
- 단어마다 train 수어자 중 --signers 순서대로 첫 번째 정상 클립(ok·near)을 고름
- 기본은 거울 모드(좌우반전): 화면을 보며 거울처럼 따라 하면 됨. 데모 페이지 화면도 거울 모드
- 색: 몸 회색, 수어자의 왼손 빨강, 오른손 파랑 → 파랑을 내 오른손으로 따라 하기

사용 예:
  python make_reference_gifs.py --classes runs/v3_no_sub/classes.json
  → data/word/reference/<번호>_<라벨>_<WORD ID>.gif
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                                   # noqa: E402
from matplotlib.animation import FuncAnimation, PillowWriter      # noqa: E402

for f in ["Malgun Gothic", "NanumGothic", "AppleGothic", "Noto Sans CJK KR"]:
    if any(f == x.name for x in matplotlib.font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = f
        break

LH, RH, BODY = 0, 21, 42
# 상체 12점 로컬 순서: 코, 목, R어깨, R팔꿈치, R손목, L어깨, L팔꿈치, L손목, R눈, L눈, R귀, L귀
BODY_EDGES = [(1, 0), (1, 2), (2, 3), (3, 4), (1, 5), (5, 6), (6, 7), (0, 8), (0, 9), (8, 10), (9, 11)]
HAND_EDGES = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (0, 9), (9, 10), (10, 11),
              (11, 12), (0, 13), (13, 14), (14, 15), (15, 16), (0, 17), (17, 18), (18, 19), (19, 20),
              (5, 9), (9, 13), (13, 17)]
C_BODY, C_L, C_R = "#888888", "#d1495b", "#2e86ab"


def render_gif(a, title, path, fps, mirror):
    xy = a[..., :2].astype(np.float32).copy()
    if mirror:
        xy[..., 0] = -xy[..., 0]
    pts = xy.reshape(-1, 2)
    lo, hi = np.nanmin(pts, 0), np.nanmax(pts, 0)
    pad = (hi - lo).max() * 0.08

    fig, ax = plt.subplots(figsize=(4, 4.6))

    def upd(t):
        ax.clear()
        ax.set_xlim(lo[0] - pad, hi[0] + pad)
        ax.set_ylim(hi[1] + pad, lo[1] - pad)          # 이미지 좌표: y 아래로 증가
        ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
        fr = xy[t]
        for i, j in BODY_EDGES:
            ax.plot(*zip(fr[BODY + i], fr[BODY + j]), "-", color=C_BODY, lw=2.5)
        for h, c in [(LH, C_L), (RH, C_R)]:
            for i, j in HAND_EDGES:
                ax.plot(*zip(fr[h + i], fr[h + j]), "-", color=c, lw=1.5)
            ax.plot(xy[: t + 1, h, 0], xy[: t + 1, h, 1], "-", color=c, alpha=0.25, lw=1)  # 손목 궤적
        ax.set_title(f"{title}\n{t + 1}/{len(xy)}", fontsize=11)

    FuncAnimation(fig, upd, frames=len(xy)).save(path, writer=PillowWriter(fps=fps))
    plt.close(fig)

def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--classes", required=True, help="학습 결과 폴더의 classes.json")
    ap.add_argument("--manifest", default="data/word/manifest.csv")
    ap.add_argument("--out", default="data/word/reference")
    ap.add_argument("--signers", nargs="+", default=["REAL01", "REAL03", "REAL04", "REAL05"],
                    help="클립을 고를 수어자 우선순위")
    ap.add_argument("--fps", type=int, default=15, help="GIF 재생 fps (원본 30fps → 15면 절반 속도)")
    ap.add_argument("--no-mirror", action="store_true", help="거울 모드 끄기 (카메라에서 본 그대로)")
    args = ap.parse_args()

    classes = json.loads(Path(args.classes).read_text(encoding="utf-8"))
    root = Path(args.manifest).parent
    with open(args.manifest, encoding="utf-8-sig") as f:
        rows = [r for r in csv.DictReader(f) if r.get("fps_flag", "ok") in ("ok", "near")]
    by_word = {}
    for r in rows:
        if r["signer"] in args.signers and (root / r["path"]).exists():
            by_word.setdefault(r["word_id"], []).append(r)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    mirror = not args.no_mirror
    for k, c in enumerate(classes, 1):
        wid, label = c["word_id"], c.get("label", "")
        cands = sorted(by_word.get(wid, []), key=lambda r: args.signers.index(r["signer"]))
        if not cands:
            print(f"[skip] {label}({wid}): 쓸 수 있는 클립 없음")
            continue
        r = cands[0]
        a = np.load(root / r["path"])
        name = f"{k:02d}_{label}_{wid}.gif"
        render_gif(a, f"{label} ({wid}, {r['signer']}){' · 거울' if mirror else ''}", out / name, args.fps, mirror)
        print(f"{name}  ← {r['clip_id']} ({len(a)}프레임)")
    print(f"\n출력: {out}  (파랑 = 수어자 오른손, 빨강 = 왼손)")


if __name__ == "__main__":
    main()