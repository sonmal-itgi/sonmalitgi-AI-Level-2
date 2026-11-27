#!/usr/bin/env python3
"""
학습된 모델(best.pt)로 한 split을 예측해서 단어별 결과 표를 출력한다. (학습과 같은 전처리, 증강 없음)

- 모델이 아는 단어마다 한 줄. 그 split에 쓸 수 있는 클립이 없으면 "데이터 없음"으로 표시
- 출력: 콘솔 마크다운 표 + <ckpt 폴더>/eval_<split>.csv
- val뿐 아니라 나중에 test(AI Hub Validation 수어자)에도 그대로 사용

사용 예:
  python eval_word_model.py --ckpt runs/v3_no_sub/best.pt
  python eval_word_model.py --ckpt runs/v3_no_sub/best.pt --split test
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from word_dataset import USE_FLAGS_DEFAULT, Config, make_features
from word_model import load_checkpoint


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--manifest", default="data/word/manifest.csv")
    ap.add_argument("--split", default="val")
    ap.add_argument("--use-flags", nargs="+", default=list(USE_FLAGS_DEFAULT))
    args = ap.parse_args()

    model, ckpt = load_checkpoint(args.ckpt)
    classes = ckpt["classes"]
    cfg = Config(augment=False)
    cj = Path(args.ckpt).with_name("classes.json")
    names = {e["word_id"]: e["label"] for e in json.loads(cj.read_text(encoding="utf-8"))} if cj.exists() else {}
    nm = lambda w: names.get(w, w)   # noqa: E731

    root = Path(args.manifest).parent
    with open(args.manifest, encoding="utf-8-sig") as f:
        rows = [r for r in csv.DictReader(f)
                if r["split"] == args.split and r["word_id"] in set(classes)
                and r.get("fps_flag", "ok") in args.use_flags and (root / r["path"]).exists()]
    by_word = {}
    for r in rows:
        by_word.setdefault(r["word_id"], []).append(r)

    out_rows, n_ok, n_all = [], 0, 0
    for k, wid in enumerate(classes):
        clips = by_word.get(wid, [])
        if not clips:
            out_rows.append(dict(no=k + 1, word=nm(wid), word_id=wid, clip="", signer="",
                                 pred="데이터 없음", target_prob="", top2="", top3="", correct=""))
            continue
        for r in clips:
            with torch.no_grad():
                x = torch.from_numpy(make_features(np.load(root / r["path"]), cfg))[None]
                p = model(x).softmax(-1)[0].numpy()
            order = np.argsort(-p)
            ok = classes[order[0]] == wid
            n_ok += ok
            n_all += 1
            out_rows.append(dict(
                no=k + 1, word=nm(wid), word_id=wid, clip=r["clip_id"], signer=r["signer"],
                pred=f"{nm(classes[order[0]])} {p[order[0]]:.2f}", target_prob=f"{p[k]:.2f}",
                top2=f"{nm(classes[order[1]])} {p[order[1]]:.2f}",
                top3=f"{nm(classes[order[2]])} {p[order[2]]:.2f}" if len(order) > 2 else "",
                correct="O" if ok else "X"))

    print("| # | 단어 | WORD ID | 수어자 | 예측 1위 | 정답 확률 | 2위 | 3위 | 결과 |")
    print("| --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    for r in out_rows:
        print(f"| {r['no']} | {r['word']} | {r['word_id']} | {r['signer'] or '—'} | {r['pred']} | "
              f"{r['target_prob'] or '—'} | {r['top2'] or '—'} | {r['top3'] or '—'} | {r['correct'] or '—'} |")
    print(f"\n{args.split} 정확도: {n_ok}/{n_all}"
          + (f" ({n_ok / n_all:.1%})" if n_all else "")
          + f" | 데이터 없는 단어: {sum(1 for w in classes if w not in by_word)}개")

    out = Path(args.ckpt).with_name(f"eval_{args.split}.csv")
    with open(out, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(out_rows[0].keys()))
        w.writeheader()
        w.writerows(out_rows)
    print(f"저장: {out}")


if __name__ == "__main__":
    main()