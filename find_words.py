#!/usr/bin/env python3
"""
라벨(한글)로 WORD ID 찾기 + 쓸 수 있는 클립 수 확인. 학습 단어를 고를 때 사용.

- 라벨과 정확히 같은 WORD ID를 모두 보여줌 (라벨 중복 확인)
- 정확히 같은 게 없으면 그 글자를 포함하는 라벨을 후보로 보여줌 (예: 부탁 → 부탁하다)
- 클립 수는 정상 클립(fps_flag ok·near)만, split별로 셈

사용 예:
  python find_words.py --labels 감사 죄송 부탁 좋다 알다 왼쪽 오른쪽 가다 오다 걷다 달리다
"""
import argparse
import csv
from collections import Counter, defaultdict

USE_FLAGS = ("ok", "near")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", default="data/word/manifest.csv")
    ap.add_argument("--labels", nargs="+", required=True)
    args = ap.parse_args()

    with open(args.manifest, encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    label_of = {}
    counts = defaultdict(Counter)            # word_id -> {split: 정상 클립 수}
    for r in rows:
        label_of[r["word_id"]] = r["label"]
        if r.get("fps_flag", "ok") in USE_FLAGS:
            counts[r["word_id"]][r["split"]] += 1

    def show(wid):
        c = counts[wid]
        return f"{wid}  train {c['train']:2d} / val {c['val']} / test {c['test']}"

    single, multi = [], []
    for lab in args.labels:
        exact = sorted(w for w, l in label_of.items() if l == lab)
        print(f"\n[{lab}]", "" if exact else "← 정확히 같은 라벨 없음")
        if exact:
            for w in exact:
                print("  " + show(w))
            (single if len(exact) == 1 else multi).append((lab, exact))
        else:
            near = sorted((l, w) for w, l in label_of.items() if lab in l)[:15]
            for l, w in near:
                print(f"  후보: {l:10s} " + show(w))
            if not near:
                print("  후보 없음 → 다른 표현(예: 달리다 ↔ 뛰다)으로 찾아보기")

    print("\n===== 정리 =====")
    print("WORD ID 1개 → --labels로 바로 사용:", " ".join(l for l, _ in single) or "-")
    for lab, ws in multi:
        print(f"중복 → 하나 골라 --words로: {lab}: {' '.join(ws)}")


if __name__ == "__main__":
    main()