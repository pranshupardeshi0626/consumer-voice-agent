"""Fast terminal helper to hand-label data/eval/labeling_sample.csv (auto-saves every row).

Keys:
  1 = safety_illness      2 = expired_stale       3 = packaging_damage
  4 = quality_taste       5 = wrong_missing_item  6 = other_complaint
  7 = no_complaint        s = skip                q = quit (progress already saved)
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

from cva.eval.sampling import LABELING_COLUMNS
from cva.tagging.schemas import COMPLAINT_TYPES

_KEY_MAP = {str(idx): label for idx, label in enumerate(COMPLAINT_TYPES, start=1)}
_SEV_MAP = {"1": "low", "2": "medium", "3": "high", "4": "critical"}


def _save_rows(path: Path, rows: list[dict[str, str]]) -> None:
    tmp = path.with_suffix(".tmp.csv")
    with tmp.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(LABELING_COLUMNS))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Interactive 1-7 keyboard hand-labeling CLI.")
    parser.add_argument("--csv", type=Path, default=Path("data/eval/labeling_sample.csv"))
    args = parser.parse_args()

    if not args.csv.exists():
        raise FileNotFoundError(f"CSV not found: {args.csv}")

    with args.csv.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))

    labeled_before = sum(1 for r in rows if (r.get("human_complaint_type") or "").strip())
    print(f"Loaded {len(rows)} rows ({labeled_before} already labeled). Auto-saves after every label.")
    print("Types: " + "  ".join(f"[{k}] {v}" for k, v in _KEY_MAP.items()))
    print("Keys : [1-7] label  |  [s] skip  |  [q] quit\n")

    session_done = 0
    for idx, row in enumerate(rows, start=1):
        if (row.get("human_complaint_type") or "").strip():
            continue

        print("=" * 72)
        print(f"Row {idx}/{len(rows)} | {row['review_month']} | {row['rating']}★ | {row['product_title'][:55]}")
        print(f"Title: {row['title']}")
        print(f"Text : {row['text'][:500]}")
        choice = input("Complaint type [1-7, s=skip, q=quit]: ").strip().lower()
        if choice == "q":
            break
        if choice == "s" or choice not in _KEY_MAP:
            continue

        ctype = _KEY_MAP[choice]
        if ctype == "no_complaint":
            sev = "none"
        else:
            sev_in = input("Severity [1=low, 2=medium, 3=high, 4=critical, Enter=skip]: ").strip()
            sev = _SEV_MAP.get(sev_in, "")

        row["human_complaint_type"] = ctype
        row["human_severity"] = sev
        _save_rows(args.csv, rows)
        session_done += 1
        total_labeled = labeled_before + session_done
        print(f"  Saved {ctype} (severity={sev or 'blank'}) — total labeled: {total_labeled}/{len(rows)}\n")

    total_after = sum(1 for r in rows if (r.get("human_complaint_type") or "").strip())
    print(f"\nDone. Labeled this session: {session_done} | Total labeled: {total_after}/{len(rows)}")
    print(f"Score anytime with: .venv\\Scripts\\python.exe scripts/score_eval.py --csv {args.csv}")


if __name__ == "__main__":
    main()
