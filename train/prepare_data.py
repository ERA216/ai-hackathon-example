"""Готовит данные для дообучения: CSV → JSONL с диалогами (user → assistant).

Формат промпта и ответа берётся из app/prompting.py — тот же, что у сервиса.

    python -m train.prepare_data --out build/data            # всё для финальной модели
    python -m train.prepare_data --holdout-topics 7 --out build/data_ho   # проверка на новых темах

--holdout-topics N откладывает N тем целиком (детерминированно, поровну по предметам,
насколько получится): на них меряем, как модель обобщается на темы, которых не видела.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
from collections import defaultdict
from pathlib import Path

from app.fallback import split_hints
from app.leak import is_same_answer
from app.prompting import compact, user_prompt

ROOT = Path(__file__).resolve().parent.parent


def load(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def to_example(row: dict) -> dict:
    right = is_same_answer(row["student_answer"], row["correct_answer"])
    return {
        "id": row.get("id"), "topic": row.get("topic"), "language": row["language"],
        "subject": row["subject"], "source": row.get("source", "train"),
        "messages": [
            {"role": "user", "content": user_prompt(row, right)},
            {"role": "assistant", "content": compact(row["ref_diagnosis"], split_hints(row["ref_hints"]),
                                                     row["ref_check"])},
        ],
    }


def pick_holdout(rows: list[dict], n: int, seed: int) -> set[str]:
    by_subject = defaultdict(set)
    for r in rows:
        by_subject[r["subject"]].add(r["topic"])
    rng = random.Random(seed)
    subjects = sorted(by_subject)
    chosen: set[str] = set()
    i = 0
    while len(chosen) < n and any(by_subject[s] - chosen for s in subjects):
        s = subjects[i % len(subjects)]
        free = sorted(by_subject[s] - chosen)
        if free:
            chosen.add(rng.choice(free))
        i += 1
    return chosen


def write(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(to_example(r), ensure_ascii=False) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", nargs="+", default=[str(ROOT / "data" / "train.csv")],
                    help="CSV с эталонами (можно несколько: открытые данные + синтетика)")
    ap.add_argument("--check", default=str(ROOT / "data" / "check.csv"))
    ap.add_argument("--holdout-topics", type=int, default=0)
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--out", default=str(ROOT / "build" / "data"))
    args = ap.parse_args()

    train = []
    for p in args.train:
        rows = load(Path(p))
        for r in rows:
            r.setdefault("source", Path(p).stem)
        train += rows
    check = load(Path(args.check))
    out = Path(args.out)

    held = pick_holdout([r for r in train if r.get("source") == "train"], args.holdout_topics, args.seed)
    fit = [r for r in train if r["topic"] not in held]
    write(out / "train.jsonl", fit)
    write(out / "check.jsonl", [r for r in check if r["topic"] not in held])
    if held:
        write(out / "holdout.jsonl", [r for r in train + check if r["topic"] in held])
    (out / "meta.json").write_text(json.dumps({
        "train_files": args.train, "train_examples": len(fit), "holdout_topics": sorted(held),
        "seed": args.seed}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"train {len(fit)} → {out}; holdout topics: {sorted(held) or '—'}")


if __name__ == "__main__":
    main()
