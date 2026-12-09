"""Генерация синтетических записей в формате train.csv.

    python -m train.synth --per-topic 50 --out build/synth.csv
"""

import argparse
from collections import Counter
from pathlib import Path

import train.synth.math_topics  # noqa: F401  регистрируют темы
import train.synth.physics_topics  # noqa: F401
import train.synth.chemistry_topics  # noqa: F401
import train.synth.informatics_topics  # noqa: F401
from train.synth.core import TOPICS, generate, write_csv

ap = argparse.ArgumentParser()
ap.add_argument("--per-topic", type=int, default=50)
ap.add_argument("--seed", type=int, default=7)
ap.add_argument("--out", default="build/synth.csv")
args = ap.parse_args()
rows = generate(args.per_topic, seed=args.seed)
write_csv(rows, Path(args.out))
c = Counter(r["subject"] for r in rows)
print(f"{len(rows)} записей, {len(TOPICS)} тем → {args.out}; по предметам: {dict(c)}")
