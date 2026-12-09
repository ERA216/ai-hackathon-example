"""Каркас генераторов синтетических задач в формате train.csv.

Каждая тема — функция `gen(rng) -> Item | None`: условие на ru и kk с одними и теми же
числами, верный ответ (вычислен программой), ответ ученика с типичной ошибкой темы и
эталоны репетитора для двух случаев (ученик ошибся / ученик прав) на обоих языках.

Генераторы и тексты написаны с помощью ИИ-ассистента (Claude); верные ответы
вычисляются кодом. Это описано в README и AI_TOOLS.md.
"""

from __future__ import annotations

import csv
import random
from dataclasses import dataclass, field
from decimal import ROUND_HALF_UP, Decimal
from fractions import Fraction
from pathlib import Path
from typing import Callable

from app.guard import leaks, parse_answer_value
from app.leak import is_same_answer

COLUMNS = ["id", "subject", "level", "topic", "language", "task", "correct_answer", "student_answer",
           "is_correct", "error_type", "ref_diagnosis", "ref_hints", "ref_check"]


@dataclass
class Ref:
    diagnosis: str
    hints: list[str]
    check: str


@dataclass
class Item:
    subject: str            # math / physics / chemistry / informatics
    level: str              # «старшая школа» / «вуз»
    topic: str              # название темы по-русски (как в train.csv)
    error_type: str
    task: dict[str, str]    # {"ru": ..., "kk": ...}
    correct: str
    wrong: str
    ref_wrong: dict[str, Ref]
    ref_right: dict[str, Ref]
    extra: dict = field(default_factory=dict)


TOPICS: dict[str, Callable[[random.Random], Item | None]] = {}


def topic(name: str):
    def deco(fn):
        TOPICS[name] = fn
        return fn
    return deco


def num(x, decimals: int | None = None) -> str:
    """Число в стиле данных организаторов: «2,13», «−512», «7/12»."""
    if isinstance(x, Fraction) and decimals is None:
        if x.denominator == 1:
            x = x.numerator
        else:
            s = f"{abs(x.numerator)}/{x.denominator}"
            return ("−" if x < 0 else "") + s
    if decimals is None:
        if isinstance(x, float) and not x.is_integer():
            s = f"{x:.10g}"
        else:
            s = str(int(round(x)))
    else:
        s = f"{float(x):.{decimals}f}"
    s = s.replace(".", ",")
    return s.replace("-", "−")


def r2(x: float, d: int = 2) -> str:
    """Округление «до сотых» по школьному правилу (половина — вверх), без лишних нулей (5,1 а не 5,10).

    Дроби считаются точно: round(0.125, 2) в Python дал бы 0,12 вместо 0,13.
    """
    if isinstance(x, Fraction):
        exact = Decimal(x.numerator) / Decimal(x.denominator)
    else:
        exact = Decimal(repr(float(x)))
    q = exact.quantize(Decimal(1).scaleb(-d), rounding=ROUND_HALF_UP)
    s = f"{q:.{d}f}".rstrip("0").rstrip(".")
    if s in ("-0", ""):
        s = "0"
    return s.replace(".", ",").replace("-", "−")


def valid(item: Item) -> bool:
    """Ответ ученика отличается от верного, эталоны не выдают ответ, всё разбирается."""
    if is_same_answer(item.wrong, item.correct) or parse_answer_value(item.correct) is None:
        return False
    for lang in ("ru", "kk"):
        ref = item.ref_wrong[lang]
        for text in (ref.diagnosis, *ref.hints, ref.check):
            if leaks(text, item.correct, item.task[lang]):
                return False
        if not (2 <= len(ref.hints) <= 4) or not (2 <= len(item.ref_right[lang].hints) <= 4):
            return False
    return True


def rows_for(item: Item, lang: str, right: bool, rid: int) -> dict:
    ref = item.ref_right[lang] if right else item.ref_wrong[lang]
    return {
        "id": f"s{rid}", "subject": item.subject, "level": item.level, "topic": item.topic,
        "language": lang, "task": item.task[lang], "correct_answer": item.correct,
        "student_answer": item.correct if right else item.wrong,
        "is_correct": "true" if right else "false", "error_type": "" if right else item.error_type,
        "ref_diagnosis": ref.diagnosis, "ref_hints": " | ".join(ref.hints), "ref_check": ref.check,
    }


def generate(per_topic: int, seed: int = 7, p_right: float = 0.3,
             only: list[str] | None = None) -> list[dict]:
    rng = random.Random(seed)
    out, rid = [], 0
    for name, fn in TOPICS.items():
        if only and name not in only:
            continue
        made, tries, seen = 0, 0, set()
        while made < per_topic and tries < per_topic * 30:
            tries += 1
            item = fn(rng)
            lang = "kk" if made % 2 else "ru"
            if item is None or not valid(item) or (lang, item.task["ru"]) in seen:
                continue
            seen.add((lang, item.task["ru"]))
            rid += 1
            out.append(rows_for(item, lang, rng.random() < p_right, rid))
            made += 1
        if made < per_topic:
            print(f"!! {name}: только {made} из {per_topic}")
    return out


def write_csv(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        w.writerows(rows)
