"""Список токенов латиницы, которые остаются в словаре модели образа: docker/vocab_keep.txt.

Словарь урезается при сборке образа (docker/vocab_trim.py): кириллица, греческий, цифры и знаки
остаются целиком, а из 124 тыс. латинских токенов — только те, что нужны репетитору:
  - все токены обучающих диалогов (train.csv, синтетика, задачи модели-учителя) — промпт и ответ
    в том виде, в каком их видела модель при дообучении, вместе с шаблоном чата;
  - короткие (до двух букв): переменные, единицы, символы элементов — x, kg, Na, Cl;
  - слова кода и единицы из списка ниже.
check.csv в список не входит: на нём проверяется, что словарь покрывает и незнакомые задачи.

Запуск: python -m train.vocab_keep   (нужен токенизатор Qwen3.5-0.8B: transformers)
"""

import argparse
import os
import sys
from pathlib import Path

os.environ["PROMPT_MODE"] = "ft"  # промпт дообученной модели, как в образе

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from train.prepare_data import load, to_example  # noqa: E402

WORDS = """
print input range len int str float bool list dict set tuple def return for while if elif else
import from as and or not in is None True False lambda class self append split join strip lower
upper sum max min abs round sorted reversed enumerate zip map filter open read write format count
index find replace pop insert remove sort keys values items break continue pass try except math sqrt
pow pi log sin cos tan const var let function console string char double void main include std cout
cin endl begin end then program integer real boolean SELECT FROM WHERE AND OR ORDER BY COUNT SUM AVG
loop array value result temp item node key data text word line file num res ans step total counter
size length width height area volume speed time mass
mol kg km cm mm ms Hz kHz MHz GHz kPa MPa Pa J kJ MJ W kW MW V mV A mA Ohm K bit byte Kb KB MB GB TB
bps Mbps dpi RGB HTML CSS URL IP TCP HTTP JSON CSV Excel Python Pascal C++ Java NaCl HCl H2O CO2 O2
pH NaOH KOH H2SO4 HNO3
""".split()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3.5-0.8B")
    ap.add_argument("--data", nargs="+", default=["data/train.csv", "data/synth.csv", "data/teacher.csv"])
    ap.add_argument("--out", default="docker/vocab_keep.txt")
    a = ap.parse_args()

    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(a.model)
    keep: set[int] = set()

    def add(text: str) -> None:
        keep.update(tok(text, add_special_tokens=False)["input_ids"])

    n = 0
    for path in a.data:
        for row in load(ROOT / path):
            msgs = to_example(row)["messages"]
            add(tok.apply_chat_template(msgs, tokenize=False, enable_thinking=False))
            add(tok.apply_chat_template(msgs[:1], tokenize=False, add_generation_prompt=True,
                                        enable_thinking=False))
            n += 1
    for w in WORDS:
        for v in (w, " " + w, w.capitalize(), " " + w.capitalize(), w.upper(), " " + w.upper()):
            add(v)
    for t, i in tok.get_vocab().items():
        core = tok.convert_tokens_to_string([t]).strip()
        if core.isascii() and 0 < sum(ch.isalpha() for ch in core) <= 2:
            keep.add(i)

    out = ROOT / a.out
    out.write_text(f"# train/vocab_keep.py: {n} обучающих диалогов + короткие токены + слова кода\n"
                   + "\n".join(map(str, sorted(keep))) + "\n", encoding="utf-8")
    print(f"{len(keep)} токенов → {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
