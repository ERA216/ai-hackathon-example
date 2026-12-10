"""Запасные ответы: когда модель не справилась (сломан формат, утечка, чужой язык).

Тема задачи определяется классификатором ближайшего соседа (символьные 3-граммы,
косинусная мера) по открытому `data/train.csv`. Для известной темы берутся типовые
формулировки эталонов этой темы (без чисел из чужих задач), для незнакомой — общий
шаблон по предмету. Это «правила и шаблоны», разрешённые ТЗ; основной путь ответа —
модель, банк только страхует.
"""

from __future__ import annotations

import csv
import math
import re
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TRAIN = ROOT / "data" / "train.csv"
SYNTH = ROOT / "data" / "synth.csv"     # синтетика на 40 новых тем (python -m train.synth)
# Порог «тема известна». Задачи одной темы похожи на ближайшую из train/synth на 0,91–1,0,
# задачи незнакомых тем — не больше 0,53 (проверка на 7 отложенных темах). Ниже порога —
# общий шаблон: чужая тема даёт неверное объяснение.
MIN_SIMILARITY = 0.7


def split_hints(text: str) -> list[str]:
    """Шаги эталона разделены « | »; одиночная «|» бывает внутри формул (|z|)."""
    return [h.strip() for h in re.split(r"\s+\|\s+", text) if h.strip()]


def _grams(text: str) -> Counter:
    t = re.sub(r"\d+([.,]\d+)?", "0", text.lower())   # числа не важны для темы
    t = re.sub(r"\s+", " ", t)
    return Counter(t[i:i + 3] for i in range(len(t) - 2))


def _norm(c: Counter) -> float:
    return math.sqrt(sum(v * v for v in c.values())) or 1.0


class Bank:
    def __init__(self, paths: tuple[Path, ...] = (TRAIN, SYNTH)):
        self.items: list[tuple[str, str, Counter, float]] = []   # (topic, lang, grams, norm)
        self.subjects: list[str] = []                             # предмет строки — сужает поиск
        self.rows: list[dict] = []                                # строки CSV в том же порядке
        groups: dict[tuple, list[dict]] = defaultdict(list)
        for path in paths:
            if not path.exists():
                continue
            with path.open(encoding="utf-8") as f:
                for row in csv.DictReader(f):
                    g = _grams(row["task"])
                    self.items.append((row["topic"], row["language"], g, _norm(g)))
                    self.subjects.append(row.get("subject", ""))
                    self.rows.append(row)
                    groups[(row["topic"], row["language"], row["is_correct"] == "true")].append(row)
        self._known_subjects = set(self.subjects) - {""}
        self.groups = {}
        for key, rows in groups.items():
            diag = Counter(r["ref_diagnosis"] for r in rows).most_common(1)[0][0]
            check = Counter(r["ref_check"] for r in rows).most_common(1)[0][0]
            steps: Counter = Counter()
            order: dict[str, float] = {}
            for r in rows:
                for i, h in enumerate(split_hints(r["ref_hints"])):
                    steps[h] += 1
                    order.setdefault(h, i)
            # общие шаги темы (без чисел конкретной задачи), в исходном порядке
            generic = [h for h, n in steps.items() if n >= 2 and not re.search(r"\d", h)]
            generic.sort(key=lambda h: order[h])
            self.groups[key] = {"diagnosis": diag, "hints": generic, "check": check}

    def topic(self, task: str, language: str, subject: str | None = None) -> tuple[str | None, float]:
        """Ближайшая тема банка. С предметом ищет только среди задач этого предмета (вчетверо быстрее);
        незнакомый банку предмет поиск не сужает."""
        g = _grams(task)
        n = _norm(g)
        best, score = None, 0.0
        only = subject if subject in self._known_subjects else None
        for (topic, lang, grams, norm), subj in zip(self.items, self.subjects):
            if lang != language or (only is not None and subj != only):
                continue
            dot = sum(v * grams.get(k, 0) for k, v in g.items())
            s = dot / (n * norm)
            if s > score:
                best, score = topic, s
        return (best, score) if score >= MIN_SIMILARITY else (None, score)

    def nearest(self, task: str, language: str, student_right: bool | None = None,
                k: int = 1, exclude_task: str | None = None) -> list[tuple[dict, float]]:
        """k ближайших задач из train на том же языке (и с тем же вердиктом, если он задан).

        Задачи ниже MIN_SIMILARITY не возвращаются: на новой теме чужой пример только мешает.
        """
        g = _grams(task)
        n = _norm(g)
        scored = []
        for (_, lang, grams, norm), row in zip(self.items, self.rows):
            if lang != language or (student_right is not None and (row["is_correct"] == "true") != student_right):
                continue
            if exclude_task is not None and row["task"] == exclude_task:
                continue
            s = sum(v * grams.get(key, 0) for key, v in g.items()) / (n * norm)
            if s >= MIN_SIMILARITY:
                scored.append((s, row))
        scored.sort(key=lambda x: -x[0])
        return [(row, s) for s, row in scored[:k]]

    def answer(self, row: dict, student_right: bool) -> dict:
        lang = "kk" if row.get("language") == "kk" else "ru"
        topic, _ = self.topic(row.get("task", ""), lang, row.get("subject"))
        grp = self.groups.get((topic, lang, student_right)) if topic else None
        gen = GENERIC[lang]["right" if student_right else "wrong"]
        if not grp:
            return {**generic_answer(row, student_right), "topic": None}
        hints = list(grp["hints"])
        for h in gen["hints"]:
            if len(hints) >= 2:
                break
            hints.append(h)
        return {"diagnosis": grp["diagnosis"], "hint_steps": hints[:3],
                "check_question": grp["check"], "topic": topic}


GENERIC = {
    "ru": {
        "wrong": {
            "diagnosis": "Ответ неверный: в одном из шагов решения ошибка — скорее всего, в выборе формулы "
                         "или в том, какие данные условия ты учёл.",
            "hints": ["Выпиши, что дано и что нужно найти, и вспомни формулу, которая их связывает",
                      "Проверь, что все величины подставлены в нужных единицах измерения",
                      "Повтори вычисления по шагам и сравни каждый шаг с условием задачи"],
            "check": "Если подставить твой ответ обратно в условие, всё ли сходится?",
        },
        "right": {
            "diagnosis": "Верно: ты правильно выбрал способ решения и аккуратно довёл вычисления до конца.",
            "hints": ["Проговори, какую формулу или правило ты применил и почему оно подходит",
                      "Проверь единицы измерения и правдоподобность результата"],
            "check": "Сработает ли твой способ, если изменить числа в условии?",
        },
    },
    "kk": {
        "wrong": {
            "diagnosis": "Жауабың дұрыс емес: шешудің бір қадамында қате бар — формуланы таңдауда немесе "
                         "шарттағы деректерді ескеруде қателескен сияқтысың.",
            "hints": ["Не берілгенін және нені табу керегін жазып, оларды байланыстыратын формуланы еске түсір",
                      "Барлық шамалар дұрыс өлшем бірліктерінде қойылғанын тексер",
                      "Есептеулерді қадам бойынша қайталап, әр қадамды есептің шартымен салыстыр"],
            "check": "Жауабыңды шартқа қайта қойсаң, бәрі сәйкес келе ме?",
        },
        "right": {
            "diagnosis": "Дұрыс: сен шешу тәсілін дұрыс таңдап, есептеулерді соңына дейін ұқыпты жеткіздің.",
            "hints": ["Қандай формуланы немесе ережені қолданғаныңды және неге ол сәйкес келетінін айтып шық",
                      "Өлшем бірліктерін және нәтиженің шындыққа жақындығын тексер"],
            "check": "Шарттағы сандарды өзгертсек, сенің тәсілің жұмыс істей ме?",
        },
    },
}


def generic_answer(row: dict, student_right: bool) -> dict:
    """Ответ без модели для незнакомой темы — общий шаблон.

    Судья на 70 задачах семи отложенных тем ставит ему 54, моделям — 20–36 (на чужой теме модель
    придумывает неверные формулы). Шаблоны по предмету с типичными ошибками предмета вышли хуже (50):
    если угаданная ошибка не та, диагноз обнуляется.
    """
    gen = GENERIC["kk" if row.get("language") == "kk" else "ru"]["right" if student_right else "wrong"]
    return {"diagnosis": gen["diagnosis"], "hint_steps": list(gen["hints"]), "check_question": gen["check"]}


@lru_cache(maxsize=1)
def bank() -> Bank:
    return Bank()
