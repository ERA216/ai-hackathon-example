"""Прогон репетитора по CSV в этом же процессе: ответы для судьи + сколько сработали защиты.

В отличие от bench/run_bench.py (метрики шаблона) показывает, как часто модель сама дала
пригодный ответ и как часто поле пришлось заменить кодом (утечка, язык, мусор, противоречие).
Нужен запущенный llama-server (LLAMA_URL); режим промпта — переменные PROMPT_MODE, FEWSHOT_MODE.

    PROMPT_MODE=ft python bench/eval_tutor.py --csv data/check.csv --out build/eval/ft1.json
    python bench/judge.py build/eval/ft1.json

С --url ответы берутся у запущенного сервиса (например, Docker-образа) через POST /tutor —
так судья оценивает ровно то, что отдаёт образ; сырой текст модели при этом не виден.
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.guard import language_ok, leaks  # noqa: E402
from app.tutor import FEWSHOT_MODE, PROMPT_MODE, Tutor, parse_answer  # noqa: E402


def remote_answer(url: str, row: dict) -> dict:
    """Ответ запущенного сервиса; поля строки CSV — как у официальной проверки."""
    import requests
    fields = {k: row[k] for k in ("id", "subject", "language", "task", "correct_answer", "student_answer")}
    try:
        r = requests.post(url.rstrip("/") + "/tutor", json=fields, timeout=60)
        r.raise_for_status()
        return r.json()
    except Exception as e:  # noqa: BLE001 — для судьи это пустой ответ
        return {"diagnosis": "", "hint_steps": [], "check_question": "", "error": str(e)[:200]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=str(ROOT / "data" / "check.csv"))
    ap.add_argument("--limit", type=int)
    ap.add_argument("--backend", default="llamacpp", help="llamacpp (как в образе) или rule (заглушка)")
    ap.add_argument("--url", help="адрес запущенного сервиса, напр. http://localhost:8000")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")

    rows = list(csv.DictReader(open(args.csv, encoding="utf-8")))[: args.limit]
    tutor = None if args.url else Tutor(backend=args.backend)
    out, fixes, raw_ok, lat = [], Counter(), 0, []
    for i, row in enumerate(rows, 1):
        t0 = time.perf_counter()
        if args.url:
            ans = remote_answer(args.url, row)
            dt = time.perf_counter() - t0
            lat.append(dt)
            out.append({"id": row["id"], "answer": ans, "raw": "", "fixes": [], "latency": dt})
            continue
        ans, raw = tutor.answer(row)
        dt = time.perf_counter() - t0
        lat.append(dt)
        parsed = parse_answer(raw)
        clean = (parsed is not None and 2 <= len(parsed.hint_steps) <= 4 and parsed.diagnosis
                 and parsed.check_question and language_ok(parsed.text(), row["language"])
                 and not (row["is_correct"] != "true" and leaks(parsed.text(), row["correct_answer"], row["task"])))
        raw_ok += bool(clean)
        for f in tutor.last_fixes:
            fixes[f] += 1
        out.append({"id": row["id"], "answer": ans.to_dict(), "raw": raw, "fixes": list(tutor.last_fixes),
                    "latency": dt})
        if i % 10 == 0:
            print(f"  {i}/{len(rows)}  средн. {statistics.mean(lat):.1f} с", file=sys.stderr, flush=True)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps({"mode": {"PROMPT_MODE": PROMPT_MODE, "FEWSHOT_MODE": FEWSHOT_MODE},
                                          "answers": out}, ensure_ascii=False, indent=1), encoding="utf-8")
    p95 = sorted(lat)[max(0, int(0.95 * len(lat)) - 1)]
    if args.url:
        print(f"Сервис {args.url}; записей {len(rows)}")
    else:
        print(f"Режим: PROMPT_MODE={PROMPT_MODE}, FEWSHOT_MODE={FEWSHOT_MODE}; записей {len(rows)}")
        print(f"Модель сама дала пригодный ответ (формат, язык, без утечки): {raw_ok}/{len(rows)}")
        print("Замены защитами: " + (", ".join(f"{k} {v}" for k, v in fixes.most_common()) or "нет"))
    print(f"Время: среднее {statistics.mean(lat):.2f} с, медиана {statistics.median(lat):.2f} с, p95 {p95:.2f} с")
    print(f"Ответы: {args.out}")


if __name__ == "__main__":
    main()
