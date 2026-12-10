"""HTTP-сервис репетитора: POST /tutor; GET / — страница для живого демо.

Запуск: uvicorn app.server:app --host 0.0.0.0 --port 8000
"""

import csv
import json
from functools import lru_cache
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, ConfigDict

from app.tutor import Tutor

app = FastAPI(title="AI Tutor")
tutor = Tutor()


class TutorRequest(BaseModel):
    # Поля строки CSV. Числа (если CSV прочитан, например, pandas) приводятся к строке, лишние
    # поля (topic, level, is_correct…) игнорируются, без subject тема ищется по всем предметам.
    model_config = ConfigDict(coerce_numbers_to_str=True)

    id: str | int | None = None
    subject: str = ""
    language: str
    task: str
    correct_answer: str
    student_answer: str


@lru_cache(maxsize=1)
def _demo_page() -> str:
    """Страница демо; примеры — первые записи открытого train.csv с неверным ответом ученика."""
    examples = {}
    train = Path(__file__).resolve().parent.parent / "data" / "train.csv"
    if train.exists():
        with train.open(encoding="utf-8") as f:
            for row in csv.DictReader(f):
                if row["is_correct"] != "true" and row["language"] not in examples:
                    examples[row["language"]] = {k: row[k] for k in
                                                 ("language", "subject", "task", "correct_answer", "student_answer")}
    html = (Path(__file__).with_name("demo.html")).read_text(encoding="utf-8")
    return html.replace("__EXAMPLES__", json.dumps(examples, ensure_ascii=False).replace("</", "<\\/"))


@app.get("/", response_class=HTMLResponse)
def demo():
    return _demo_page()


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/tutor")
def answer(req: TutorRequest):
    parsed, _ = tutor.answer(req.model_dump())
    if parsed is None:
        # формат сломан: возвращаем пустой ответ, проверка засчитает 0
        return {"diagnosis": "", "hint_steps": [], "check_question": ""}
    return parsed.to_dict()
