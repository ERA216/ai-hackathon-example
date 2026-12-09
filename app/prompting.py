"""Формат входа и выхода дообученной модели — один для сервиса и для обучения.

Вход (сообщение пользователя, без system-промпта — модель дообучена):
    Пән/Предмет, условие, верный ответ, ответ ученика и вердикт кода «верно/неверно».
    Подписи на языке записи — так модель сразу «настраивается» на нужный язык.

Выход — компактный текст вместо JSON (меньше токенов генерации, формат не ломается):
    <диагноз>
    - <шаг 1>
    - <шаг 2>
    - <шаг 3>
    ? <проверочный вопрос>
JSON собирает сервис (`parse_compact`).
"""

from __future__ import annotations

import re

SUBJECTS = {
    "ru": {"math": "математика", "physics": "физика", "chemistry": "химия", "informatics": "информатика"},
    "kk": {"math": "математика", "physics": "физика", "chemistry": "химия", "informatics": "информатика"},
}
LABELS = {
    "ru": ("Предмет", "Задача", "Верный ответ", "Ответ ученика", "Вердикт", "верно", "неверно"),
    "kk": ("Пән", "Есеп", "Дұрыс жауап", "Оқушы жауабы", "Бағасы", "дұрыс", "қате"),
}


def user_prompt(row: dict, student_right: bool) -> str:
    lang = "kk" if row.get("language") == "kk" else "ru"
    subj, task, corr, stud, verdict, yes, no = LABELS[lang]
    subject = SUBJECTS[lang].get(row.get("subject", ""), row.get("subject", ""))
    return (f"{subj}: {subject}\n{task}: {row['task']}\n{corr}: {row['correct_answer']}\n"
            f"{stud}: {row['student_answer']}\n{verdict}: {yes if student_right else no}")


def compact(diagnosis: str, hints: list[str], check: str) -> str:
    lines = [diagnosis.strip()] + [f"- {h.strip()}" for h in hints] + [f"? {check.strip()}"]
    return "\n".join(lines)


def parse_compact(text: str) -> tuple[str, list[str], str] | None:
    """Разбор компактного ответа. None — если это не компактный формат."""
    text = re.sub(r"<think>.*?</think>", "", text or "", flags=re.S).strip()
    if not text or "{" in text or '"diagnosis"' in text or "```" in text:
        return None                     # это JSON (возможно, в ```), его разбирает parse_answer
    diagnosis, hints, check = [], [], ""
    for line in text.splitlines():
        s = line.strip()
        if not s:
            continue
        if s.startswith("? "):
            check = s[2:].strip()
        elif s.startswith(("- ", "• ")):
            hints.append(s[2:].strip())
        elif not hints and not check:
            diagnosis.append(s)
    if not diagnosis or not (hints or check):
        return None                     # без шагов и вопроса это не наш формат
    return " ".join(diagnosis), hints, check
