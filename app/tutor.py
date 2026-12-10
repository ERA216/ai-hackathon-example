"""ИИ-репетитор: промпт -> модель -> JSON-ответ.

Бэкенды (переменная окружения TUTOR_BACKEND):
  rule      — шаблонный ответ без модели; базовая линия и проверка, что всё работает.
  hf        — transformers (локально, для отладки). Модель: MODEL_ID (имя на HF или локальная папка).
  llamacpp  — llama-server (OpenAI-совместимый API) по адресу LLAMA_URL; так работает Docker-образ.

Это КАРКАС с базовой моделью без дообучения. Дообучение, сборку GGUF, промпт и постобработку
команды делают сами в рамках правил ТЗ.
"""

from __future__ import annotations

import csv
import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path

from app.fallback import bank as fallback_bank
from app.fallback import generic_answer, split_hints
from app.guard import KAZAKH_LETTERS, is_clean, language_ok, leaks
from app.leak import is_same_answer
from app.prompting import parse_compact, user_prompt

ROOT = Path(__file__).resolve().parent.parent
SYSTEM_PROMPT = (ROOT / "prompts" / "system.txt").read_text(encoding="utf-8")
DEFAULT_MODEL_ID = "Qwen/Qwen3.5-0.8B"


@dataclass
class TutorAnswer:
    diagnosis: str
    hint_steps: list[str] = field(default_factory=list)
    check_question: str = ""

    def to_dict(self) -> dict:
        return {"diagnosis": self.diagnosis, "hint_steps": self.hint_steps,
                "check_question": self.check_question}

    def text(self) -> str:
        return " ".join([self.diagnosis, *self.hint_steps, self.check_question])


# ---------------------------------------------------------------- промпт

def load_fewshot(path: Path | None = None, k: int = 2) -> list[dict]:
    """Берёт k примеров с эталонными ответами из открытого CSV для few-shot."""
    path = path or ROOT / "data" / "train.csv"
    if k <= 0 or not path.exists():
        return []
    rows = []
    with path.open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row.get("ref_diagnosis") and row.get("is_correct", "false") == "false":
                rows.append(row)
    # по одному примеру на язык, чтобы модель видела оба
    picked, seen = [], set()
    for row in rows:
        if row["language"] not in seen:
            picked.append(row)
            seen.add(row["language"])
        if len(picked) >= k:
            break
    return picked


def user_message(row: dict) -> str:
    return (
        f"Язык: {row['language']}\nПредмет: {row['subject']}\n"
        f"Задача: {row['task']}\nВерный ответ: {row['correct_answer']}\n"
        f"Ответ ученика: {row['student_answer']}"
    )


def reference_json(row: dict) -> str:
    return json.dumps({
        "diagnosis": row["ref_diagnosis"],
        "hint_steps": split_hints(row["ref_hints"]),
        "check_question": row["ref_check"],
    }, ensure_ascii=False)


PROMPT_MODE = os.getenv("PROMPT_MODE", "base")   # base — шаблонный промпт; ft — дообученная модель
# fixed — первые примеры из train (как в шаблоне); nearest — ближайшая задача той же темы из train
FEWSHOT_MODE = os.getenv("FEWSHOT_MODE", "fixed")
# Задача незнакомой темы (не похожа ни на одну из train/synth, см. app.fallback.MIN_SIMILARITY):
# template — ответ шаблоном предмета без модели; model — как обычно, через модель
UNKNOWN_TOPIC = os.getenv("UNKNOWN_TOPIC", "template")


def build_messages(row: dict, fewshot: list[dict]) -> list[dict]:
    if PROMPT_MODE == "ft":
        right = is_same_answer(row["student_answer"], row["correct_answer"])
        return [{"role": "user", "content": user_prompt(row, right)}]
    if FEWSHOT_MODE == "nearest":
        right = is_same_answer(row["student_answer"], row["correct_answer"])
        near = [r for r, _ in fallback_bank().nearest(row["task"], row["language"], right, k=1,
                                                      exclude_task=row["task"])]
        fewshot = near or fewshot[:1]
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    for ex in fewshot:
        messages.append({"role": "user", "content": user_message(ex)})
        messages.append({"role": "assistant", "content": reference_json(ex)})
    messages.append({"role": "user", "content": user_message(row)})
    return messages


# ---------------------------------------------------------------- разбор ответа

def parse_answer(raw: str) -> TutorAnswer | None:
    """Разбор ответа модели. Никогда не бросает исключение: непонятный ответ → None."""
    try:
        return _parse_answer(raw)
    except Exception:  # noqa: BLE001 — кривой текст модели не должен ронять запрос
        return None


def _parse_answer(raw: str) -> TutorAnswer | None:
    raw = re.sub(r"<think>.*?</think>", "", raw or "", flags=re.S)
    comp = parse_compact(raw)
    if comp is not None:
        return TutorAnswer(*comp)
    match = re.search(r"\{.*\}", raw, flags=re.S)
    if not match:
        return _parse_fields_by_regex(raw)
    data = _loads_lenient(match.group(0))
    if not isinstance(data, dict):
        return _parse_fields_by_regex(raw)
    hints = data.get("hint_steps", [])
    if isinstance(hints, str):
        hints = _split_steps(hints)
    if not isinstance(data.get("diagnosis"), str) or not isinstance(hints, list):
        return None
    return TutorAnswer(data["diagnosis"].strip(), [str(h).strip() for h in hints if str(h).strip()],
                       str(data.get("check_question", "")).strip())


def _loads_lenient(text: str):
    """json.loads, а при ошибке — мелкий ремонт: висячие запятые, LaTeX-слеши (\\frac, \\()."""
    no_commas = re.sub(r",\s*([}\]])", r"\1", text)
    for candidate in (_escape_backslashes(text), _escape_backslashes(no_commas)):
        try:
            return json.loads(candidate)
        except json.JSONDecodeError:
            pass
    return None


def _split_steps(text: str) -> list[str]:
    parts = re.split(r"\s+\|\s+|\n+|(?:^|\s)\d+[.)]\s+", text)
    return [p.strip(" -•;") for p in parts if p and p.strip(" -•;")]


_ESCAPE = re.compile(r'\\(\\|u[0-9a-fA-F]{4}|[a-zA-Z]{2,}|.?)', re.S)


def _escape_backslashes(text: str) -> str:
    """Чинит обратные слеши в JSON от модели.

    Модель пишет LaTeX одним слешем: «\\frac», «\\text», «\\(». Для json.loads «\\f» и «\\t» —
    это управляющие символы, а «\\(» — ошибка. Слеш перед двумя и более латинскими буквами
    (кроме \\uXXXX) и перед недопустимым символом удваиваем; «\\n» перед кириллицей остаётся переводом строки.
    """
    def fix(m: re.Match) -> str:
        tail = m.group(1)
        if tail == "\\" or re.fullmatch(r"u[0-9a-fA-F]{4}", tail) or (len(tail) == 1 and tail in '"/bfnrt'):
            return m.group(0)
        return "\\\\" + tail
    return _ESCAPE.sub(fix, text)


def _unescape(s: str) -> str:
    try:
        return json.loads(f'"{_escape_backslashes(s)}"')
    except json.JSONDecodeError:
        return re.sub(r'\\(["\\/])', r"\1", s).replace("\\n", " ")


def _parse_fields_by_regex(raw: str) -> TutorAnswer | None:
    """Последняя попытка: вытащить поля из оборванного или кривого JSON."""
    def field(name):
        m = re.search(rf'"{name}"\s*:\s*"((?:[^"\\]|\\.)*)"', raw, flags=re.S)
        return _unescape(m.group(1)) if m else ""
    diagnosis = field("diagnosis")
    m = re.search(r'"hint_steps"\s*:\s*\[(.*?)(?:\]|$)', raw, flags=re.S)
    hints = [_unescape(h) for h in re.findall(r'"((?:[^"\\]|\\.)*)"', m.group(1))] if m else []
    if not diagnosis and not hints:
        return None
    return TutorAnswer(diagnosis.strip(), [h.strip() for h in hints if h.strip()],
                       field("check_question").strip())


# ---------------------------------------------------------------- проверка и страховка

_NEGATIVE = re.compile(r"неверн|неправильн|ошиб|не так|дұрыс емес|қате|қателес", re.I)
_POSITIVE_START = re.compile(r"^\s*(верно|правильно|ответ верный|дұрыс[:.,!]|жауабың дұрыс(?! емес))", re.I)
_RU_WORDS = re.compile(r"(?<!\w)(и|в|на|что|не|это|ты|твой|найди|проверь|нужно|если|как|чему)(?!\w)", re.I)


def _field_ok(text: str, row: dict, student_right: bool) -> bool:
    if not text or not is_clean(text) or len(text) > 400:
        return False
    if not student_right and leaks(text, row["correct_answer"], row["task"]):
        return False
    has_kk = any(ch in KAZAKH_LETTERS for ch in text.lower())
    if row["language"] == "kk":
        # казахское поле без казахских букв, но с русскими служебными словами — это русский
        return has_kk or len(_RU_WORDS.findall(text)) < 2
    return not has_kk


def _repair_glitches(ans: TutorAnswer, row: dict, topic: str | None, fixes: list[str]) -> TutorAnswer:
    """Сбои модели на знакомой теме (см. Bank.repair): почти верная фраза заменяется эталонной,
    испорченная — пустой строкой (диагноз и вопрос потом берутся из банка, шаг выбрасывается)."""
    if topic is None:
        return ans
    bank, lang, task = fallback_bank(), row.get("language", ""), row.get("task", "")
    fix = lambda text: bank.repair(text, topic, lang, task)  # noqa: E731
    diagnosis, check = fix(ans.diagnosis) or "", fix(ans.check_question) or ""
    hints = [h2 for h2 in (fix(h) for h in ans.hint_steps) if h2]
    out = TutorAnswer(diagnosis, hints, check)
    if out != ans:
        fixes.append("glitch")
    return out


def finalize(ans: TutorAnswer | None, row: dict) -> tuple[TutorAnswer, list[str]]:
    """Проверяет каждое поле; плохое заменяет запасным. Никогда не возвращает пустой ответ."""
    student_right = is_same_answer(row["student_answer"], row["correct_answer"])
    fb = fallback_bank().answer(row, student_right)
    fixes: list[str] = []
    if ans is None:
        ans = TutorAnswer("", [], "")
        fixes.append("format")
    ans = _repair_glitches(ans, row, fb.get("topic"), fixes)

    diagnosis = ans.diagnosis
    contradicts = (student_right and _NEGATIVE.search(diagnosis or "")) or \
                  (not student_right and _POSITIVE_START.search(diagnosis or ""))
    if not _field_ok(diagnosis, row, student_right) or contradicts:
        diagnosis = fb["diagnosis"]
        fixes.append("diagnosis")

    hints: list[str] = []
    for h in ans.hint_steps:
        if _field_ok(h, row, student_right) and h not in hints and h != diagnosis:
            hints.append(h)
    if len(hints) != len(ans.hint_steps):
        fixes.append("hints")
    for h in fb["hint_steps"]:
        if len(hints) >= 2:
            break
        if h not in hints:
            hints.append(h)
    hints = hints[:4]

    check = ans.check_question
    if not _field_ok(check, row, student_right):
        check = fb["check_question"]
        fixes.append("check")

    out = TutorAnswer(diagnosis, hints, check)
    if not language_ok(out.text(), row["language"]):
        out = TutorAnswer(fb["diagnosis"], fb["hint_steps"], fb["check_question"])
        fixes.append("language")
    return out, fixes


# ---------------------------------------------------------------- бэкенды

class RuleBackend:
    """Без модели: общий шаблон. Нужен, чтобы проверить, что сервис и бенч работают."""

    def generate(self, row: dict, fewshot: list[dict]) -> str:
        kk = row["language"] == "kk"
        if is_same_answer(row["student_answer"], row["correct_answer"]):
            ans = TutorAnswer(
                "Жауабың дұрыс." if kk else "Ответ верный.",
                ["Шешу қадамдарын тағы бір рет түсіндіріп көр." if kk
                 else "Попробуй ещё раз объяснить шаги своего решения."],
                "Осы тәсіл басқа сандармен де жұмыс істей ме?" if kk
                else "Сработает ли твой способ с другими числами?")
        else:
            ans = TutorAnswer(
                "Жауабың дұрыс емес: шешудің бір қадамында қате бар." if kk
                else "Ответ неверный: в одном из шагов решения есть ошибка.",
                ["Тапсырманың шартын қайта оқы." if kk else "Перечитай условие задачи.",
                 "Әр қадамды жеке тексер." if kk else "Проверь каждый шаг по отдельности."],
                "Қай қадамда қателескеніңді таба аласың ба?" if kk
                else "На каком шаге могла появиться ошибка?")
        return json.dumps(ans.to_dict(), ensure_ascii=False)


class HFBackend:
    """transformers. На CPU медленно — для отладки; метрики считайте через llamacpp."""

    def __init__(self):
        import torch
        from transformers import AutoTokenizer

        model_id = os.getenv("MODEL_ID", DEFAULT_MODEL_ID)
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        dtype = torch.float16 if torch.cuda.is_available() else torch.float32
        try:
            from transformers import AutoModelForCausalLM
            model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=dtype)
        except (ValueError, KeyError):
            # Qwen3.5 опубликована как image-text-to-text; текстовую часть грузим так
            from transformers import AutoModelForImageTextToText
            model = AutoModelForImageTextToText.from_pretrained(model_id, torch_dtype=dtype)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = model.to(self.device).eval()
        self.max_new_tokens = int(os.getenv("MAX_NEW_TOKENS", "256"))

    def generate(self, row: dict, fewshot: list[dict]) -> str:
        import torch

        prompt = self.tokenizer.apply_chat_template(
            build_messages(row, fewshot), tokenize=False, add_generation_prompt=True,
            enable_thinking=False)
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)
        with torch.no_grad():
            out = self.model.generate(**inputs, max_new_tokens=self.max_new_tokens,
                                      do_sample=False)
        return self.tokenizer.decode(out[0][inputs["input_ids"].shape[1]:],
                                     skip_special_tokens=True)


class LlamaCppBackend:
    """llama-server внутри Docker-образа (OpenAI-совместимый /v1/chat/completions)."""

    def __init__(self):
        import requests

        self.requests = requests
        self.url = os.getenv("LLAMA_URL", "http://127.0.0.1:8081") + "/v1/chat/completions"
        self.max_tokens = int(os.getenv("MAX_NEW_TOKENS", "256"))

    def generate(self, row: dict, fewshot: list[dict]) -> str:
        resp = self.requests.post(self.url, timeout=60, json={
            "messages": build_messages(row, fewshot),
            "temperature": 0, "max_tokens": self.max_tokens, "cache_prompt": True,
            # Qwen3.5 по умолчанию «думает» перед ответом; репетитору это не нужно
            "chat_template_kwargs": {"enable_thinking": False},
        })
        resp.raise_for_status()
        return resp.json()["choices"][0]["message"]["content"]


BACKENDS = {"rule": RuleBackend, "hf": HFBackend, "llamacpp": LlamaCppBackend}


class Tutor:
    def __init__(self, backend: str | None = None, fewshot_k: int | None = None):
        name = backend or os.getenv("TUTOR_BACKEND", "rule")
        self.backend = BACKENDS[name]()
        k = int(os.getenv("FEWSHOT_K", "2")) if fewshot_k is None else fewshot_k
        self.fewshot = load_fewshot(k=k)

    def answer(self, row: dict) -> tuple[TutorAnswer, str]:
        """Возвращает (проверенный ответ, сырой текст модели). Ответ никогда не пустой."""
        if UNKNOWN_TOPIC == "template" and fallback_bank().topic(row["task"], row["language"], row.get("subject"))[0] is None:
            # незнакомая тема: модель здесь путает формулы с похожих тем, шаблон предмета надёжнее
            right = is_same_answer(row["student_answer"], row["correct_answer"])
            fb = generic_answer(row, right)
            self.last_fixes = ["unknown_topic"]
            return TutorAnswer(fb["diagnosis"], fb["hint_steps"], fb["check_question"]), ""
        try:
            raw = self.backend.generate(row, self.fewshot)
        except Exception as exc:  # noqa: BLE001 — модель недоступна: отвечаем запасным
            raw = f"ERROR: {exc}"
        try:
            ans, self.last_fixes = finalize(parse_answer(raw), row)
        except Exception:  # noqa: BLE001 — последняя линия: целиком запасной ответ
            ans, self.last_fixes = finalize(None, row)
        return ans, raw
