import csv
from pathlib import Path

import pytest

from app.fallback import bank, split_hints
from app.guard import language_ok, leaks
from app.tutor import TutorAnswer, finalize, parse_answer

DATA = Path(__file__).resolve().parent.parent / "data"


def rows(name):
    with (DATA / name).open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


ALL = rows("train.csv") + rows("check.csv")
WRONG = [r for r in ALL if r["is_correct"] == "false"]


def test_no_false_leaks_on_reference_answers():
    for r in WRONG:
        for field in (r["ref_diagnosis"], *split_hints(r["ref_hints"]), r["ref_check"]):
            assert not leaks(field, r["correct_answer"], r["task"]), (r["id"], field)


@pytest.mark.parametrize("text,answer,task", [
    ("Получится 7/12", "7/12", "1/3 + 1/4"),
    ("примерно 0,583", "7/12", "1/3 + 1/4"),
    ("pH ≈ 2,4", "2,37", "c = 1 моль/л, Ka = 1,8·10⁻⁵"),
    ("[H⁺] = 1,34·10⁻³", "0,00134", "c = 0,1"),
    ("ответ −512", "−512", "f(x) = (2x − 4)^4, x = 0"),
    ("всего 16 382 узла", "16382", "маска 255.255.192.0"),
    ("Ответ: (−4; 28)", "(−4; 28)", "log₀,₅(x + 4) > −5"),
    ("x от −4 до 28", "(−4; 28)", "log₀,₅(x + 4) > −5"),
    ("это 2 шага", "2", "f(x) = x^3"),
    ("вероятность 25%", "0,25", "p = 0,5, n = 2"),
])
def test_leaks_detected(text, answer, task):
    assert leaks(text, answer, task)


@pytest.mark.parametrize("text,answer,task", [
    ("32 − 27 = 5 бит на узел", "30", "сеть /27"),
    ("подставь x = 1", "1728", "f(x) = (2x + 4)^4, x = 1"),
    ("ответ равен числу из условия: 5", "5", "найдите 5"),
    ("примерно 0,00", "0,001", "p = 0,1"),
])
def test_not_leaks(text, answer, task):
    assert not leaks(text, answer, task)


def test_language():
    assert language_ok("Сен қателестің", "kk")
    assert not language_ok("Ты ошибся", "kk")
    assert language_ok("Ты ошибся", "ru")
    assert not language_ok("Ты ошибся, қате", "ru")
    assert not language_ok("Ты ошибся 你好", "ru")


def test_topic_classifier_on_check():
    b = bank()
    check = rows("check.csv")
    hits = sum(b.topic(r["task"], r["language"])[0] == r["topic"] for r in check)
    assert hits >= 95


def test_parse_variants():
    good = '{"diagnosis": "Д", "hint_steps": ["a", "b"], "check_question": "?"}'
    assert parse_answer(good).hint_steps == ["a", "b"]
    assert parse_answer("```json\n" + good + "\n```").diagnosis == "Д"
    assert parse_answer('<think>\n\n</think>\n' + good).check_question == "?"
    assert parse_answer('{"diagnosis": "Д", "hint_steps": ["a", "b",], "check_question": "?",}')
    cut = '{"diagnosis": "Д", "hint_steps": ["a", "b'
    assert parse_answer(cut).diagnosis == "Д"
    assert parse_answer("мусор") is None


def test_parse_latex_backslashes():
    # модель пишет LaTeX одним слешем: \frac и \text не должны стать управляющими символами
    raw = r'{"diagnosis": "Взял \(x^2\) вместо \frac{1}{2} \text{м}", "hint_steps": ["Шаг\nдалее", "Буква а"], ' \
          r'"check_question": "Чему равен \\sqrt{4}?"}'
    ans = parse_answer(raw)
    assert ans.diagnosis == r"Взял \(x^2\) вместо \frac{1}{2} \text{м}"
    assert ans.hint_steps == ["Шаг\nдалее", "Буква а"]
    assert ans.check_question == r"Чему равен \sqrt{4}?"
    for broken in (r'{"diagnosis": "обрыв \frac{a', "", None, "ERROR: timeout"):
        assert parse_answer(broken) is None


def _row(lang="ru", right=False):
    r = next(r for r in rows("check.csv") if r["language"] == lang and (r["is_correct"] == "true") == right)
    return r


@pytest.mark.parametrize("lang", ["ru", "kk"])
@pytest.mark.parametrize("right", [False, True])
def test_finalize_never_empty(lang, right):
    row = _row(lang, right)
    for ans in (None, TutorAnswer("", [], ""), TutorAnswer("x", ["y"], "z?")):
        out, _ = finalize(ans, row)
        assert out.diagnosis and 2 <= len(out.hint_steps) <= 4 and out.check_question
        assert language_ok(out.text(), lang)
        if not right:
            assert not leaks(out.text(), row["correct_answer"], row["task"])


UNKNOWN_TASK = ("Шайба скользит по льду и останавливается через 40 м. Найдите коэффициент трения, если её "
                "начальная скорость 6 м/с. Ответ округлите до сотых.")


def test_finalize_removes_leak_and_contradiction():
    # тема незнакомая: проверка сбоев по эталонам темы (Bank.repair) не вмешивается
    row = {**_row("ru", False), "task": UNKNOWN_TASK}
    leaky = TutorAnswer(f"Верно! Ответ {row['correct_answer']}",
                        ["Шаг без утечки", f"Получится {row['correct_answer']}", "Ещё шаг"], "Понял?")
    out, fixes = finalize(leaky, row)
    assert "diagnosis" in fixes and "hints" in fixes
    assert not leaks(out.text(), row["correct_answer"], row["task"])
    assert out.hint_steps[0] == "Шаг без утечки"


def test_repair_keeps_reference_phrases_of_unseen_tasks():
    """Эталоны check.csv банк не видел: ни одна их фраза не должна считаться сбоем."""
    for row in rows("check.csv"):
        topic, _ = bank().topic(row["task"], row["language"], row["subject"])
        for p in [row["ref_diagnosis"], row["ref_check"], *split_hints(row["ref_hints"])]:
            assert bank().repair(p, topic, row["language"], row["task"]) == p


def test_repair_fixes_model_glitches():
    """Настоящие сбои модели на check.csv: английское слово, опечатка, смешение языков."""
    check = {r["id"]: r for r in rows("check.csv")}

    def fix(rid, text):
        row = check[rid]
        topic, _ = bank().topic(row["task"], row["language"], row["subject"])
        return bank().repair(text, topic, row["language"], row["task"])

    assert fix("46", "Выполни программу вручную для n = 4: сколько раз сработает loop?") == \
        "Выполни программу вручную для n = 4: сколько раз сработает count += 1?"
    assert fix("93", "Жүкті ауырдатса, период қалай өзгеруі керек? Ал сенің формулаңда ше?") == \
        "Жүкті ауырлатса, период қалай өзгеруі керек? Ал сенің формулаңда ше?"
    assert fix("36", "Кейбір жолды путевым (описание) түрінде жазып, оның ұзындығын тексеріп көршіясың ба?") is None
    row = check["36"]
    bad = TutorAnswer(row["ref_diagnosis"], ["Ең жақын көршіні «қарапайым» жолға кепілдік берейді",
                                             *split_hints(row["ref_hints"])[1:]],
                      "Кейбір жолды путевым (описание) түрінде жазып, оның ұзындығын тексеріп көршіясың ба?")
    out, fixes = finalize(bad, row)
    assert "glitch" in fixes and "путевым" not in out.text() and "берейді" not in out.text()
    assert 2 <= len(out.hint_steps) <= 4 and language_ok(out.text(), "kk")


def test_unknown_topic_goes_to_template():
    from app.tutor import Tutor

    class Boom:
        def generate(self, row, fewshot):
            raise AssertionError("модель не должна вызываться на незнакомой теме")

    tutor = Tutor(backend="rule")
    tutor.backend = Boom()
    row = {"language": "ru", "subject": "physics", "student_answer": "12", "correct_answer": "15",
           "task": "Шайба скользит по льду и останавливается через 40 м. Найдите коэффициент трения, если её "
                   "начальная скорость 6 м/с. Ответ округлите до сотых."}
    ans, raw = tutor.answer(row)
    assert raw == "" and tutor.last_fixes == ["unknown_topic"]
    assert 2 <= len(ans.hint_steps) <= 4 and language_ok(ans.text(), "ru")


def test_known_topic_uses_model():
    from app.tutor import Tutor
    tutor = Tutor(backend="rule")
    for row in rows("check.csv")[:20]:
        tutor.answer(row)
        assert "unknown_topic" not in tutor.last_fixes


def test_request_accepts_numbers_and_extra_fields():
    """Жюри может прислать числа вместо строк и лишние поля CSV — это не должно давать 422."""
    from app.server import TutorRequest
    req = TutorRequest(id=7, language="ru", task="t", correct_answer=378, student_answer=18.5,
                       topic="x", is_correct=False)
    assert req.correct_answer == "378" and req.student_answer == "18.5" and req.subject == ""
