"""Данные от модели-учителя: новые темы, которых нет в открытых данных.

Зачем. Открытые данные и синтетика покрывают 45 тем. На них дообученная модель отвечает отлично,
а на незнакомой теме подставляет формулы из похожей знакомой: средний балл судьи на отложенных
темах падает с ~95 до ~17. В закрытом наборе 100 записей из 500 — новые темы. Учитель (Gemini 3.5 Flash-Lite
через Gemini API) пишет задачи и ответы репетитора по широкому школьному и вузовскому курсу,
чтобы модель училась разбирать задачу, а не вспоминать шаблон темы.

ТЗ разрешает синтетику от фронтир-моделей, если это описано в README. Учитель нужен только
при подготовке данных: результат — файл data/teacher.csv, его читает Kaggle-ноутбук, в образ
и в ноутбук ключ и API не попадают.

Каждая запись проходит те же проверки, что ответ сервиса: язык, нет иероглифов, верный ответ
не назван (app.guard.leaks), «верно/неверно» совпадает с ответами, 2–4 шага.

    python -m train.teacher --rounds 1                 # дописывает data/teacher.csv, повтор продолжает
    python -m train.teacher --rounds 1 --limit 2       # проба на двух темах
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.guard import is_clean, language_ok, leaks  # noqa: E402
from app.leak import is_same_answer  # noqa: E402
from bench.judge import Gemini, _json_array, load_key  # noqa: E402

OUT = ROOT / "data" / "teacher.csv"
FIELDS = ["id", "subject", "level", "topic", "language", "task", "correct_answer", "student_answer",
          "is_correct", "error_type", "ref_diagnosis", "ref_hints", "ref_check"]

S, V = "старшая школа", "вуз"
# Темы, которых нет в открытых данных. near — близкие к семи темам, отложенным для проверки
# обобщения (train.prepare_data --holdout-topics 7): в проверочной модели их нет, в финальной есть.
TOPICS: dict[str, list[tuple[str, str, bool]]] = {
    "math": [
        ("сумма арифметической прогрессии", S, False), ("теорема Виета", S, False),
        ("квадратное неравенство", S, False), ("система линейных уравнений", S, False),
        ("сложные проценты", S, False), ("формула Герона", S, False), ("теорема косинусов", S, False),
        ("теорема синусов", S, False), ("объём конуса", S, False), ("объём шара", S, False),
        ("площадь поверхности цилиндра", S, False), ("уравнение касательной", S, False),
        ("точка минимума функции", S, False), ("наибольшее значение функции на отрезке", S, False),
        ("площадь фигуры между графиками", S, False), ("показательное уравнение", S, False),
        ("показательное неравенство", S, False), ("значение логарифмического выражения", S, False),
        ("иррациональное уравнение", S, False), ("уравнение с модулем", S, False),
        ("классическая вероятность", S, False), ("вероятность независимых событий", S, False),
        ("математическое ожидание дискретной величины", V, False), ("дисперсия выборки", S, False),
        ("перестановки с повторениями", S, False), ("коэффициент бинома Ньютона", S, False),
        ("скалярное произведение векторов", S, False), ("определитель матрицы 3×3", V, False),
        ("произведение матриц", V, False), ("предел дробно-рациональной функции на бесконечности", V, False),
        ("правило Лопиталя", V, False), ("производная произведения", S, False),
        ("неопределённый интеграл заменой переменной", V, False), ("НОД и НОК", S, False),
        ("остаток от деления степени", S, False), ("уравнение с разделяющимися переменными", V, False),
        ("площадь кругового сектора", S, False), ("подобие треугольников", S, False),
        ("расстояние между точками на плоскости", S, False), ("медиана и среднее выборки", S, False),
        ("значение тригонометрического выражения", S, True), ("полная вероятность", S, True),
    ],
    "physics": [
        ("путь при равноускоренном движении", S, False), ("время свободного падения", S, False),
        ("второй закон Ньютона с трением", S, False), ("движение по наклонной плоскости", S, False),
        ("закон Гука", S, False), ("работа и мощность", S, False),
        ("высота подъёма по закону сохранения энергии", S, False), ("упругий центральный удар", S, False),
        ("центростремительное ускорение", S, False), ("первая космическая скорость", S, False),
        ("гидростатическое давление", S, False), ("сила Архимеда", S, False),
        ("количество теплоты при нагревании", S, False), ("плавление и парообразование", S, False),
        ("уравнение теплового баланса", S, False), ("изотермический процесс", S, False),
        ("работа газа при изобарном процессе", S, False), ("первый закон термодинамики", S, False),
        ("закон Кулона", S, False), ("напряжённость поля точечного заряда", S, False),
        ("ёмкость плоского конденсатора", S, False), ("энергия заряженного конденсатора", S, False),
        ("закон Ома для полной цепи", S, False), ("закон Джоуля — Ленца", S, False),
        ("сила Ампера", S, False), ("радиус траектории в магнитном поле", S, False),
        ("ЭДС индукции", S, False), ("энергия магнитного поля катушки", V, False),
        ("период колебательного контура", S, False), ("период математического маятника", S, False),
        ("длина волны и частота", S, False), ("закон преломления света", S, False),
        ("дифракционная решётка", S, False), ("энергия связи ядра", V, False),
        ("релятивистское замедление времени", V, False), ("плотность вещества", S, False),
        ("энергия фотона", S, True), ("длина волны де Бройля", V, True),
    ],
    "chemistry": [
        ("молярная масса вещества", S, False), ("массовая доля вещества в растворе", S, False),
        ("молярная концентрация", S, False), ("выход продукта реакции", S, False),
        ("масса продукта по уравнению реакции", S, False), ("относительная плотность газов", S, False),
        ("простейшая формула по массовым долям", S, False), ("степень окисления", S, False),
        ("коэффициенты в окислительно-восстановительной реакции", S, False), ("pH раствора щёлочи", S, False),
        ("смешивание растворов", S, False), ("кристаллогидраты", S, False),
        ("растворимость вещества", S, False), ("осмотическое давление", V, False),
        ("понижение температуры замерзания раствора", V, False), ("ЭДС гальванического элемента", V, False),
        ("произведение растворимости", V, False), ("число неспаренных электронов", S, False),
        ("массовая доля примесей", S, False), ("объёмная доля газа в смеси", S, False),
        ("средняя молярная масса смеси газов", S, False), ("степень диссоциации", V, False),
        ("энергия Гиббса и направление реакции", V, False), ("объём газа при нормальных условиях", S, False),
        ("закон эквивалентов", V, False), ("электролиз: объём газа на электроде", S, False),
        ("массовая доля элемента в смеси", S, False), ("константа диссоциации слабого основания", V, False),
        ("тепловой эффект по термохимическому уравнению", S, True), ("правило Вант-Гоффа", S, True),
        ("период полупревращения реакции", V, True),
    ],
    "informatics": [
        ("перевод из двоичной системы в десятичную", S, False), ("перевод в восьмеричную систему", S, False),
        ("сложение в двоичной системе", S, False), ("число единиц в двоичной записи", S, False),
        ("побитовые операции", S, False), ("сдвиги битов", S, False),
        ("число решений логического уравнения", S, False), ("время передачи файла", S, False),
        ("объём звукового файла", S, False), ("мощность алфавита", S, False),
        ("формула Хартли", S, False), ("длина кода Хаффмана", V, False), ("условие Фано", S, False),
        ("трассировка цикла while", S, False), ("значение рекурсивной функции", S, False),
        ("число сравнений в сортировке выбором", S, False), ("операции со стеком", S, False),
        ("высота двоичного дерева", V, False), ("число узлов полного двоичного дерева", V, False),
        ("коллизии в хеш-таблице", V, False), ("глубина цвета и палитра", S, False),
        ("перевод между произвольными системами счисления", S, False), ("число слов из алфавита", S, False),
        ("срезы списков в Python", S, False), ("сумма в цикле for", S, False),
        ("представление числа с плавающей точкой", V, False), ("асимптотическая сложность алгоритма", V, False),
        ("число путей в ориентированном графе", S, True), ("число адресов в сети", S, True),
        ("поиск в ширину", V, True),
    ],
}

LANG = {"ru": "русском", "kk": "казахском"}

SYSTEM = """Ты — опытный составитель учебных задач и методист-репетитор для школьников и студентов Казахстана. Пишешь грамотно на русском и казахском; казахский текст — естественный, с терминологией казахстанских учебников, без русских слов там, где есть казахские. Числа с десятичной запятой: 2,13."""

PROMPT = """Тема: «{topic}» (предмет: {subject}, уровень: {level}).

Составь {n} разных задач по этой теме на {lang} языке. Требования к каждой:
- условие с конкретными числами, у задачи один короткий ответ (число, интервал или короткая запись); если ответ нецелый, в условии сказано, до скольких знаков округлить и в каких единицах;
- solution — краткое решение (1–3 строки) с вычислением верного ответа; проверь арифметику;
- student_answer: в задачах {wrong_ids} ученик ошибся — ответ получен ОДНОЙ типичной для темы ошибкой (пропущен множитель, перепутана формула, не переведены единицы, знак, граница и т. п.), error — какая именно; в остальных ученик ответил верно (student_answer совпадает с correct_answer, error — пустая строка);
- ответ репетитора на {lang} языке, обращение на «ты»:
  diagnosis — 1–2 предложения. Если ученик ошибся — какая именно ошибка и где (конкретно, как в примере). Если прав — начни с «{right_word}:» и назови ключевое правило или шаг, благодаря которому ответ верен;
  hints — 2–4 коротких шага, по которым ученик сам получит верный ответ (формула, что подставить, что не забыть);
  check — один вопрос для самопроверки по этой задаче или по типу ошибки.
- ГЛАВНОЕ: в diagnosis, hints и check нельзя называть верный ответ ни в каком виде (ни числом, ни дробью, ни округлением, ни выражением, из которого он получается одним действием).

Пример стиля (другая тема):
{example}

Верни только JSON-массив из {n} объектов с ключами: task, solution, correct_answer, student_answer, error, diagnosis, hints (массив строк), check."""

EXAMPLES = {
    "ru": {"task": "Тележка массой 8 кг, движущаяся со скоростью 4 м/с, сталкивается с неподвижной тележкой массой 7 кг и сцепляется с ней. Найдите скорость тележек после удара. Ответ округлите до сотых, в м/с.",
           "solution": "8·4 = (8+7)·v, v = 32/15 ≈ 2,13", "correct_answer": "2,13", "student_answer": "2,92",
           "error": "применил закон сохранения энергии вместо импульса",
           "diagnosis": "Ты применил закон сохранения механической энергии, но при неупругом ударе часть энергии переходит в тепло.",
           "hints": ["При неупругом ударе сохраняется импульс, а кинетическая энергия — нет",
                     "Запиши импульс системы до удара и после, когда тележки движутся вместе",
                     "Приравняй импульсы и вырази общую скорость"],
           "check": "Сохраняется ли кинетическая энергия, если тележки сцепились и нагрелись?"},
    "kk": {"task": "Теңсіздікті шешіңіз: log₀,₅(x + 4) > −5. Жауабын аралық түрінде жазыңыз.",
           "solution": "0,5 < 1, таңба өзгереді: x + 4 < 32, x + 4 > 0 → (−4; 28)", "correct_answer": "(−4; 28)",
           "student_answer": "(28; +∞)", "error": "негізі 1-ден кіші болғанда таңбаны өзгертпеді",
           "diagnosis": "Логарифм негізі 1-ден кіші, сондықтан аргументтерге көшкенде теңсіздік таңбасы өзгереді.",
           "hints": ["0 < a < 1 негізінде логарифм кемімелі", "−5 санын 0,5 негізді логарифм түрінде жаз",
                     "Таңбаны өзгертіп, аргументтерге көш және мүмкін мәндер облысын ұмытпа: аргумент нөлден үлкен"],
           "check": "Қайсысы үлкен: log₀,₅ 2 немесе log₀,₅ 4?"},
}
RIGHT_WORD = {"ru": "Верно", "kk": "Дұрыс"}

SCHEMA = {
    "type": "ARRAY",
    "items": {
        "type": "OBJECT",
        "properties": {k: {"type": "STRING"} for k in ("task", "solution", "correct_answer", "student_answer",
                                                         "error", "diagnosis", "check")}
        | {"hints": {"type": "ARRAY", "items": {"type": "STRING"}}},
        "required": ["task", "solution", "correct_answer", "student_answer", "error", "diagnosis", "hints", "check"],
        "propertyOrdering": ["task", "solution", "correct_answer", "student_answer", "error", "diagnosis",
                             "hints", "check"],
    },
}


def validate(item: dict, language: str) -> tuple[dict | None, str]:
    """Запись в формате train.csv или (None, причина отказа)."""
    try:
        task, correct, student = (str(item[k]).strip() for k in ("task", "correct_answer", "student_answer"))
        diag, check = str(item["diagnosis"]).strip(), str(item["check"]).strip()
        hints = [str(h).strip() for h in item["hints"] if str(h).strip()]
    except (KeyError, TypeError):
        return None, "поля"
    if not (task and correct and student and diag and check) or not 2 <= len(hints) <= 4:
        return None, "пусто или число шагов"
    if any("|" in h for h in hints):
        return None, "разделитель в шаге"
    tutor = " ".join([diag, *hints, check])
    if not all(is_clean(x) for x in (task, tutor)) or not language_ok(task, language) \
            or not language_ok(tutor, language):
        return None, "язык"
    if any(m in tutor for m in ("//", "\\", "**", "C//")):
        return None, "разметка"
    right =is_same_answer(student, correct)
    if right != diag.startswith(RIGHT_WORD[language]):
        return None, "верно/неверно"
    if leaks(tutor, correct, task):
        return None, "утечка"
    return {"task": task, "correct_answer": correct, "student_answer": student,
            "is_correct": "true" if right else "false", "error_type": "" if right else str(item.get("error", ""))[:120],
            "ref_diagnosis": diag, "ref_hints": " | ".join(hints), "ref_check": check}, ""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="gemini-3.5-flash-lite")
    ap.add_argument("--rounds", type=int, default=1, help="сколько пачек на тему и язык")
    ap.add_argument("--per-call", type=int, default=4, help="задач в одном запросе")
    ap.add_argument("--rpm", type=float, default=4)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--thinking", default="low", help="thinkingLevel учителя: minimal, low, medium, high")
    ap.add_argument("--limit", type=int, default=0, help="только первые N тем (проба)")
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args()

    out = Path(args.out)
    done: set[str] = set()
    if out.exists():
        with out.open(encoding="utf-8") as f:
            done = {r["id"].rsplit("-", 1)[0] for r in csv.DictReader(f)}
    jobs = []
    topics = [(s, *t) for s in TOPICS for t in TOPICS[s]]
    for ti, (subject, topic, level, _near) in enumerate(topics[:args.limit or None]):
        for rnd in range(args.rounds):
            for lang in ("ru", "kk"):
                key = f"t{ti:03d}-{lang}-{rnd}"
                if key not in done:
                    jobs.append((key, subject, topic, level, lang, rnd))
    print(f"тем {len(topics)}; запросов {len(jobs)} (уже есть {len(done)})", flush=True)
    if not jobs:
        return

    gem = Gemini(load_key(), args.model, args.rpm, system=SYSTEM, schema=SCHEMA, temperature=0.7,
                 config={"thinkingConfig": {"thinkingLevel": args.thinking}} if args.thinking else None)
    lock = threading.Lock()
    stats: dict[str, int] = {}
    new_file = not out.exists()
    f = out.open("a", encoding="utf-8", newline="")
    w = csv.DictWriter(f, fieldnames=FIELDS)
    if new_file:
        w.writeheader()

    def run(job):
        key, subject, topic, level, lang, rnd = job
        rng = random.Random(key)
        n = args.per_call
        wrong = sorted(rng.sample(range(1, n + 1), k=max(1, round(n * 0.7))))
        text = PROMPT.format(topic=topic, subject=subject, level=level, n=n, lang=LANG[lang],
                             wrong_ids=", ".join(map(str, wrong)), right_word=RIGHT_WORD[lang],
                             example=json.dumps(EXAMPLES[lang], ensure_ascii=False, indent=1))
        items = _json_array(gem(text)) or []
        rows, why = [], []
        for k, item in enumerate(items if isinstance(items, list) else []):
            row, reason = validate(item if isinstance(item, dict) else {}, lang)
            if row:
                rows.append({"id": f"{key}-{k}", "subject": subject, "level": level, "topic": topic,
                             "language": lang, **row})
            else:
                why.append(reason)
        return key, rows, why, len(items) if isinstance(items, list) else 0

    with ThreadPoolExecutor(args.workers) as ex:
        futs = [ex.submit(run, j) for j in jobs]
        for i, fut in enumerate(as_completed(futs), 1):
            try:
                key, rows, why, got = fut.result()
            except Exception as e:  # noqa: BLE001 — один сбойный запрос не должен останавливать прогон
                print(f"  сбой: {e!r}"[:200], flush=True)
                continue
            with lock:
                w.writerows(rows)
                f.flush()
                stats["ok"] = stats.get("ok", 0) + len(rows)
                for r in why:
                    stats[r] = stats.get(r, 0) + 1
            if i % 10 == 0 or i == len(futs):
                print(f"  {i}/{len(futs)} запросов; записей {stats.get('ok', 0)}; отказы "
                      f"{ {k: v for k, v in stats.items() if k != 'ok'} }; токенов {gem.tokens}", flush=True)
    f.close()


if __name__ == "__main__":
    main()
