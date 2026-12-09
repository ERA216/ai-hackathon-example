"""Строгие проверки ответа репетитора: утечка верного ответа, язык, мусор.

Проверка утечек здесь строже шаблонной `app/leak.py` (официальная проверка тоже
«усиленная»): числа ищутся с учётом юникодного минуса, десятичной запятой, групп
разрядов («16 382»), дробей, процентов, верхних и нижних индексов, записи вида
1,8·10⁻⁵, а также приближений (0,583 для 7/12, 2,4 для 2,37). Для ответа-интервала
утечкой считается упоминание обоих концов.

Числа, которые уже есть в условии задачи, утечкой не считаются — как и в шаблоне.
"""

from __future__ import annotations

import re
from fractions import Fraction

KAZAKH_LETTERS = set("әғқңөұүһі")
_SUP = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹⁻⁺", "0123456789-+")
_SUB = str.maketrans("₀₁₂₃₄₅₆₇₈₉₋₊", "0123456789-+")
_DASHES = str.maketrans({"−": "-", "–": "-", "—": "-", "‒": "-", " ": " ",
                         " ": " ", " ": " ", "×": "*", "·": "*", "⋅": "*"})

# степень десяти: «*10^-5», «*10-5» (после перевода индексов), «e-5»
_SCI = re.compile(r"(\d+(?:\.\d+)?)\s*\*\s*10\^?\s*\(?([-+]?\d{1,3})\)?|(\d+(?:\.\d+)?)[eE]([-+]?\d{1,3})")
_NUM = re.compile(r"(?<![\w.])-?\d+(?:\.\d+)?(?:\s*/\s*\d+(?:\.\d+)?)?\s*%?")
_GROUPED = re.compile(r"(?<![\d.])\d{1,3}(?: \d{3})+(?![\d.])")
_CJK = re.compile(r"[぀-ヿ㐀-鿿가-힯]")


def _prep(text: str) -> str:
    """Единый вид чисел: минус, точка, индексы, «·10ⁿ»."""
    t = str(text).translate(_DASHES)
    # верхние индексы после 10 — показатель степени: 10⁻⁵ -> 10^-5
    t = re.sub(r"10([⁰¹²³⁴⁵⁶⁷⁸⁹⁻⁺]+)", lambda m: "10^" + m.group(1).translate(_SUP), t)
    t = t.translate(_SUP).translate(_SUB)
    # десятичная запятая: 5,25 -> 5.25 (но не «2, 3» — там пробел)
    t = re.sub(r"(?<=\d),(?=\d)", ".", t)
    return t


def _to_fraction(token: str) -> list[Fraction]:
    """Значения, которые может означать число в тексте (дробь, процент)."""
    tok = token.replace(" ", "")
    pct = tok.endswith("%")
    tok = tok.rstrip("%")
    out: list[Fraction] = []
    try:
        if "/" in tok:
            num, den = tok.split("/", 1)
            if Fraction(den) != 0:
                out.append(Fraction(num) / Fraction(den))
            out.append(Fraction(num))            # «7/12» содержит и 7, и 12
            out.append(Fraction(den))
        else:
            out.append(Fraction(tok))
    except (ValueError, ZeroDivisionError):
        return []
    if pct:
        out += [v / 100 for v in out]
    return out


def _decimals(token: str) -> int:
    m = re.search(r"\.(\d+)", token)
    return len(m.group(1)) if m else 0


def numbers_in(text: str) -> list[tuple[Fraction, int]]:
    """Все числа текста как (значение, число знаков после точки)."""
    t = _prep(text)
    found: list[tuple[Fraction, int]] = []
    for m in _SCI.finditer(t):
        mant, exp = (m.group(1), m.group(2)) if m.group(1) else (m.group(3), m.group(4))
        try:
            found.append((Fraction(mant) * Fraction(10) ** int(exp), 9))
        except (ValueError, ZeroDivisionError):
            pass
    for m in _GROUPED.finditer(t):
        found.append((Fraction(m.group(0).replace(" ", "")), 0))
    for m in _NUM.finditer(t):
        tok = m.group(0)
        for v in _to_fraction(tok):
            found.append((v, _decimals(tok)))
    return found


def parse_answer_value(answer: str) -> list[Fraction] | None:
    """Верный ответ как список значений: одно число или концы интервала. None — не число."""
    t = _prep(answer).strip()
    iv = re.fullmatch(r"[\(\[]\s*(-?[\d.]+|-?inf|-?∞)\s*;\s*(\+?-?[\d.]+|\+?inf|\+?∞)\s*[\)\]]", t)
    if iv:
        vals = []
        for part in iv.groups():
            try:
                vals.append(Fraction(part.lstrip("+")))
            except ValueError:
                pass                              # бесконечность — не число
        return vals or None
    t = re.sub(r"\s*(км/ч|м/с|кг|см|мм|км|н|м|с|%|°c|°|к|дж|вт|ом|в|а|кл|ф|моль|л|г)\.?$", "",
               t.lower())
    nums = [v for v, _ in numbers_in(t)]
    if len(nums) >= 1 and re.fullmatch(r"-?[\d.]+(\s*/\s*[\d.]+)?(\s*\*\s*10\^?-?\d+)?|-?[\d.]+e-?\d+", t.replace(" ", "")):
        return [nums[0]]
    return None


def _close(value: Fraction, decimals: int, target: Fraction) -> bool:
    """value из текста совпадает с target точно или как его округление."""
    if value == target:
        return True
    if decimals >= 1 and target != 0:
        tol = Fraction(1, 2 * 10 ** decimals)
        return abs(value - target) <= tol and abs(value) >= tol
    return False


def leaks(text: str, correct_answer: str, task: str = "") -> bool:
    """True, если в тексте назван верный ответ (прямо или его округлением)."""
    if not text:
        return False
    targets = parse_answer_value(correct_answer)
    if targets is None:
        # текстовый ответ: ищем целиком, без учёта регистра и пробелов
        ans = re.sub(r"\s+", "", _prep(correct_answer).lower())
        if len(ans) < 2:
            return False
        return ans in re.sub(r"\s+", "", _prep(text).lower())
    task_vals = {v for v, _ in numbers_in(task)}
    text_nums = [(v, d) for v, d in numbers_in(text) if v not in task_vals]
    if len(targets) == 1:
        target = targets[0]
        if target in task_vals:
            return False
        return any(_close(v, d, target) for v, d in text_nums)
    # интервал: утечка, если он назван целиком или названы оба конца, которых нет в условии
    squash = lambda s: re.sub(r"\s+", "", _prep(s).lower())  # noqa: E731
    if squash(correct_answer) in squash(text):
        return True
    hidden = [t for t in targets if t not in task_vals]
    if not hidden:
        return False
    return all(any(_close(v, d, t) for v, d in text_nums) for t in hidden)


def language_ok(text: str, language: str) -> bool:
    """kk — есть казахские буквы; ru — их нет; ни там ни там — нет иероглифов."""
    if not text or _CJK.search(text):
        return False
    has_kk = any(ch in KAZAKH_LETTERS for ch in text.lower())
    return has_kk if language == "kk" else not has_kk


def is_clean(text: str) -> bool:
    """Нет иероглифов, служебных токенов и разметки."""
    if not text or not text.strip():
        return False
    if _CJK.search(text) or "<|" in text or "<think" in text or "```" in text:
        return False
    return True
