"""Урезает словарь model.gguf под язык репетитора: выполняется при сборке образа (см. Dockerfile).

Словарь Qwen3.5 — 248 тыс. токенов, и на каждый сгенерированный токен модель считает логиты по всем:
выходной слой (общий с таблицей эмбеддингов) — треть весов модели. Репетитор пишет на русском и
казахском, а 124 тыс. токенов словаря — английские и прочие латинские слова, 82 тыс. — иероглифы,
арабица, хангыль и т. п. Остаются:
  - все токены кириллицы, греческого (Δ, λ, ρ), цифр, знаков и формул;
  - служебные (<|im_start|>…) и 256 байтовых — любой текст по-прежнему токенизируется;
  - латинские — только из списка docker/vocab_keep.txt (его строит train/vocab_keep.py: латиница
    промптов и эталонов обучающих данных, короткие токены, слова кода и единицы);
  - замыкание по слияниям BPE: все части, из которых собирается оставленный токен, тоже остаются,
    поэтому текст из оставленных токенов токенизируется ровно как раньше.
Строки эмбеддингов (это и строки выходного слоя) для оставленных токенов не меняются — логиты те же,
модель просто не может выбрать выброшенный токен. Веса не пересчитываются, только выбираются строки.

usage: python3 vocab_trim.py in.gguf out.gguf --keep vocab_keep.txt
"""

import argparse
import sys
import unicodedata

import gguf
import numpy as np

ALLOWED_SCRIPTS = {"CYRILLIC", "GREEK"}
CONTROL, USER_DEFINED, NORMAL = 3, 4, 1


def byte_encoder() -> dict[int, str]:
    """Байт → символ, как в байтовом BPE GPT-2 (так токены записаны в GGUF)."""
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, map(chr, cs)))


B2U = byte_encoder()
U2B = {v: k for k, v in B2U.items()}


def kept_by_script(token: str) -> bool:
    """Токен без латинских букв и без букв чужих письменностей."""
    try:
        text = bytes(U2B[c] for c in token).decode("utf-8", errors="ignore")
    except KeyError:
        return True
    for ch in text:
        if unicodedata.category(ch)[0] in "PSZNMC":  # знаки, символы, пробелы, цифры, диакритика
            continue
        if unicodedata.name(ch, "?").split()[0] not in ALLOWED_SCRIPTS:
            return False
    return True


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("dst")
    ap.add_argument("--keep", required=True, help="id токенов, которые остаются при любом раскладе")
    a = ap.parse_args()

    r = gguf.GGUFReader(a.src)
    f = r.fields
    tokens = f["tokenizer.ggml.tokens"].contents()
    types = f["tokenizer.ggml.token_type"].contents()
    merges = f["tokenizer.ggml.merges"].contents()
    idx = {t: i for i, t in enumerate(tokens)}

    keep = {i for i, ty in enumerate(types) if ty in (CONTROL, USER_DEFINED)}
    keep |= {i for i, (t, ty) in enumerate(zip(tokens, types)) if ty == NORMAL and kept_by_script(t)}
    keep |= {idx[c] for c in B2U.values()}
    with open(a.keep, encoding="utf-8") as fh:
        keep |= {int(line) for line in fh if line.strip() and not line.startswith("#")}

    pairs = [m.split(" ", 1) for m in merges]
    changed = True
    while changed:
        changed = False
        for p, q in pairs:
            if idx.get(p + q) in keep:
                for s in (p, q):
                    if idx[s] not in keep:
                        keep.add(idx[s])
                        changed = True

    order = sorted(keep)
    new_id = {old: new for new, old in enumerate(order)}
    kept_merges = [m for m, (p, q) in zip(merges, pairs)
                   if idx[p] in keep and idx[q] in keep and idx.get(p + q) in keep]

    w = gguf.GGUFWriter(a.dst, arch=f["general.architecture"].contents(), endianess=r.endianess)
    for fld in f.values():
        if fld.name == "general.architecture" or fld.name.startswith("GGUF."):
            continue
        vt = fld.types[0]
        st = fld.types[-1] if vt == gguf.GGUFValueType.ARRAY else None
        val = fld.contents()
        if fld.name == "tokenizer.ggml.tokens":
            val = [tokens[o] for o in order]
        elif fld.name == "tokenizer.ggml.token_type":
            val = [types[o] for o in order]
        elif fld.name == "tokenizer.ggml.merges":
            val = kept_merges
        elif fld.name.startswith("tokenizer.ggml.") and fld.name.endswith("_token_id"):
            if val not in new_id:
                sys.exit(f"служебный токен {fld.name}={val} не попал в словарь")
            val = new_id[val]
        w.add_key_value(fld.name, val, vt, sub_type=st)

    data = {}
    for t in r.tensors:
        d = t.data
        if d.shape[0] == len(tokens) and t.name.startswith("token_embd"):  # строки = токены
            d = np.ascontiguousarray(d[order])
        elif len(tokens) in d.shape:
            sys.exit(f"тензор {t.name} {d.shape} зависит от словаря — не умею его урезать")
        data[t.name] = d
        w.add_tensor_info(t.name, d.shape, d.dtype, d.nbytes, t.tensor_type)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_ti_data_to_file()
    for t in r.tensors:
        w.write_tensor_data(data[t.name], tensor_endianess=r.endianess)
    w.close()
    print(f"словарь {len(tokens)} → {len(order)} токенов, слияний {len(merges)} → {len(kept_merges)}")


if __name__ == "__main__":
    main()
