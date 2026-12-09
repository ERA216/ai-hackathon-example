"""Собирает kaggle/ai_tutor_finetune.ipynb — Kaggle-ноутбук команды (код ячеек — здесь, чтобы его было удобно читать в git).

    python kaggle/make_notebook.py
"""

import json
from pathlib import Path

CELLS = [
    ("markdown", """# ИИ-репетитор: дообучение Qwen3.5-0.8B и сборка `model.gguf`

Ноутбук воспроизводит модель из образа команды целиком:

1. клонирует репозиторий команды;
2. генерирует синтетические задачи (`train/synth`, детерминированно), добавляет задачи модели-учителя по новым темам (`data/teacher.csv`, файл в репозитории) и собирает диалоги для обучения (`train/prepare_data.py`);
3. дообучает LoRA на двух T4 (`train/sft.py train`);
4. сливает LoRA с базовыми весами и конвертирует в GGUF скриптом llama.cpp той же версии, что в базовом образе (b13075);
5. квантует и кладёт `model.gguf` в Output, печатает SHA-256 — он должен совпасть с файлом в релизе.

**Настройки:** Accelerator — GPU T4 ×2, Internet — On. Время — около часа."""),
    ("code", """# Параметры запуска
REPO = "https://github.com/ERA216/ai-hackathon-example"   # репозиторий команды
REF = "main"                 # ветка или коммит
EPOCHS = 3
LR, RANK, ALPHA = 2e-4, 64, 128   # LoRA
QUANT = "Q4_K_M"             # тип квантования итогового model.gguf
EMB = "q4_k"                 # таблица эмбеддингов (она же выходной слой): q6_k → q4_k даёт +30% к генерации
LLAMA_TAG = "b13075"         # как в базовом образе организатора"""),
    ("code", """import os, subprocess, sys, shutil, hashlib, glob
import torch

def run(cmd, **kw):
    print("$", cmd, flush=True)
    subprocess.run(cmd, shell=True, check=True, **kw)

# torchao из образа Kaggle несовместим с peft 0.21; версии библиотек — как при обучении модели из релиза
run("pip uninstall -y -q torchao")
run("pip install -q transformers==5.20.2 peft==0.21.2 accelerate==1.15.0")
if os.path.exists("/kaggle/working/repo"):
    shutil.rmtree("/kaggle/working/repo")
run(f"git clone -q {REPO} /kaggle/working/repo && cd /kaggle/working/repo && git checkout -q {REF} && git log -1 --oneline")
os.chdir("/kaggle/working/repo")
print("GPU:", [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])"""),
    ("code", """# Данные: 2000 записей data/train.csv + синтетика на 40 новых тем (верные ответы считает код)
# + задачи модели-учителя по ~140 новым темам (data/teacher.csv, см. train/teacher.py; API здесь не нужен)
run("python -m train.synth --per-topic 50 --seed 7 --out build/synth.csv")
run("python -m train.prepare_data --train data/train.csv build/synth.csv data/teacher.csv --out build/data")
run("sha256sum build/synth.csv data/teacher.csv build/data/train.jsonl")"""),
    ("code", """# Дообучение: LoRA на всех линейных слоях, потери только по ответу.
# T4 не умеет bf16 — смешанная точность fp16; батч 4 × 2 GPU × накопление 4 = 32.
ngpu = torch.cuda.device_count()
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
args = (f"--data build/data --out out --epochs {EPOCHS} --lr {LR} --rank {RANK} --alpha {ALPHA} "
        "--fp16 --grad-ckpt --batch 4 --global-batch 32")
launcher = f"torchrun --standalone --nproc_per_node {ngpu}" if ngpu > 1 else "python"
run(f"{launcher} train/sft.py train {args}")"""),
    ("code", """# Слияние LoRA (в fp32) и конвертация в GGUF f16 скриптом llama.cpp той же версии
run(f"python train/sft.py export --out out --outtype f16 --llama-dir /tmp/llama.cpp --merged-dir /tmp/merged")"""),
    ("code", """# Квантование готовой сборкой llama.cpp b13075 (та же, что в базовом образе)
url = f"https://github.com/ggml-org/llama.cpp/releases/download/{LLAMA_TAG}/llama-{LLAMA_TAG}-bin-ubuntu-x64.tar.gz"
run(f"mkdir -p /tmp/llama-bin && curl -fsSL {url} | tar xz -C /tmp/llama-bin")
quantize = glob.glob("/tmp/llama-bin/**/llama-quantize", recursive=True)[0]
bindir = os.path.dirname(quantize)
env = {**os.environ, "LD_LIBRARY_PATH": bindir}
run(f"{quantize} --token-embedding-type {EMB} --output-tensor-type {EMB} out/model-f16.gguf "
    f"/kaggle/working/model.gguf {QUANT}", env=env)
h = hashlib.sha256(open("/kaggle/working/model.gguf", "rb").read()).hexdigest()
print("model.gguf", round(os.path.getsize("/kaggle/working/model.gguf") / 2**20), "МБ, SHA-256", h)"""),
    ("code", """# Проверка: модель отвечает в нужном формате на задачу из data/check.csv (CPU, как в образе)
import csv, json, time, requests
server = subprocess.Popen(f"{bindir}/llama-server -m /kaggle/working/model.gguf --port 8081 -t 4 -c 4096 "
                          "--log-disable",
                          shell=True, env=env)
for _ in range(120):                 # пока модель грузится, /health отвечает 503
    try:
        if requests.get("http://127.0.0.1:8081/health", timeout=1).ok:
            break
    except requests.RequestException:
        pass
    time.sleep(1)
else:
    raise RuntimeError("llama-server не поднялся за 120 с")
os.environ.update(TUTOR_BACKEND="llamacpp", PROMPT_MODE="ft", LLAMA_URL="http://127.0.0.1:8081")
sys.path.insert(0, os.getcwd())
from app.tutor import Tutor
tutor = Tutor()
rows = list(csv.DictReader(open("data/check.csv", encoding="utf-8")))
for row in (rows[0], next(r for r in rows if r["language"] == "kk")):
    t = time.time()
    ans, raw = tutor.answer(row)
    assert raw and not raw.startswith("ERROR"), f"модель не ответила: {raw[:200]}"
    print(f"{row['language']} | {row['task'][:80]}\\nученик: {row['student_answer']}  ({time.time() - t:.1f} с)")
    print("модель:", raw.strip().replace("\\n", " / ")[:300])
    print(json.dumps(ans.to_dict(), ensure_ascii=False, indent=1), "\\n")
server.terminate()"""),
    ("code", """# В Output остаются model.gguf и журнал обучения; промежуточные файлы удаляем
shutil.copy("out/train_log.json", "/kaggle/working/train_log.json")
os.chdir("/kaggle/working")
shutil.rmtree("/kaggle/working/repo")
print(sorted(os.listdir("/kaggle/working")))"""),
]


def main() -> None:
    nb = {
        "cells": [
            {"cell_type": kind, "metadata": {}, "source": src.splitlines(keepends=True),
             **({"outputs": [], "execution_count": None} if kind == "code" else {})}
            for kind, src in CELLS
        ],
        "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                     "language_info": {"name": "python"}},
        "nbformat": 4, "nbformat_minor": 5,
    }
    out = Path(__file__).with_name("ai_tutor_finetune.ipynb")
    out.write_text(json.dumps(nb, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(out)


if __name__ == "__main__":
    main()
