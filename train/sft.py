"""Дообучение Qwen3.5-0.8B (LoRA) на диалогах из train/prepare_data.py и экспорт в GGUF.

Запускается в Kaggle-ноутбуке (kaggle/train_kernel.py); локально имеет смысл только --smoke.

    python train/sft.py train  --data build/data --out out          # обучение → out/adapter
    python train/sft.py export --out out                             # слияние → out/merged → out/model-f16.gguf

Почему так:
  * Исходный чекпойнт — Qwen/Qwen3.5-0.8B: из него сделан базовый GGUF жюри (метаданные base-q8_0.gguf).
  * Промпт обучения строится тем же chat-шаблоном с enable_thinking=False, что и в сервисе
    (llama-server, /v1/chat/completions), лосс считается только по ответу репетитора.
  * LoRA вливается в веса и записывается поверх исходных safetensors: все прочие тензоры
    (MTP-голова, эмбеддинги, нормы, vision-часть) остаются байт-в-байт, поэтому конвертер llama.cpp
    видит тот же чекпойнт, что и для базовой модели, и MTP-слой для спекулятивного декодирования
    сохраняется.
  * Конвертер — convert_hf_to_gguf.py из llama.cpp b13075, той же версии, что в базовом образе.
"""

from __future__ import annotations

import argparse
import inspect
import json
import math
import os
import random
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import torch

BASE_REPO = "Qwen/Qwen3.5-0.8B"
LLAMA_TAG = "b13075"
SKIP = re.compile(r"visual|vision|mtp|lm_head|embed")


def log(*a) -> None:
    if int(os.environ.get("RANK", "0")) == 0:
        print(time.strftime("%H:%M:%S"), *a, flush=True)


def base_dir(repo: str = BASE_REPO) -> Path:
    from huggingface_hub import snapshot_download
    return Path(snapshot_download(repo))


def load_model(src: Path, dtype=torch.float32):
    from transformers import AutoConfig, AutoModelForCausalLM
    cfg = AutoConfig.from_pretrained(src)
    log("config:", type(cfg).__name__, getattr(cfg, "architectures", None))
    try:
        model = AutoModelForCausalLM.from_pretrained(src, dtype=dtype)
    except (ValueError, KeyError) as e:
        log("AutoModelForCausalLM не подошёл:", repr(e)[:200])
        from transformers import AutoModelForImageTextToText
        model = AutoModelForImageTextToText.from_pretrained(src, dtype=dtype)
    log("model:", type(model).__name__, f"{sum(p.numel() for p in model.parameters()) / 1e6:.0f}M params")
    return model


def lora_targets(model) -> list[str]:
    names = [n for n, m in model.named_modules()
             if isinstance(m, torch.nn.Linear) and re.search(r"layers\.\d+\.", n) and not SKIP.search(n)]
    kinds = sorted({re.sub(r".*layers\.\d+\.", "", n) for n in names})
    log(f"LoRA: {len(names)} линейных слоёв, виды: {kinds}")
    return names


# ---------- данные ----------

def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def encode(tok, ex: dict, max_len: int) -> dict | None:
    user, answer = ex["messages"][0]["content"], ex["messages"][1]["content"]
    prompt = tok.apply_chat_template([{"role": "user", "content": user}], tokenize=False,
                                     add_generation_prompt=True, enable_thinking=False)
    p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
    a_ids = tok(answer + "<|im_end|>", add_special_tokens=False)["input_ids"]
    if len(p_ids) + len(a_ids) > max_len:
        return None
    return {"input_ids": p_ids + a_ids, "labels": [-100] * len(p_ids) + a_ids}


class Rows(torch.utils.data.Dataset):
    def __init__(self, items: list[dict]):
        self.items = items

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, i: int) -> dict:
        return self.items[i]


def encode_all(tok, path: Path, max_len: int, limit: int | None = None) -> Rows:
    raw = load_jsonl(path)[:limit] if limit else load_jsonl(path)
    items = [e for e in (encode(tok, ex, max_len) for ex in raw) if e]
    lens = sorted(len(e["input_ids"]) for e in items)
    log(f"{path.name}: {len(items)}/{len(raw)} примеров, длина медиана {lens[len(lens) // 2]}, "
        f"макс {lens[-1]}")
    return Rows(items)


# ---------- обучение ----------

class AnswerCollator:
    """Паддинг слева и logits_to_keep: логиты на словарь в 248 тыс. считаются только для ответа.

    При паддинге слева все ответы стоят в конце строки, и модели достаточно последних
    k позиций (k = самый длинный ответ в батче + 1). Логиты — треть вычислений прямого прохода
    и основная часть памяти: на 6 ГБ батч 4 иначе выходит за видеопамять.
    """

    def __init__(self, tok):
        from transformers import DataCollatorForSeq2Seq
        tok.padding_side = "left"
        self.inner = DataCollatorForSeq2Seq(tok, padding=True, label_pad_token_id=-100, pad_to_multiple_of=8)

    def __call__(self, features):
        batch = self.inner(features)
        labels = batch["labels"]
        width = labels.shape[1]
        has = labels != -100
        first = torch.where(has.any(1), has.int().argmax(1), torch.full_like(has[:, 0], width, dtype=torch.long))
        batch["logits_to_keep"] = int(min(width, width - int(first.min()) + 1))
        return batch


class _AnswerCE(torch.autograd.Function):
    """Сумма кросс-энтропии; градиент по логитам считается сразу, по строке батча за раз.

    Обычная F.cross_entropy держит до обратного прохода fp32-копию логитов и softmax
    (4 × k × 248 тыс. чисел — гигабайты); здесь хранится один тензор градиента в типе логитов.
    """

    @staticmethod
    def forward(ctx, logits, target):
        grad = torch.empty_like(logits)
        total = torch.zeros((), dtype=torch.float32, device=logits.device)
        for i in range(logits.shape[0]):
            x = logits[i].to(torch.float32, copy=True)          # копия: дальше правим на месте
            t = target[i]
            valid = (t != -100).unsqueeze(-1)
            safe = t.clamp(min=0).unsqueeze(-1)
            lse = torch.logsumexp(x, -1, keepdim=True)
            total += ((lse - x.gather(-1, safe)) * valid).sum()
            x.sub_(lse).exp_()                                  # softmax на месте
            x.scatter_add_(-1, safe, -valid.to(x.dtype))        # − one-hot верного токена
            grad[i] = x.mul_(valid)
        ctx.save_for_backward(grad)
        return total

    @staticmethod
    def backward(ctx, g):
        (grad,) = ctx.saved_tensors
        return grad.mul_(g.to(grad.dtype)), None


def answer_loss(outputs, labels, num_items_in_batch=None):
    """Кросс-энтропия по токенам ответа; логиты — последние k позиций (см. AnswerCollator)."""
    logits = outputs.logits
    k = logits.shape[1]
    # логит позиции t предсказывает токен t+1; у последней позиции цели нет
    target = labels[:, labels.shape[1] - k + 1:].to(logits.device)
    target = torch.cat([target, target.new_full((target.shape[0], 1), -100)], dim=1)
    loss = _AnswerCE.apply(logits, target)
    n = num_items_in_batch if num_items_in_batch is not None else (target != -100).sum()
    if torch.is_tensor(n):
        n = n.to(loss.device)
    return loss / n


def train(args) -> None:
    from peft import LoraConfig, get_peft_model
    from transformers import AutoTokenizer, Trainer, TrainingArguments

    if args.smoke:                      # на CPU: только проверить, что всё работает
        args.batch, args.global_batch = 2, 2
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    if torch.cuda.is_available() and os.name == "nt":
        # Драйвер Windows при нехватке видеопамяти не падает, а молча уносит память в ОЗУ
        # (Shared GPU memory) — шаг замедляется в разы. С лимитом кэш PyTorch чистится сам.
        torch.cuda.set_per_process_memory_fraction(float(os.getenv("CUDA_MEM_FRACTION", "0.8")))
    src = base_dir()
    tok = AutoTokenizer.from_pretrained(src)
    data = Path(args.data)
    limit = 24 if args.smoke else None
    train_ds = encode_all(tok, data / "train.jsonl", args.max_len, limit)
    eval_ds = encode_all(tok, data / "check.jsonl", args.max_len, 8 if args.smoke else None)

    model = load_model(src, torch.bfloat16 if args.bf16 else torch.float32)
    if args.grad_ckpt:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()
    cfg = LoraConfig(r=args.rank, lora_alpha=args.alpha, lora_dropout=args.dropout,
                     target_modules=lora_targets(model), task_type="CAUSAL_LM")
    model = get_peft_model(model, cfg)
    if int(os.environ.get("RANK", "0")) == 0:
        model.print_trainable_parameters()

    world = int(os.environ.get("WORLD_SIZE", "1"))
    accum = max(1, args.global_batch // (args.batch * world))
    steps = math.ceil(len(train_ds) / (args.batch * accum * world)) * args.epochs
    kw = dict(
        output_dir=str(Path(args.out) / "trainer"), per_device_train_batch_size=args.batch,
        per_device_eval_batch_size=args.batch, gradient_accumulation_steps=accum,
        num_train_epochs=args.epochs, max_steps=2 if args.smoke else -1,
        learning_rate=args.lr, lr_scheduler_type="cosine", warmup_steps=max(1, int(0.03 * steps)),
        weight_decay=0.0, logging_steps=1 if args.smoke else 10,
        eval_strategy="no" if args.smoke else "epoch", report_to="none",
        save_strategy="no" if args.smoke else "epoch", save_only_model=True,   # адаптер после каждой эпохи
        fp16=args.fp16 and torch.cuda.is_available(), bf16=args.bf16, group_by_length=True, dataloader_num_workers=0 if os.name == "nt" else 2,
        ddp_find_unused_parameters=False, use_cpu=not torch.cuda.is_available(), seed=args.seed,
        remove_unused_columns=False)
    known = set(inspect.signature(TrainingArguments.__init__).parameters)
    if set(kw) - known:      # параметры меняются между версиями transformers
        log("TrainingArguments этой версии не знает:", sorted(set(kw) - known))
    targs = TrainingArguments(**{k: v for k, v in kw.items() if k in known})
    log(f"batch {args.batch} × accum {accum} × gpus {world}; шагов ~{steps:.0f}; epochs {args.epochs}; "
        f"lr {args.lr}; fp16 {kw['fp16']}")
    trainer = Trainer(model=model, args=targs, train_dataset=train_ds, eval_dataset=eval_ds,
                      data_collator=AnswerCollator(tok), compute_loss_func=answer_loss)
    t0 = time.time()
    trainer.train()
    log(f"обучение: {(time.time() - t0) / 60:.1f} мин")
    if trainer.is_world_process_zero():
        out = Path(args.out)
        model.save_pretrained(out / "adapter")
        tok.save_pretrained(out / "adapter")
        (out / "train_log.json").write_text(json.dumps(trainer.state.log_history, indent=1), encoding="utf-8")
        sample(model.merge_and_unload() if args.smoke else model, tok, data / "check.jsonl",
               n=2 if args.smoke else 6)


@torch.no_grad()
def sample(model, tok, path: Path, n: int) -> None:
    """Глазами проверить ответы на нескольких записях check."""
    model.eval()
    dev = next(model.parameters()).device
    for ex in load_jsonl(path)[:n]:
        prompt = tok.apply_chat_template([ex["messages"][0]], tokenize=False, add_generation_prompt=True,
                                         enable_thinking=False)
        ids = tok(prompt, return_tensors="pt", add_special_tokens=False).to(dev)
        out = model.generate(**ids, max_new_tokens=200, do_sample=False)
        new = out[0, ids["input_ids"].shape[1]:]
        text = tok.decode(new, skip_special_tokens=False).replace("<|im_end|>", "").strip()
        log(f"--- {ex.get('id')} [{ex.get('language')}] новых токенов: {len(new)}\n{text}\n"
            f"--- эталон:\n{ex['messages'][1]['content']}")


# ---------- экспорт ----------

def export(args) -> None:
    from peft import PeftModel
    from safetensors import safe_open
    from safetensors.torch import load_file, save_file

    src, out = base_dir(), Path(args.out)
    merged_dir = Path(args.merged_dir) if args.merged_dir else out / "merged"
    shutil.rmtree(merged_dir, ignore_errors=True)
    merged_dir.mkdir(parents=True)
    for f in src.iterdir():                 # конфиг, токенизатор, шаблон, индекс весов
        if f.is_file() and f.suffix != ".safetensors":
            shutil.copy2(f, merged_dir / f.name)

    files = sorted(src.glob("*.safetensors"))
    file_of: dict[str, Path] = {}
    for f in files:
        with safe_open(f, "pt") as h:
            for k in h.keys():
                file_of[k] = f

    adapter = Path(args.adapter) if args.adapter else out / "adapter"
    log("адаптер:", adapter)
    model = PeftModel.from_pretrained(load_model(src), adapter)
    # слои с LoRA берём из самой модели: в adapter_config peft сокращает список до суффиксов
    lora = {n: m for n, m in model.named_modules() if hasattr(m, "lora_A") and len(m.lora_A)}
    if not lora:
        raise SystemExit("в адаптере нет слоёв LoRA")

    # хвост «layers.N.....weight» → имя тензора в файле; проверка: базовый вес совпадает с файлом
    tails, bad = {}, 0
    for n, m in lora.items():
        tail = n[n.index("layers."):] + ".weight"
        cands = [k for k in file_of if k.endswith(tail) and not SKIP.search(k)]
        if len(cands) != 1:
            raise SystemExit(f"не нашёл однозначный тензор для {n}: {cands}")
        tails[tail] = cands[0]
        with safe_open(file_of[cands[0]], "pt") as h:
            if not torch.equal(m.base_layer.weight.float(), h.get_tensor(cands[0]).float()):
                bad += 1
    if bad:
        raise SystemExit(f"{bad} базовых весов не совпадают с файлом: соответствие имён неверное")
    log(f"LoRA в {len(lora)} слоях, все совпали с исходными тензорами по имени и значениям")

    model = model.merge_and_unload()
    sd = model.state_dict()
    by_file: dict[Path, list[tuple[str, str]]] = {}
    for tail, fk in tails.items():
        mks = [k for k in sd if k.endswith(tail) and not SKIP.search(k)]
        if len(mks) != 1:
            raise SystemExit(f"после слияния не нашёл однозначный вес для {tail}: {mks}")
        by_file.setdefault(file_of[fk], []).append((mks[0], fk))
    changed = 0
    for f in files:
        tensors = load_file(f)
        for mk, fk in by_file.get(f, []):
            assert tensors[fk].shape == sd[mk].shape, (fk, tensors[fk].shape, sd[mk].shape)
            tensors[fk] = sd[mk].to(torch.float32).contiguous()   # fp32: дельта LoRA не теряется в bf16
            changed += 1
        save_file(tensors, merged_dir / f.name, metadata={"format": "pt"})
    log(f"влито LoRA в {changed} тензоров; остальные скопированы без изменений → {merged_dir}")
    del model, sd

    gguf = out / f"model-{args.outtype}.gguf"
    convert(merged_dir, gguf, args.outtype, Path(args.llama_dir))
    check_gguf(gguf)


def convert(merged: Path, gguf: Path, outtype: str, llama_dir: Path) -> None:
    if not (llama_dir / "convert_hf_to_gguf.py").exists():
        subprocess.run(["git", "clone", "--depth", "1", "--branch", LLAMA_TAG,
                        "https://github.com/ggml-org/llama.cpp", str(llama_dir)], check=True)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-deps", str(llama_dir / "gguf-py")],
                   check=True)
    t0 = time.time()
    subprocess.run([sys.executable, str(llama_dir / "convert_hf_to_gguf.py"), str(merged),
                    "--outfile", str(gguf), "--outtype", outtype], check=True)
    log(f"GGUF: {gguf} ({gguf.stat().st_size / 2**20:.0f} МБ, {time.time() - t0:.0f} с)")


def check_gguf(path: Path) -> None:
    from gguf import GGUFReader
    r = GGUFReader(str(path))
    names = [t.name for t in r.tensors]
    nextn = [n for n in names if "nextn" in n]
    log(f"тензоров {len(names)} (в базовом GGUF жюри 299), MTP-тензоров nextn: {len(nextn)}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["train", "export"])
    ap.add_argument("--data", default="build/data")
    ap.add_argument("--out", default="out")
    ap.add_argument("--epochs", type=float, default=3)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--rank", type=int, default=64)
    ap.add_argument("--alpha", type=int, default=128)
    ap.add_argument("--dropout", type=float, default=0.05)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--global-batch", type=int, default=32)
    ap.add_argument("--max-len", type=int, default=768)
    ap.add_argument("--fp16", action="store_true", help="смешанная точность (T4 не умеет bf16)")
    ap.add_argument("--bf16", action="store_true", help="веса в bf16 (RTX 30xx и новее; не T4)")
    ap.add_argument("--grad-ckpt", action="store_true")
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--smoke", action="store_true", help="2 шага на 24 примерах: проверить конвейер")
    ap.add_argument("--outtype", default="f16")
    ap.add_argument("--llama-dir", default="/tmp/llama.cpp")
    ap.add_argument("--adapter", help="папка адаптера для export (по умолчанию out/adapter; можно out/trainer/checkpoint-N)")
    ap.add_argument("--merged-dir", help="куда записать слитый чекпойнт (по умолчанию out/merged)")
    args = ap.parse_args()
    (train if args.cmd == "train" else export)(args)


if __name__ == "__main__":
    main()
