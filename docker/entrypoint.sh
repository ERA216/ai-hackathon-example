#!/usr/bin/env bash
# Запускает llama-server с моделью и HTTP-сервис репетитора на порту 8000.
set -euo pipefail

if [ ! -f "${MODEL_PATH}" ]; then
  if [ -n "${BASE_MODEL_PATH:-}" ] && [ -f "${BASE_MODEL_PATH}" ]; then
    echo "Нет ${MODEL_PATH} — запускаю базовую модель без дообучения (${BASE_MODEL_PATH})" >&2
    MODEL_PATH="${BASE_MODEL_PATH}"
    export PROMPT_MODE=base FEWSHOT_MODE=nearest   # промпт дообученной модели базовой не подходит
    # базовой модели её родная MTP-голова даёт +16% к генерации; дообученной — замедляет (см. README)
    LLAMA_ARGS="${LLAMA_ARGS:---spec-type draft-mtp --spec-draft-n-max 1}"
  else
    echo "Нет модели ${MODEL_PATH}: положите GGUF-файл в models/model.gguf (см. README)" >&2
    exit 1
  fi
fi

LLAMA_BIN="${LLAMA_BIN:-/app/llama-server}"
command -v "${LLAMA_BIN}" >/dev/null 2>&1 || LLAMA_BIN="$(command -v llama-server)"

# LLAMA_ARGS — доп. флаги llama-server. Для дообученной модели по умолчанию пусто: MTP-голова
# осталась от базовой модели, её черновики часто отвергаются, и генерация медленнее (замер в README).
# --cache-ram 0: без кэша промптов в RAM. По умолчанию llama-server копит его до 8 ГБ, и у гибридной
# Qwen3.5 (рекуррентные слои) каждая запись добавляет ~40 МБ: за 100 запросов 1,0 → 5,0 ГБ, на 500
# записях контейнер упёрся бы в лимит 8 ГБ. Задачи не повторяются, так что кэш и не ускорял.
# shellcheck disable=SC2086
"${LLAMA_BIN}" -m "${MODEL_PATH}" --host 127.0.0.1 --port 8081 \
  -t "${LLAMA_THREADS}" -c 4096 --cache-ram 0 --log-disable ${LLAMA_ARGS:-} &

# ждём, пока модель загрузится (лимит по ТЗ — 60 секунд)
for _ in $(seq 1 60); do
  curl -sf http://127.0.0.1:8081/health >/dev/null && break
  sleep 1
done

exec python3 -m uvicorn app.server:app --host 0.0.0.0 --port 8000
