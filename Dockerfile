# Образ решения команды. Базовый образ организатора уже содержит llama.cpp (CPU),
# Python с зависимостями сервиса и базовую модель Qwen3.5-0.8B (/opt/models/base.gguf).
# Сборка базового образа — base/Dockerfile.
ARG BASE_IMAGE=ghcr.io/pavlentiyys/ai-hackathon-base:latest

# Этап 1: словарь модели урезается под язык репетитора (docker/vocab_trim.py): из 248 тыс. токенов
# остаются кириллица, греческий, цифры, знаки и нужная латиница — генерация на ~35% быстрее, а модель
# не может вставить в ответ иероглиф. Веса из релиза не меняются, только выбираются строки эмбеддингов.
# numpy и gguf нужны только на этом этапе и в итоговый образ не попадают.
FROM ${BASE_IMAGE} AS vocab
RUN pip3 install --no-cache-dir --break-system-packages gguf==0.19.0
WORKDIR /w
COPY docker/vocab_trim.py docker/vocab_keep.txt ./
COPY models/ models/
RUN if [ -f models/model.gguf ]; then \
        python3 vocab_trim.py models/model.gguf trimmed.gguf --keep vocab_keep.txt \
        && mv trimmed.gguf models/model.gguf; \
    fi

# Этап 2: образ решения
FROM ${BASE_IMAGE}

WORKDIR /srv/tutor
COPY requirements.txt .
RUN pip3 install --no-cache-dir --break-system-packages -r requirements.txt

COPY app/ app/
COPY prompts/ prompts/
COPY data/train.csv data/synth.csv data/
COPY --from=vocab /w/models/ models/
COPY docker/entrypoint.sh /entrypoint.sh
RUN chmod +x /entrypoint.sh

ENV TUTOR_BACKEND=llamacpp \
    MODEL_PATH=/srv/tutor/models/model.gguf \
    LLAMA_URL=http://127.0.0.1:8081 \
    LLAMA_THREADS=4 \
    LLAMA_ARGS="" \
    PROMPT_MODE=ft \
    UNKNOWN_TOPIC=template

EXPOSE 8000
ENTRYPOINT ["/entrypoint.sh"]
