# syntax=docker/dockerfile:1
FROM python:3.12-slim AS translation

ADD --checksum=sha256:ebd51b7189b13eccb9238a5777de1d343008c4c05284a8b89610242364433953 https://argos-net.com/v1/translate-vi_en-1_9.argosmodel /tmp/vi-en.zip
RUN python -m zipfile -e /tmp/vi-en.zip /models && chmod -R a+rX /models

FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/tmp/huggingface \
    HF_HUB_DISABLE_TELEMETRY=1 \
    ROBERTA_MODEL_DIR=/app/roberta_run \
    VI_EN_MODEL_DIR=/app/translate-vi_en-1_9 \
    OMP_NUM_THREADS=1 \
    MKL_NUM_THREADS=1

WORKDIR /app
COPY requirements.txt .
RUN python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.9.1 \
    && python -m pip install -r requirements.txt \
    && python -m pip check

ARG CHECKPOINT_URL=https://huggingface.co/Hieu29/sentiment-game-review-checkpoints/resolve/d6a3a9723449263153c8cf27682a86aa43c12728
ADD --chmod=0444 ${CHECKPOINT_URL}/roberta_run/config.json roberta_run/config.json
ADD --chmod=0444 ${CHECKPOINT_URL}/roberta_run/tokenizer.json roberta_run/tokenizer.json
ADD --chmod=0444 ${CHECKPOINT_URL}/roberta_run/tokenizer_config.json roberta_run/tokenizer_config.json
ADD --chmod=0444 --checksum=sha256:3ab2ed2aa0818ac84618af7bc66d2175a418e409c3292b809477828d340b1aa3 ${CHECKPOINT_URL}/roberta_run/model.safetensors roberta_run/model.safetensors
ADD --chmod=0444 ${CHECKPOINT_URL}/lstm_run/config.json lstm_run/config.json
ADD --chmod=0444 --checksum=sha256:ad5860572f529eb27c6ff26f773d97dfd33a73652d7d8606eed6bddfdb376bf0 ${CHECKPOINT_URL}/lstm_run/tokenizer.pkl lstm_run/tokenizer.pkl
ADD --chmod=0444 --checksum=sha256:a26bd59f02d6641525ee986e6f9a6ae32960d4a807e1ccc7fea69d989bdac4ec ${CHECKPOINT_URL}/lstm_run/model.pt lstm_run/model.pt
ADD --chmod=0444 ${CHECKPOINT_URL}/xgboost/config.json xgboost/config.json
ADD --chmod=0444 --checksum=sha256:4229edd5ed5a0b9acd87337c4fd192cacf7b682109e952f33061251022a8eb2d ${CHECKPOINT_URL}/xgboost/xgboost_model.json xgboost/xgboost_model.json
RUN chmod 0755 roberta_run lstm_run xgboost

COPY --from=translation /models/translate-vi_en-1_9/ translate-vi_en-1_9/
COPY app.py lstm_model.py predictors.py translation.py vietnamese.py backend/
COPY web/ backend/web/
USER 10001:10001
EXPOSE 8080
CMD ["sh", "-c", "exec python -m uvicorn backend.app:app --host 0.0.0.0 --port \"${PORT:-8080}\" --workers 1 --limit-concurrency 128 --timeout-keep-alive 2"]
