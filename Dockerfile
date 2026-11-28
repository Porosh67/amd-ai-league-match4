# Local full-image build reference. GitHub Actions uses scripts/publish_image.py to
# append the same app/model payload to this remote base without pulling its large layers.
ARG BASE=rocm/pytorch@sha256:3174cb7061d94c427da96c0edef4adea28046fa3f3b2ff3948dc4e995665ff8c
FROM ${BASE}

WORKDIR /app
RUN pip install --no-cache-dir transformers accelerate huggingface_hub safetensors

ARG MODEL_ID=Qwen/Qwen3-4B-Instruct-2507
ARG MODEL_REVISION=cdbee75f17c01a7cc42f958dc650907174af0554
ENV MODEL_ID=${MODEL_ID} \
    MODEL_REVISION=${MODEL_REVISION} \
    MODEL_DIR=/models \
    PYTHONUNBUFFERED=1 \
    AGENT_DEADLINE=24 \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1

RUN mkdir -p /models
COPY download_model.py /app/download_model.py
RUN python3 /app/download_model.py
COPY app.py llm.py /app/
ENTRYPOINT ["python3", "/app/app.py"]
