# Replace BASE with the ROCm PyTorch image the League mandates (see the Match 3 starter kit container rules).
ARG BASE=rocm/pytorch:latest
FROM ${BASE}
WORKDIR /app
# torch already ships in the base image; do NOT reinstall it.
RUN pip install --no-cache-dir transformers accelerate huggingface_hub safetensors
ARG MODEL_ID=Qwen/Qwen3-4B-Instruct-2507
ENV MODEL_ID=${MODEL_ID} MODEL_DIR=/app/model
COPY download_model.py /app/download_model.py
RUN python3 /app/download_model.py            # weights baked into the image (internet needed only at build)
COPY app.py llm.py /app/
ENV PYTHONUNBUFFERED=1 AGENT_DEADLINE=24 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
ENTRYPOINT ["python3", "/app/app.py"]
