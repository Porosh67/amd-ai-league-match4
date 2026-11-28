# AMD AI League Match 4: use the mandated ROCm/PyTorch base image.
ARG BASE=rocm/pytorch:rocm10.0_ubuntu26.04_py3.14_pytorch_release_2.13.0
FROM ${BASE}

WORKDIR /app

# The mandated base includes ROCm PyTorch; install only the additional HF packages.
RUN pip install --no-cache-dir transformers accelerate huggingface_hub safetensors

ARG MODEL_ID=Qwen/Qwen3-4B-Instruct-2507
ENV MODEL_ID=${MODEL_ID} \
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
