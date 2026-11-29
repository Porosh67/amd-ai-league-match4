FROM rocm/pytorch:rocm10.0_ubuntu26.04_py3.14_pytorch_release_2.13.0
WORKDIR /app
ENV PYTHONUNBUFFERED=1 MODEL_DIR=/models OUTPUT_DIR=/app/output AGENT_LLM_SOCK=/tmp/agent_llm.sock
COPY requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r /app/requirements.txt && \
    python3 -c "from huggingface_hub import snapshot_download; snapshot_download(repo_id='Qwen/Qwen3-4B-Instruct-2507', local_dir='/models', allow_patterns=['*.json','*.safetensors','*.txt','*.model','*.jinja','tokenizer*','merges.txt','vocab.json'])"
ENV HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
COPY agent/ /app/
COPY entrypoint.sh /app/entrypoint.sh
RUN chmod +x /app/app.py /app/server.py /app/entrypoint.sh && mkdir -p /app/input /app/output
CMD ["/app/entrypoint.sh"]
