"""Run at docker build time (needs internet): bakes the weights into the image so nothing downloads at runtime."""
import os
from huggingface_hub import snapshot_download

snapshot_download(
    repo_id=os.environ.get("MODEL_ID", "Qwen/Qwen3-4B-Instruct-2507"),
    revision=os.environ.get("MODEL_REVISION") or None,
    local_dir=os.environ.get("MODEL_DIR", "/app/model"),
    allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model", "tokenizer*", "merges.txt", "vocab.json"],
)
print("model downloaded")
