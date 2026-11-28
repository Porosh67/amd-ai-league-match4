#!/usr/bin/env python3
"""Build a Docker-compatible AMD ROCm image without downloading the 19 GB base locally.

The official ROCm/PyTorch base remains the first set of remote image layers. We create
only the agent/dependency and Qwen model layers on the GitHub runner, then use `crane
append` to attach those layers to the remote base and publish the resulting image.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import textwrap
from pathlib import Path

BASE_IMAGE = (
    "rocm/pytorch@sha256:3174cb7061d94c427da96c0edef4adea28046fa3f3b2ff3948dc4e995665ff8c"
)
MODEL_ID_DEFAULT = "Qwen/Qwen3-4B-Instruct-2507"
MODEL_REVISION_DEFAULT = "cdbee75f17c01a7cc42f958dc650907174af0554"
REQUIRED_MODEL_FILES = (
    "config.json",
    "generation_config.json",
    "LICENSE",
    "model.safetensors.index.json",
    "tokenizer.json",
    "tokenizer_config.json",
)
MODEL_PATTERNS = [
    "*.json",
    "LICENSE",
    "*.safetensors",
    "*.txt",
    "*.model",
    "tokenizer*",
    "merges.txt",
    "vocab.json",
]


def run(command: list[str], *, env: dict[str, str] | None = None, cwd: Path | None = None) -> str:
    print("+", " ".join(command), flush=True)
    result = subprocess.run(
        command,
        cwd=str(cwd) if cwd else None,
        env=env,
        text=True,
        stdout=subprocess.PIPE,
        stderr=None,
        check=True,
    )
    return result.stdout.strip()


def require_tool(name: str) -> None:
    if shutil.which(name) is None:
        raise RuntimeError(f"Required command not found on PATH: {name}")


def python_bin(venv: Path) -> Path:
    return venv / "bin" / "python"


def prepare_runtime_packages(work: Path) -> Path:
    """Resolve HF runtime packages while treating the ROCm base's torch as preinstalled."""
    venv = work / "resolver-venv"
    run([sys.executable, "-m", "venv", str(venv)])
    py = python_bin(venv)
    purelib = Path(
        run([str(py), "-c", "import sysconfig; print(sysconfig.get_paths()['purelib'])"])
    )

    # A metadata-only resolver shim prevents pip from selecting/downloading PyPI's
    # CPU/CUDA torch wheel. The final image inherits the actual ROCm torch from BASE_IMAGE.
    torch_dist = purelib / "torch-2.13.0.dist-info"
    torch_dist.mkdir(parents=True, exist_ok=True)
    (torch_dist / "METADATA").write_text(
        "Metadata-Version: 2.1\nName: torch\nVersion: 2.13.0\n\n",
        encoding="utf-8",
    )
    (torch_dist / "top_level.txt").write_text("torch\n", encoding="utf-8")

    report = work / "pip-resolution.json"
    requested = ["transformers", "accelerate", "huggingface_hub", "safetensors"]
    run(
        [
            str(py), "-m", "pip", "install",
            "--dry-run", "--report", str(report),
            "--only-binary=:all:",
            *requested,
        ],
        env={**os.environ, "PIP_DISABLE_PIP_VERSION_CHECK": "1", "PIP_NO_CACHE_DIR": "1"},
    )
    plan = json.loads(report.read_text(encoding="utf-8")).get("install", [])
    packages: dict[str, str] = {}
    for item in plan:
        metadata = item.get("metadata") or {}
        name, version = metadata.get("name"), metadata.get("version")
        if name and version:
            packages[name.lower().replace("_", "-")] = version

    if not all(name.replace("_", "-") in packages for name in requested):
        missing = [name for name in requested if name.replace("_", "-") not in packages]
        raise RuntimeError(f"pip did not resolve requested runtime packages: {missing}")
    if "torch" in packages:
        raise RuntimeError(
            "pip attempted to install a separate torch wheel. Refusing to package a non-ROCm torch; "
            "check the ROCm base image's torch version and resolver shim."
        )

    target = work / "runtime-site-packages"
    target.mkdir()
    specs = [f"{name}=={version}" for name, version in sorted(packages.items())]
    run(
        [
            str(py), "-m", "pip", "install",
            "--no-deps", "--only-binary=:all:",
            "--target", str(target),
            *specs,
        ],
        env={**os.environ, "PIP_DISABLE_PIP_VERSION_CHECK": "1", "PIP_NO_CACHE_DIR": "1"},
    )

    if (target / "torch").exists() or any(target.glob("torch-*.dist-info")):
        raise RuntimeError("Unexpected torch files found in the extra dependency layer")

    print(f"Resolved {len(packages)} packages, excluding torch from the new layer.", flush=True)
    return target


def create_application_layer(work: Path, target: Path, repo: Path) -> Path:
    stage = work / "app-layer-root"
    (stage / "app").mkdir(parents=True)
    (stage / "opt" / "amd-match4" / "site-packages").parent.mkdir(parents=True)

    for filename in ("app.py", "llm.py"):
        source = repo / filename
        if not source.is_file():
            raise RuntimeError(f"Missing project file: {source}")
        shutil.copy2(source, stage / "app" / filename)

    shutil.copytree(target, stage / "opt" / "amd-match4" / "site-packages")
    entrypoint = stage / "app" / "entrypoint.sh"
    entrypoint.write_text(
        "#!/bin/sh\n"
        "set -eu\n"
        "export PYTHONPATH=\"/opt/amd-match4/site-packages${PYTHONPATH:+:$PYTHONPATH}\"\n"
        "export MODEL_DIR=/models\n"
        "exec python3 /app/app.py \"$@\"\n",
        encoding="utf-8",
    )
    entrypoint.chmod(0o755)

    tar_path = work / "application-layer.tar"
    with tarfile.open(tar_path, "w") as archive:
        archive.add(stage / "app", arcname="app", recursive=True)
        archive.add(stage / "opt", arcname="opt", recursive=True)
    print(f"Application/dependency layer ready: {tar_path.stat().st_size / (1024**3):.2f} GiB", flush=True)
    return tar_path


def download_model(work: Path, target: Path, model_id: str, revision: str) -> Path:
    model_dir = work / "models"
    model_dir.mkdir()
    # Import the same huggingface_hub version that will be included in the image layer.
    sys.path.insert(0, str(target))
    try:
        from huggingface_hub import snapshot_download
    except Exception as exc:  # pragma: no cover - network runner only
        raise RuntimeError(f"Could not import huggingface_hub from resolved layer: {exc}") from exc

    # Keep all Hugging Face cache paths inside the temporary workspace and disable
    # Xet's optional download chunk cache so the 8 GB weights are not duplicated.
    os.environ["HF_HOME"] = str(work / ".hf-home")
    os.environ["HF_XET_CACHE"] = str(work / ".hf-xet-cache")
    os.environ["HF_XET_CHUNK_CACHE_SIZE_BYTES"] = "0"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"

    print(f"Downloading {model_id}@{revision} into the image's /models directory...", flush=True)
    snapshot_download(
        repo_id=model_id,
        revision=revision,
        local_dir=str(model_dir),
        allow_patterns=MODEL_PATTERNS,
    )

    # No download cache belongs in the final container layer.
    shutil.rmtree(model_dir / ".cache", ignore_errors=True)
    shutil.rmtree(work / ".hf-home", ignore_errors=True)
    shutil.rmtree(work / ".hf-xet-cache", ignore_errors=True)
    for filename in REQUIRED_MODEL_FILES:
        if not (model_dir / filename).is_file():
            raise RuntimeError(f"Model download is incomplete; missing /models/{filename}")
    shards = sorted(model_dir.glob("*.safetensors"))
    if not shards:
        raise RuntimeError("No safetensors weight shards were downloaded")
    size = sum(p.stat().st_size for p in model_dir.rglob("*") if p.is_file())
    print(
        f"Model ready: {len(shards)} safetensors shard(s), {size / (1024**3):.2f} GiB",
        flush=True,
    )
    return model_dir


def append_model_layer(model_dir: Path, work: Path, image: str) -> None:
    # Process substitution streams tar directly to crane; it avoids creating an extra
    # 8 GB tarball on the 14 GB hosted runner disk.
    script = textwrap.dedent(
        """\
        set -euo pipefail
        crane append \\
          --platform=linux/amd64 \\
          --base "$IMAGE" \\
          --new_layer <(tar -C "$WORK" -cf - models) \\
          --new_tag "$IMAGE"
        """
    )
    env = {
        **os.environ,
        "IMAGE": image,
        "WORK": str(work),
    }
    run(["bash", "-euo", "pipefail", "-c", script], env=env)


def publish(base: str, image: str, app_layer: Path, work: Path, model_dir: Path) -> None:
    run(
        [
            "crane", "append",
            "--platform=linux/amd64",
            "--base", base,
            "--new_layer", str(app_layer),
            "--new_tag", image,
        ]
    )
    append_model_layer(model_dir, work, image)

    model_id = os.getenv("HF_MODEL_ID", MODEL_ID_DEFAULT)
    run(
        [
            "crane", "mutate", image,
            "--platform=linux/amd64",
            "--entrypoint=/app/entrypoint.sh",
            "--workdir=/app",
            "--env", f"MODEL_ID={model_id}",
            "--env", f"MODEL_REVISION={os.getenv('HF_MODEL_REVISION', MODEL_REVISION_DEFAULT)}",
            "--env", "MODEL_DIR=/models",
            "--env", "PYTHONPATH=/opt/amd-match4/site-packages",
            "--env", "PYTHONUNBUFFERED=1",
            "--env", "AGENT_DEADLINE=24",
            "--env", "HF_HUB_OFFLINE=1",
            "--env", "TRANSFORMERS_OFFLINE=1",
            "--tag", image,
        ]
    )
    run(["crane", "tag", image, "latest"])

    # Verify the published image configuration before reporting success.
    config = json.loads(run(["crane", "config", image]))
    cfg = config.get("config") or {}
    env_entries = cfg.get("Env") or []
    expected = {
        f"MODEL_ID={model_id}",
        f"MODEL_REVISION={os.getenv('HF_MODEL_REVISION', MODEL_REVISION_DEFAULT)}",
        "MODEL_DIR=/models",
        "PYTHONPATH=/opt/amd-match4/site-packages",
        "HF_HUB_OFFLINE=1",
        "TRANSFORMERS_OFFLINE=1",
    }
    if cfg.get("Entrypoint") != ["/app/entrypoint.sh"]:
        raise RuntimeError(f"Unexpected image entrypoint: {cfg.get('Entrypoint')}")
    if not expected.issubset(set(env_entries)):
        raise RuntimeError("Final image is missing one or more required runtime environment variables")


def main() -> None:
    require_tool("crane")
    require_tool("bash")
    require_tool("tar")

    username = os.getenv("DOCKERHUB_USERNAME", "").strip().lower()
    if not re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,127}", username):
        raise RuntimeError(
            "Set the GitHub Actions variable DOCKERHUB_USERNAME to your lowercase Docker Hub username."
        )

    model_id = os.getenv("HF_MODEL_ID", MODEL_ID_DEFAULT)
    revision = os.getenv("HF_MODEL_REVISION", MODEL_REVISION_DEFAULT)
    image = f"docker.io/{username}/amd-ai-league:m4-v1"

    print(f"Base:  {BASE_IMAGE}", flush=True)
    print(f"Image: {image}", flush=True)
    print("The official ROCm base is kept remote; the runner will not docker-pull its 19 GB layers.", flush=True)

    repo = Path.cwd()
    with tempfile.TemporaryDirectory(prefix="amd-match4-build-") as temporary:
        work = Path(temporary)
        target = prepare_runtime_packages(work)
        app_layer = create_application_layer(work, target, repo)
        model_dir = download_model(work, target, model_id, revision)
        publish(BASE_IMAGE, image, app_layer, work, model_dir)

    print("\nPUBLISHED SUCCESSFULLY", flush=True)
    print(f"  {image}", flush=True)
    print(f"  docker.io/{username}/amd-ai-league:latest", flush=True)


if __name__ == "__main__":
    try:
        main()
    except subprocess.CalledProcessError as exc:
        print(f"\nBUILD/PUBLISH COMMAND FAILED (exit {exc.returncode}): {exc.cmd}", file=sys.stderr)
        sys.exit(exc.returncode or 1)
    except Exception as exc:
        print(f"\nBUILD/PUBLISH FAILED: {exc}", file=sys.stderr)
        sys.exit(1)
