#!/usr/bin/env python3
"""Publish the Match 4 image from GitHub Actions WITHOUT pulling the ~19 GB ROCm base onto the runner.

It mirrors the repository's Dockerfile: same base image (read from the Dockerfile), same ENV, same CMD,
same /app layout (agent/* plus entrypoint.sh), the pip packages from requirements.txt in an extra layer
(torch stays the base image's ROCm torch) and the Qwen model baked into /models. The new layers are attached
to the remote base with `crane append`, so nothing big is downloaded or stored on the runner twice.
"""
from __future__ import annotations

import io
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tarfile
import tempfile
import textwrap
from pathlib import Path

SITE_PACKAGES = "/opt/amd-match4/site-packages"
MODEL_ID_DEFAULT = "Qwen/Qwen3-4B-Instruct-2507"
MODEL_REVISION_DEFAULT = "cdbee75f17c01a7cc42f958dc650907174af0554"
REQUIRED_MODEL_FILES = ("config.json", "generation_config.json", "model.safetensors.index.json",
                        "tokenizer.json", "tokenizer_config.json")
MODEL_PATTERNS = ["*.json", "LICENSE", "*.safetensors", "*.txt", "*.model", "*.jinja", "tokenizer*",
                  "merges.txt", "vocab.json"]
EXECUTABLE = {"app.py", "server.py", "entrypoint.sh"}  # the Dockerfile runs chmod +x on these


def run(command: list[str], *, env: dict[str, str] | None = None, cwd: Path | None = None) -> str:
    print("+", " ".join(command), flush=True)
    result = subprocess.run(command, cwd=str(cwd) if cwd else None, env=env, text=True,
                            stdout=subprocess.PIPE, stderr=None, check=True)
    return result.stdout.strip()


def require_tool(name: str) -> None:
    if shutil.which(name) is None:
        raise RuntimeError(f"Required command not found on PATH: {name}")


# ----------------------------------------------------------------------------- Dockerfile mirror
def parse_dockerfile(path: Path) -> dict:
    """Read FROM / WORKDIR / ENV / CMD from the repository Dockerfile so the image cannot drift from it."""
    text = path.read_text(encoding="utf-8").replace("\r\n", "\n")
    lines, buf = [], ""
    for raw in text.split("\n"):
        if raw.rstrip().endswith("\\"):
            buf += raw.rstrip()[:-1] + " "
            continue
        lines.append((buf + raw).strip())
        buf = ""
    base, workdir, cmd, env = None, "/app", None, {}
    for line in lines:
        if not line or line.startswith("#"):
            continue
        word, _, rest = line.partition(" ")
        word = word.upper()
        if word == "FROM" and base is None:
            parts = [p for p in rest.split() if not p.startswith("--")]
            base = parts[0]
        elif word == "WORKDIR":
            workdir = rest.strip()
        elif word == "ENV":
            for token in shlex.split(rest):
                if "=" in token:
                    k, _, v = token.partition("=")
                    if "$" not in v:
                        env[k] = v
        elif word == "CMD":
            cmd = json.loads(rest)
    if not base or not cmd:
        raise RuntimeError("Dockerfile must contain a FROM line and a JSON-form CMD")
    return {"base": base, "workdir": workdir, "env": env, "cmd": cmd}


def read_requirements(path: Path) -> list[str]:
    reqs = [l.strip() for l in path.read_text(encoding="utf-8").splitlines()
            if l.strip() and not l.strip().startswith("#")]
    if not reqs:
        raise RuntimeError("requirements.txt is empty")
    return reqs


def req_name(spec: str) -> str:
    m = re.match(r"[A-Za-z0-9][A-Za-z0-9._-]*", spec)
    if not m:
        raise RuntimeError(f"Cannot parse requirement: {spec!r}")
    return m.group().lower().replace("_", "-")


def torch_version_from_base(base: str) -> str:
    m = re.search(r"release_(\d+\.\d+\.\d+)", base)
    return m.group(1) if m else "2.13.0"


# ----------------------------------------------------------------------------- python packages layer
def python_bin(venv: Path) -> Path:
    return venv / "bin" / "python"


def prepare_runtime_packages(work: Path, requirements: list[str], torch_version: str) -> Path:
    """Resolve the HF runtime packages while treating the ROCm base's torch as already installed."""
    venv = work / "resolver-venv"
    run([sys.executable, "-m", "venv", str(venv)])
    py = python_bin(venv)
    purelib = Path(run([str(py), "-c", "import sysconfig; print(sysconfig.get_paths()['purelib'])"]))

    # Metadata-only shim: stops pip from picking a CPU/CUDA torch wheel. The image inherits the real ROCm torch.
    torch_dist = purelib / f"torch-{torch_version}.dist-info"
    torch_dist.mkdir(parents=True, exist_ok=True)
    (torch_dist / "METADATA").write_text(f"Metadata-Version: 2.1\nName: torch\nVersion: {torch_version}\n\n",
                                         encoding="utf-8")
    (torch_dist / "top_level.txt").write_text("torch\n", encoding="utf-8")

    requested = list(requirements)
    if "safetensors" not in {req_name(r) for r in requested}:
        requested.append("safetensors")
    report = work / "pip-resolution.json"
    pip_env = {**os.environ, "PIP_DISABLE_PIP_VERSION_CHECK": "1", "PIP_NO_CACHE_DIR": "1"}
    run([str(py), "-m", "pip", "install", "--dry-run", "--report", str(report), "--only-binary=:all:", *requested],
        env=pip_env)
    plan = json.loads(report.read_text(encoding="utf-8")).get("install", [])
    packages: dict[str, str] = {}
    for item in plan:
        md = item.get("metadata") or {}
        if md.get("name") and md.get("version"):
            packages[md["name"].lower().replace("_", "-")] = md["version"]

    missing = [r for r in requested if req_name(r) not in packages]
    if missing:
        raise RuntimeError(f"pip did not resolve requested runtime packages: {missing}")
    if "torch" in packages:
        raise RuntimeError("pip attempted to install a separate torch wheel; refusing to package a non-ROCm torch.")

    target = work / "runtime-site-packages"
    target.mkdir()
    specs = [f"{n}=={v}" for n, v in sorted(packages.items())]
    run([str(py), "-m", "pip", "install", "--no-deps", "--only-binary=:all:", "--target", str(target), *specs],
        env=pip_env)
    if (target / "torch").exists() or any(target.glob("torch-*.dist-info")):
        raise RuntimeError("Unexpected torch files found in the extra dependency layer")
    print(f"Resolved {len(packages)} packages, excluding torch from the new layer.", flush=True)
    return target


# ----------------------------------------------------------------------------- application layer
def _root(info: tarfile.TarInfo) -> tarfile.TarInfo:
    info.uid = info.gid = 0
    info.uname = info.gname = "root"
    return info


def _add_bytes(archive: tarfile.TarFile, arcname: str, data: bytes, mode: int) -> None:
    info = tarfile.TarInfo(arcname)
    info.size, info.mode = len(data), mode
    archive.addfile(_root(info), io.BytesIO(data))


def _add_dir(archive: tarfile.TarFile, arcname: str, mode: int = 0o755) -> None:
    info = tarfile.TarInfo(arcname)
    info.type, info.mode = tarfile.DIRTYPE, mode
    archive.addfile(_root(info))


def create_application_layer(work: Path, target: Path, repo: Path) -> Path:
    """/app (agent/* + entrypoint.sh, input/ output/ dirs) and the extra python packages."""
    agent = repo / "agent"
    for name in ("app.py", "llm.py", "server.py"):
        if not (agent / name).is_file():
            raise RuntimeError(f"Missing project file: agent/{name}")
    if not (repo / "entrypoint.sh").is_file():
        raise RuntimeError("Missing project file: entrypoint.sh")

    tar_path = work / "application-layer.tar"
    with tarfile.open(tar_path, "w") as archive:
        _add_dir(archive, "app")
        for path in sorted(agent.rglob("*")):
            rel = path.relative_to(agent)
            if "__pycache__" in rel.parts or path.suffix == ".pyc":
                continue
            arc = f"app/{rel.as_posix()}"
            if path.is_dir():
                _add_dir(archive, arc)
                continue
            data = path.read_bytes()
            if path.suffix in (".py", ".sh"):
                data = data.replace(b"\r\n", b"\n")  # Windows line endings would break `#!/usr/bin/env` scripts
            _add_bytes(archive, arc, data, 0o755 if rel.as_posix() in EXECUTABLE else 0o644)
        _add_bytes(archive, "app/entrypoint.sh",
                   (repo / "entrypoint.sh").read_bytes().replace(b"\r\n", b"\n"), 0o755)
        _add_dir(archive, "app/input")
        _add_dir(archive, "app/output")
        archive.add(str(target), arcname=SITE_PACKAGES.lstrip("/"), recursive=True, filter=_root)
    print(f"Application/dependency layer ready: {tar_path.stat().st_size / (1024**3):.2f} GiB", flush=True)
    return tar_path


# ----------------------------------------------------------------------------- model layer
def download_model(work: Path, target: Path, model_id: str, revision: str) -> Path:
    model_dir = work / "models"
    model_dir.mkdir()
    sys.path.insert(0, str(target))  # same huggingface_hub version that ships in the image layer
    try:
        from huggingface_hub import snapshot_download
    except Exception as exc:  # pragma: no cover - network runner only
        raise RuntimeError(f"Could not import huggingface_hub from resolved layer: {exc}") from exc

    os.environ["HF_HOME"] = str(work / ".hf-home")
    os.environ["HF_XET_CACHE"] = str(work / ".hf-xet-cache")
    os.environ["HF_XET_CHUNK_CACHE_SIZE_BYTES"] = "0"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"

    print(f"Downloading {model_id}@{revision} into the image's /models directory...", flush=True)
    snapshot_download(repo_id=model_id, revision=revision, local_dir=str(model_dir), allow_patterns=MODEL_PATTERNS)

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
    print(f"Model ready: {len(shards)} safetensors shard(s), {size / (1024**3):.2f} GiB", flush=True)
    return model_dir


def append_model_layer(work: Path, image: str) -> None:
    # Streams tar straight into crane (no extra 8 GB tarball on the small runner disk).
    script = textwrap.dedent("""\
        set -euo pipefail
        crane append --platform=linux/amd64 --base "$IMAGE" --new_layer <(tar -C "$WORK" -cf - models) --new_tag "$IMAGE"
        """)
    run(["bash", "-euo", "pipefail", "-c", script], env={**os.environ, "IMAGE": image, "WORK": str(work)})


# ----------------------------------------------------------------------------- publish
def base_pythonpath(base: str) -> str:
    """Keep any PYTHONPATH the base image already defines."""
    try:
        cfg = json.loads(run(["crane", "config", "--platform=linux/amd64", base])).get("config") or {}
    except Exception as exc:  # noqa: BLE001
        print(f"Could not read base config ({exc}); assuming no PYTHONPATH.", flush=True)
        return ""
    for entry in cfg.get("Env") or []:
        if entry.startswith("PYTHONPATH="):
            return entry.split("=", 1)[1]
    return ""


def publish(df: dict, image: str, tag_latest: str, app_layer: Path, work: Path, model_id: str, revision: str) -> None:
    base = df["base"]
    run(["crane", "append", "--platform=linux/amd64", "--base", base, "--new_layer", str(app_layer),
         "--new_tag", image])
    append_model_layer(work, image)

    existing = base_pythonpath(base)
    env = dict(df["env"])
    env["PYTHONPATH"] = SITE_PACKAGES + (f":{existing}" if existing else "")
    env["MODEL_ID"], env["MODEL_REVISION"] = model_id, revision
    mutate = ["crane", "mutate", image, "--platform=linux/amd64", f"--workdir={df['workdir']}"]
    mutate += [f"--cmd={part}" for part in df["cmd"]]
    for k, v in env.items():
        mutate += ["--env", f"{k}={v}"]
    run(mutate + ["--tag", image])
    run(["crane", "tag", image, tag_latest])

    config = json.loads(run(["crane", "config", image]))
    cfg = config.get("config") or {}
    if cfg.get("Cmd") != df["cmd"]:
        raise RuntimeError(f"Unexpected image CMD: {cfg.get('Cmd')} (wanted {df['cmd']})")
    if cfg.get("WorkingDir") != df["workdir"]:
        raise RuntimeError(f"Unexpected WORKDIR: {cfg.get('WorkingDir')}")
    have = set(cfg.get("Env") or [])
    missing = [f"{k}={v}" for k, v in env.items() if f"{k}={v}" not in have]
    if missing:
        raise RuntimeError(f"Final image is missing runtime environment variables: {missing}")


def main() -> None:
    for tool in ("crane", "bash", "tar"):
        require_tool(tool)
    username = os.getenv("DOCKERHUB_USERNAME", "").strip().lower()
    if not re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,127}", username):
        raise RuntimeError("Set the GitHub Actions variable DOCKERHUB_USERNAME to your lowercase Docker Hub username.")

    repo = Path.cwd()
    df = parse_dockerfile(repo / "Dockerfile")
    requirements = read_requirements(repo / "requirements.txt")
    model_id = os.getenv("HF_MODEL_ID", MODEL_ID_DEFAULT)
    revision = os.getenv("HF_MODEL_REVISION", MODEL_REVISION_DEFAULT)
    tag = os.getenv("IMAGE_TAG", "m4-v1")
    image = f"docker.io/{username}/amd-ai-league:{tag}"
    latest = "latest"

    print(f"Base:  {df['base']}\nImage: {image}", flush=True)
    print("The ROCm base stays remote; the runner never pulls its big layers.", flush=True)
    with tempfile.TemporaryDirectory(prefix="amd-match4-build-") as temporary:
        work = Path(temporary)
        target = prepare_runtime_packages(work, requirements, torch_version_from_base(df["base"]))
        app_layer = create_application_layer(work, target, repo)
        download_model(work, target, model_id, revision)
        publish(df, image, latest, app_layer, work, model_id, revision)
    print("\nPUBLISHED SUCCESSFULLY", flush=True)
    print(f"  {image}\n  docker.io/{username}/amd-ai-league:{latest}", flush=True)


if __name__ == "__main__":
    try:
        main()
    except subprocess.CalledProcessError as exc:
        print(f"\nBUILD/PUBLISH COMMAND FAILED (exit {exc.returncode}): {exc.cmd}", file=sys.stderr)
        sys.exit(exc.returncode or 1)
    except Exception as exc:  # noqa: BLE001
        print(f"\nBUILD/PUBLISH FAILED: {exc}", file=sys.stderr)
        sys.exit(1)
