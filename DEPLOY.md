# AMD AI League Match 4 — local Docker build and GHCR push

Do NOT use Dockerfile.lite for the competition image. It is CPU-only and does not use the mandated ROCm base.

## 1. Run the source tests (from this folder)

```powershell
python test_local.py
python test_llm.py
```

Both should print `ALL PASSED`.

## 2. Build the competition image locally (no GitHub Actions)

The default `Dockerfile` is pinned to the mandated base. From this folder run:

```powershell
docker build --pull -f Dockerfile -t ghcr.io/porosh67/amd-ai-league:m4-v1 .
```

This downloads Qwen3-4B-Instruct-2507 and bakes it into `/models`. The build needs internet access and substantial free disk space.

Check the uncompressed image size; the challenge infrastructure document states a 60 GiB limit:

```powershell
$bytes = [int64](docker image inspect ghcr.io/porosh67/amd-ai-league:m4-v1 --format '{{.Size}}')
"Image size: {0:N2} GiB" -f ($bytes / 1GB)
```

## 3. Login to GitHub Container Registry

Create a GitHub Personal Access Token (classic) with `write:packages` (and `read:packages`) permission. Then run:

```powershell
docker login ghcr.io -u Porosh67
```

When Docker asks for a password, paste the token, not your GitHub password.

## 4. Push the image directly from your PC

```powershell
docker push ghcr.io/porosh67/amd-ai-league:m4-v1
```

Then open GitHub → Profile → Packages → `amd-ai-league` → Package settings, and make the package Public so the evaluator can pull it without credentials.

## Important validation note

A successful build and push do not prove AMD runtime correctness. Test the final image on the provided AMD ROCm GPU environment before submission. The current source starts model loading inside each `app.py` process; it has not yet been converted to a persistent model-server/socket architecture, nor verified on an AMD GPU. Do not treat this package as a fully validated competition submission until that runtime behavior is addressed and tested.
