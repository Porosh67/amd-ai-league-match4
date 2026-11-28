# AMD AI League Match 4 — GitHub Actions → Docker Hub

The workflow in `.github/workflows/dockerhub.yml` builds and publishes the full AMD ROCm image to Docker Hub whenever `main` is updated (or when manually dispatched).

## Why this workflow uses `crane`

The official ROCm/PyTorch base image is very large. A standard GitHub-hosted Ubuntu runner has a 14 GB SSD, so pulling the whole base image into the runner for an ordinary `docker build` is not reliable. The workflow instead uses `crane append`: it references the official remote base image, adds the application/dependency layer and the Qwen model layer, then pushes the resulting Docker-compatible image. It does not intentionally flatten or squash the official base layers.

The base is pinned to:

`rocm/pytorch@sha256:3174cb7061d94c427da96c0edef4adea28046fa3f3b2ff3948dc4e995665ff8c`

The model is pinned to the Hugging Face revision configured in the workflow, so reruns use the same Qwen3-4B-Instruct-2507 model snapshot.

## One-time setup

1. In Docker Hub, create a repository named `amd-ai-league` under your Docker Hub account. Set it to **Public**.
2. In Docker Hub, create a Personal Access Token with **Read & Write** permissions.
3. In GitHub repository `Settings → Secrets and variables → Actions`, add:
   - **Variable** `DOCKERHUB_USERNAME` = your Docker Hub username (lowercase).
   - **Secret** `DOCKERHUB_TOKEN` = the Docker Hub Personal Access Token.
4. Do not add a GitHub Actions runner, self-hosted runner, GHCR token, or local Docker credentials. The workflow uses `ubuntu-latest`, logs in to Docker Hub, and publishes the image itself.

## Published image tags

- `docker.io/<your-dockerhub-username>/amd-ai-league:m4-v1`
- `docker.io/<your-dockerhub-username>/amd-ai-league:latest`

## Trigger

Push a commit to `main`, or open the repository's **Actions** tab and manually run **Build and publish AMD AI League Match 4 to Docker Hub**.

## Important validation note

The workflow checks the Python agent tests, resolves additional Hugging Face runtime packages without installing a second non-ROCm `torch`, downloads the pinned Qwen model into `/models`, assembles the image layers, and verifies the final image's entrypoint/environment before tagging it. A successful registry build does not itself prove that inference works on the competition's AMD GPU; final GPU/ROCm runtime validation is still required.

`Dockerfile` is retained as a conventional local full-image build reference. `Dockerfile.lite` is CPU-only and must not be used for the AMD ROCm submission image.
