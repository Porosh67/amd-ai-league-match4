# Exact Web Answer Agent — AMD AI League Match 4

Takes a natural-language request (+ optional start URL), navigates the site, returns one answer value and its source page.

## Run locally

```bash
python3 app.py '{"question": "What is the price of the Falcon X2 Pro?", "url": "https://example.com"}'
python3 app.py --question "How many employees does Acme have?" --url https://example.com
cat input.json | python3 app.py
```

The agent also writes `/app/output/<id>_output.json` (override with `OUTPUT_DIR` or `--output-dir`). It supports `--query`/`--question`, `--id`/`--query-id`, `--url`, and `--input` (single or batch JSON).

## Tests

```bash
python3 test_local.py
python3 test_llm.py
```

## AMD AI League image

Use the full ROCm image, not `Dockerfile.lite`. The recommended publishing path is GitHub Actions → Docker Hub. Configure the `DOCKERHUB_USERNAME` Actions variable and `DOCKERHUB_TOKEN` Actions secret, then push to `main`. Full details are in [`DEPLOY.md`](DEPLOY.md).

The workflow pins the required AMD ROCm/PyTorch base and Qwen model revision, and publishes `docker.io/<dockerhub-username>/amd-ai-league:m4-v1` plus `:latest`.
