# AMD AI League - Match 4: Intelligent Web Information Retrieval

Exact-answer web agent. Give it a natural-language question and a start URL; it crawls the site and returns
the single value asked for, plus the page it came from.

- `agent/app.py` - crawler, HTML/table parser, BM25 ranking, typed extraction (price, date, number, version,
  email, phone, name), optional LLM re-check that must quote the page verbatim.
- `agent/llm.py`, `agent/server.py` - Qwen3-4B-Instruct kept resident behind a Unix socket (loaded once).
- `entrypoint.sh`, `Dockerfile` - container (ROCm PyTorch base, model baked into `/models`).
- `scripts/publish_image.py` + `.github/workflows/build-and-push.yml` - builds the same image on GitHub
  without pulling the large base, and publishes it to Docker Hub.

## Run locally (no GPU needed; the LLM step is skipped if no model is present)
    python agent/app.py --query "What is the price of X?" --url https://example.com
    python tests/test_all.py

## Output
JSON on stdout and `/app/output/<id>_output.json` with `answer`, `source_url`, `sources`, `citations`, `confidence`.

## Publish
GitHub repo -> Actions -> "Build and publish Match 4 image to Docker Hub" -> Run workflow.
Needs the Actions variable `DOCKERHUB_USERNAME` and the secret `DOCKERHUB_TOKEN`.
Image: `docker.io/<username>/amd-ai-league:m4-v1`
