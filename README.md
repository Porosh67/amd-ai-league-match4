# Exact Web Answer Agent - AMD AI League Match 4

Takes a natural-language request (+ optional start URL), navigates the site, returns ONE value + its source page.

## Run
    python3 app.py '{"question": "What is the price of the Falcon X2 Pro?", "url": "https://example.com"}'
    python3 app.py --question "How many employees does Acme have?" --url https://example.com
    echo '{"query": "...", "start_url": "..."}' | python3 app.py
    python3 app.py "Who is the CEO? Start at https://example.com/about"
    python3 app.py '{"question": "...", "url": "/path/to/saved/site"}'   # saved copy

Also writes /app/output/<id>_output.json (override with OUTPUT_DIR / --output-dir); flags --query/--question, --id/--query-id, --url, --input (single or batch JSON).

Output (one JSON line on stdout, logs on stderr):
    {"answer": "$2,499.00", "value": "$2,499.00", "source": "...", "source_url": "...", "sources": [...], "confidence": 0.9}

## How it works
Fetch (http/file/local dir) -> HTML parser (text blocks, tables, JSON-LD, links) -> passages ->
BM25 ranking -> table cell lookup (row label x column header) -> typed extraction (money, date, number,
percent, version, email, phone, name, sentence) -> best-first link crawl guided by the question ->
answer. A 24s hard deadline (AGENT_DEADLINE) always returns the best answer found so far.

## Test / Docker
    python3 test_local.py
    docker build -t amd-ai-league:m4 .

## AMD AI League submission image

Use `Dockerfile` for the ROCm-based competition image. `Dockerfile.lite` is CPU-only development/testing and is not suitable as the competition submission image. See `DEPLOY.md` for local Docker build and direct GHCR push commands (no GitHub Actions).
