# Build + test + push (do this on an AMD GPU machine, e.g. AMD Developer Cloud with the $100 League credits)

1. Create a GPU instance (MI300X / ROCm image, Docker preinstalled). Upload and unzip this project: `unzip amd-match4-agent.zip && cd amd-match4-agent`
2. Find the mandated base image in the Match 3 starter kit ("container rules") and build with it:
       docker build --build-arg BASE=<mandated-rocm-pytorch-image> -t YOURUSER/amd-ai-league:m4-v1 .
   (internet is needed only here: it downloads Qwen3-4B-Instruct weights into the image)
3. Test on the GPU:
       mkdir -p out
       docker run --rm --device=/dev/kfd --device=/dev/dri --group-add video --ipc=host \
         --security-opt seccomp=unconfined -v $PWD/out:/app/output \
         YOURUSER/amd-ai-league:m4-v1 --id t1 --query "What is the latest version?" --url https://example.com
       cat out/t1_output.json
   Check stderr for "llm answer ..." (model working) or "llm not ready: ..." (fell back to rules).
4. Push:  docker login && docker push YOURUSER/amd-ai-league:m4-v1
5. DESTROY the cloud instance afterwards so credits are not spent.

Tip: no model/GPU? The image still works - it silently uses the rule-based path.

## No GPU / no cloud? Use the lite image (laptop only)
    python3 test_local.py && python3 test_llm.py          # must print ALL PASSED
    docker build -f Dockerfile.lite -t YOURUSER/amd-ai-league:m4-v1 .
    docker run --rm YOURUSER/amd-ai-league:m4-v1 --query "What is the title?" --url https://example.com
    docker login && docker push YOURUSER/amd-ai-league:m4-v1

## Build on GitHub (no Docker/Python needed on your laptop) -> GitHub Packages (ghcr.io)
1. Create a PUBLIC repo Porosh67/amd-ai-league-match4 and push this project (keep the .github folder).
2. Repo -> Actions -> "build-and-push" -> Run workflow (runs tests, builds Dockerfile.lite, pushes).
3. Make the package PUBLIC: github.com/Porosh67 -> Packages -> amd-ai-league -> Package settings -> Danger zone ->
   Change visibility -> Public. (New packages start PRIVATE; the grader cannot pull a private one.)
4. Image to submit on lablab:  ghcr.io/porosh67/amd-ai-league:m4-v1   (always lowercase)
5. Check: open https://github.com/users/Porosh67/packages/container/package/amd-ai-league while logged out.
