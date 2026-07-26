# Knowledge Compiler — RunPod serverless GPU worker

Dense embedding (`BAAI/bge-large-en-v1.5`) and cross-encoder reranking
(`cross-encoder/ms-marco-MiniLM-L-6-v2`) behind RunPod's serverless HTTPS API.

**Nothing secret is in here.** No API keys, no corpus, no maintenance data — just a model
runner. A conformance test in the main repo fails if a secret ever lands in this folder, so
it is safe to push to a public repo.

## Why serverless rather than a pod

The pod transport drives the GPU over `ssh`/`scp`, which needs a public 22/tcp mapping. Pods
created for this account never receive one — reproduced twice, each attempt billing ~10
GPU-minutes for a pod that could not be reached. Serverless needs no port mapping, and bills
per invocation rather than for idle time.

## Deploy — no local build, no registry push

1. Push **this directory** to its own GitHub repo (it is ~28 KB).
2. RunPod console → **Serverless** → **New Endpoint** → deploy from a GitHub repo.
   - Dockerfile path: `Dockerfile`
   - Container disk: **≥ 25 GB** (the image bakes CUDA, torch and both models)
   - GPU: any 16 GB+ card is ample
3. Copy the endpoint id into the main repo's `.env`:
   ```
   RUNPOD_ENDPOINT_ID=<endpoint id>
   ```

Dense retrieval and reranking both pick it up automatically and **probe it before reporting
live**, so `/health` reflects what actually works rather than what is merely configured. No
restart is needed — the tier re-resolves when the configuration changes.

The first invocation after a cold start pays container startup; the models are baked into the
image, so it does not also pay a download.

## The API

RunPod wraps the payload as `{"input": {...}}` and returns `{"output": {...}}`.

**Embed**
```json
{"op": "embed", "model": "BAAI/bge-large-en-v1.5", "input_checksum": "...",
 "items": [{"id": 0, "text": "..."}]}
→ {"artifact_b64": "<base64 parquet>"}
```
The response is the shared **artifact**, not bare floats. It carries the model id and the
input checksum, and the client verifies both — so a mismatched model, or vectors belonging to
a different batch, are caught instead of silently scoring against the wrong space.

**Rerank**
```json
{"op": "rerank", "model": "cross-encoder/ms-marco-MiniLM-L-6-v2",
 "items": [{"id": 0, "query": "...", "text": "..."}]}
→ {"scores": [0.87], "ids": [0]}
```
The ids are echoed and the client checks them. Scores applied to the wrong candidates would be
invisible in the output and would change which evidence a mechanic reads first.

Errors are **returned**, never raised:
```json
{"error": "RuntimeError: CUDA out of memory"}
```
A raised exception becomes an opaque worker failure, leaving the caller unable to tell a bad
payload from an unreachable GPU — the ambiguity that made this tier look intermittent.

## Editing

`artifact.py`, `serverless_handler.py` and `requirements.txt` are **vendored copies** from the
main repo. Edit them there and run `make worker-bundle`; a conformance test fails if the
copies drift, because the client relies on the checksums this codec writes.
