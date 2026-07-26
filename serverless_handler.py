"""RunPod **serverless** handler — embed and rerank over HTTPS, no SSH.

Why this exists: the pod path (``embed_worker.py`` driven over ssh/scp) requires a public
22/tcp mapping, and pods created for this account never receive one — reproduced twice, each
attempt billing ~10 GPU-minutes for a pod that could not be reached. Serverless needs no SSH
at all: RunPod invokes this handler over its own HTTPS API.

**The result contract, and why it carries a parquet blob instead of plain JSON.**
``retrieval/embedding/artifact.py`` is the shared codec: it stamps the model id and an input
checksum into the artifact, and the client verifies both before accepting a single vector.
Returning bare JSON floats would be simpler and would throw that away — a silently
mismatched model, or vectors belonging to a different batch, would be indistinguishable from
correct output. So the artifact is built exactly as the pod worker builds it and shipped
base64-encoded inside the JSON envelope RunPod requires:

    {"artifact_b64": "<base64 parquet>"}          # op=embed
    {"scores": [float, ...], "ids": [int, ...]}   # op=rerank

Rerank has no artifact codec, so it returns plain values — but it echoes the ids back, and
the client checks them against what it sent, which is the same protection at a smaller scale.

Deploy: build ``Dockerfile.serverless``, push it, create a RunPod serverless endpoint from
the image, then set ``RUNPOD_ENDPOINT_ID`` in ``.env``. See README.md.
"""

from __future__ import annotations

import base64
import os
import sys
from typing import Any

import runpod

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

_MODELS: dict[str, Any] = {}


def _model(name: str):
    """Load once per container. A serverless worker is reused across jobs, so paying the
    load cost per job would dominate a query that should take milliseconds."""

    if name not in _MODELS:
        from sentence_transformers import SentenceTransformer

        _MODELS[name] = SentenceTransformer(name, device=os.environ.get("KC_EMBED_DEVICE", "cuda"))
    return _MODELS[name]


def _cross_encoder(name: str):
    if name not in _MODELS:
        from sentence_transformers import CrossEncoder

        _MODELS[name] = CrossEncoder(name, device=os.environ.get("KC_EMBED_DEVICE", "cuda"))
    return _MODELS[name]


def _embed(payload: dict) -> dict:
    from artifact import build_embedding_artifact  # shared codec, copied into the image

    model_name = str(payload["model"])
    items = list(payload.get("items") or [])
    ids = [int(i["id"]) for i in items]
    texts = [str(i["text"]) for i in items]

    # normalize -> cosine-ready unit vectors; must match the query embedder exactly, or
    # query and corpus vectors live in different spaces and every score is meaningless.
    raw = _model(model_name).encode(texts, normalize_embeddings=True, batch_size=64)
    vectors = [tuple(float(x) for x in row) for row in raw]

    blob = build_embedding_artifact(
        model=model_name,
        input_checksum=str(payload.get("input_checksum", "")),
        ids=ids,
        vectors=vectors,
    )
    return {"artifact_b64": base64.b64encode(blob).decode("ascii")}


def _rerank(payload: dict) -> dict:
    model_name = str(payload["model"])
    items = list(payload.get("items") or [])
    ids = [int(i["id"]) for i in items]
    pairs = [(str(i["query"]), str(i["text"])) for i in items]
    scores = [float(s) for s in _cross_encoder(model_name).predict(pairs)]
    # Ids are echoed so the client can prove the scores belong to the pairs it sent.
    return {"scores": scores, "ids": ids}


def handler(job: dict) -> dict:
    """RunPod serverless entrypoint. Errors are returned, never raised: a raised exception
    becomes an opaque worker failure, and the caller then cannot tell a bad payload from an
    unreachable GPU — the exact ambiguity that made this tier look intermittent."""

    payload = (job or {}).get("input") or {}
    op = str(payload.get("op") or "embed")
    try:
        if op == "embed":
            return _embed(payload)
        if op == "rerank":
            return _rerank(payload)
        return {"error": f"unknown op {op!r} (expected 'embed' or 'rerank')"}
    except Exception as exc:  # noqa: BLE001 — reported to the caller, not swallowed
        return {"error": f"{type(exc).__name__}: {exc}"}


# MODULE LEVEL on purpose — not inside `if __name__ == "__main__"`.
#
# RunPod validates an endpoint by scanning the repo for this call, and it does not look
# inside the main guard: with the guarded form it refused to deploy with "Could not find
# runpod.serverless.start() in your repo". This is also the shape RunPod's own template uses.
#
# Consequence: importing this module starts the worker, so it is not importable in local dev
# without the `runpod` package. That is fine — `tests/conformance/test_worker_bundle.py`
# checks the file's STRUCTURE with the ast module rather than importing it, so the deploy
# contract is still guarded without dragging a serverless runtime into the test environment.
runpod.serverless.start({"handler": handler})
