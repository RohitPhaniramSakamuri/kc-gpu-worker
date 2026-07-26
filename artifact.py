"""The embedding-artifact codec — shared by the client and the pod worker.

Both halves of the RunPod batch-pull transport (the local client in
``retrieval.embedding.runpod`` / ``.runpodctl`` and the GPU worker baked into the
pod image, ``deploy/runpod/embed_worker.py``) build and parse the SAME
checksummed Parquet artifact through this one module, so the bytes and checksums
can never drift. Dependency-light on purpose (pyarrow only): the pod image copies
just this file, not the whole retrieval package.

Artifact = a Parquet table ``(id: int64, vector: list<float64>)`` whose schema
metadata carries a JSON manifest ``{model, input_checksum, output_checksum,
count, dim}``. The output checksum is over the exact float64 bytes, so a
byte-identical round-trip verifies transport integrity (not model determinism).
"""

from __future__ import annotations

import hashlib
import io
import json
import struct
from collections.abc import Sequence

EMBED_DIM = 1024  # bge-large-en-v1.5
_MANIFEST_KEY = b"kc_embed_manifest"


class ArtifactChecksumMismatch(Exception):
    """A pulled artifact failed an integrity check (checksum/count/id set)."""


class EmbeddingModelMismatch(Exception):
    """An artifact was produced by a model other than the pinned one."""


class EmbeddingDimMismatch(Exception):
    """A returned vector is not the expected dimension."""


def output_checksum(ids: Sequence[int], vectors: Sequence[Sequence[float]]) -> str:
    digest = hashlib.sha256()
    for i, vector in zip(ids, vectors, strict=True):
        digest.update(struct.pack("<q", int(i)))
        for value in vector:
            digest.update(struct.pack("<d", float(value)))
    return digest.hexdigest()


def input_checksum(model: str, texts: Sequence[str]) -> str:
    digest = hashlib.sha256()
    digest.update(model.encode("utf-8"))
    digest.update(b"\x00")
    for text in texts:
        digest.update(text.encode("utf-8"))
        digest.update(b"\n")
    return digest.hexdigest()


def build_embedding_artifact(
    ids: Sequence[int],
    vectors: Sequence[Sequence[float]],
    *,
    model: str,
    input_checksum: str,
) -> bytes:
    """Build the checksummed Parquet artifact a producer (RunPod worker or test
    double) returns."""

    import pyarrow as pa
    import pyarrow.parquet as pq

    manifest = {
        "model": model,
        "input_checksum": input_checksum,
        "output_checksum": output_checksum(ids, vectors),
        "count": len(ids),
        "dim": EMBED_DIM,
    }
    table = pa.table(
        {
            "id": pa.array([int(i) for i in ids], pa.int64()),
            "vector": pa.array([[float(x) for x in v] for v in vectors], pa.list_(pa.float64())),
        }
    ).replace_schema_metadata({_MANIFEST_KEY: json.dumps(manifest).encode("utf-8")})
    buffer = io.BytesIO()
    pq.write_table(table, buffer)
    return buffer.getvalue()


def parse_embedding_artifact(blob: bytes) -> tuple[list[int], list[tuple[float, ...]], dict]:
    import pyarrow.parquet as pq

    table = pq.read_table(io.BytesIO(blob))
    metadata = table.schema.metadata or {}
    raw_manifest = metadata.get(_MANIFEST_KEY)
    if raw_manifest is None:
        raise ArtifactChecksumMismatch("artifact is missing its manifest")
    manifest = json.loads(raw_manifest.decode("utf-8"))
    ids = [int(i) for i in table.column("id").to_pylist()]
    vectors = [tuple(float(x) for x in v) for v in table.column("vector").to_pylist()]
    return ids, vectors, manifest


def verify_and_order(
    submitted_ids: Sequence[int],
    got_ids: Sequence[int],
    got_vectors: Sequence[tuple[float, ...]],
    manifest: dict,
    *,
    model: str,
    expected_input_checksum: str,
) -> list[tuple[float, ...]]:
    """Verify a pulled artifact against the submitted batch and return vectors in
    the submitted order. Raises a typed error on any mismatch."""

    if manifest.get("model") != model:
        raise EmbeddingModelMismatch(
            f"artifact model {manifest.get('model')!r} != pinned {model!r}"
        )
    if manifest.get("input_checksum") != expected_input_checksum:
        raise ArtifactChecksumMismatch("input checksum mismatch (wrong batch returned)")
    if manifest.get("count") != len(submitted_ids) or set(got_ids) != set(submitted_ids):
        raise ArtifactChecksumMismatch("artifact id set does not match the submitted batch")
    if output_checksum(got_ids, got_vectors) != manifest.get("output_checksum"):
        raise ArtifactChecksumMismatch("output checksum mismatch (artifact corrupted)")

    by_id = dict(zip(got_ids, got_vectors, strict=True))
    ordered = [by_id[i] for i in submitted_ids]
    for vector in ordered:
        if len(vector) != EMBED_DIM:
            raise EmbeddingDimMismatch(f"vector dim {len(vector)} != {EMBED_DIM}")
    return ordered


# --------------------------------------------------------------------------- #
# Score-artifact codec — the rerank sibling of the embedding codec above.      #
# Same discipline (Parquet + manifest + checksums), for the dual-op pod worker. #
# --------------------------------------------------------------------------- #
_SCORE_MANIFEST_KEY = b"kc_rerank_manifest"


def rerank_input_checksum(model: str, pairs: Sequence[tuple[str, str]]) -> str:
    digest = hashlib.sha256()
    digest.update(model.encode("utf-8"))
    digest.update(b"\x00")
    for query, text in pairs:
        digest.update(query.encode("utf-8"))
        digest.update(b"\x01")
        digest.update(text.encode("utf-8"))
        digest.update(b"\n")
    return digest.hexdigest()


def _score_output_checksum(ids: Sequence[int], scores: Sequence[float]) -> str:
    digest = hashlib.sha256()
    for i, score in zip(ids, scores, strict=True):
        digest.update(struct.pack("<q", int(i)))
        digest.update(struct.pack("<d", float(score)))
    return digest.hexdigest()


def build_score_artifact(
    ids: Sequence[int], scores: Sequence[float], *, model: str, input_checksum: str
) -> bytes:
    import pyarrow as pa
    import pyarrow.parquet as pq

    manifest = {
        "model": model, "input_checksum": input_checksum,
        "output_checksum": _score_output_checksum(ids, scores), "count": len(ids),
    }
    table = pa.table(
        {"id": pa.array([int(i) for i in ids], pa.int64()),
         "score": pa.array([float(s) for s in scores], pa.float64())}
    ).replace_schema_metadata({_SCORE_MANIFEST_KEY: json.dumps(manifest).encode("utf-8")})
    buffer = io.BytesIO()
    pq.write_table(table, buffer)
    return buffer.getvalue()


def parse_score_artifact(blob: bytes) -> tuple[list[int], list[float], dict]:
    import pyarrow.parquet as pq

    table = pq.read_table(io.BytesIO(blob))
    raw = (table.schema.metadata or {}).get(_SCORE_MANIFEST_KEY)
    if raw is None:
        raise ArtifactChecksumMismatch("score artifact is missing its manifest")
    manifest = json.loads(raw.decode("utf-8"))
    ids = [int(i) for i in table.column("id").to_pylist()]
    scores = [float(s) for s in table.column("score").to_pylist()]
    return ids, scores, manifest


def verify_and_order_scores(
    submitted_ids: Sequence[int], got_ids: Sequence[int], got_scores: Sequence[float],
    manifest: dict, *, model: str, expected_input_checksum: str,
) -> list[float]:
    """Verify a pulled score artifact against the submitted batch; return scores in
    submitted order. Typed error on any mismatch (mirrors verify_and_order)."""
    if manifest.get("model") != model:
        raise EmbeddingModelMismatch(f"artifact model {manifest.get('model')!r} != pinned {model!r}")
    if manifest.get("input_checksum") != expected_input_checksum:
        raise ArtifactChecksumMismatch("rerank input checksum mismatch (wrong batch returned)")
    if manifest.get("count") != len(submitted_ids) or set(got_ids) != set(submitted_ids):
        raise ArtifactChecksumMismatch("score artifact id set does not match the submitted batch")
    if _score_output_checksum(got_ids, got_scores) != manifest.get("output_checksum"):
        raise ArtifactChecksumMismatch("score output checksum mismatch (artifact corrupted)")
    by_id = dict(zip(got_ids, got_scores, strict=True))
    return [by_id[i] for i in submitted_ids]


__all__ = [
    "EMBED_DIM",
    "ArtifactChecksumMismatch",
    "EmbeddingDimMismatch",
    "EmbeddingModelMismatch",
    "build_embedding_artifact",
    "build_score_artifact",
    "input_checksum",
    "output_checksum",
    "parse_embedding_artifact",
    "parse_score_artifact",
    "rerank_input_checksum",
    "verify_and_order",
    "verify_and_order_scores",
]
