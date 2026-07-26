# RunPod serverless GPU worker — embed + rerank over HTTPS, no SSH.
#
# Self-contained on purpose: every COPY is relative to THIS directory, so the folder can be
# pushed to a small standalone repo and built by RunPod's GitHub integration. The alternative
# — pointing RunPod at the whole monorepo — would mean publishing specs/, one-pass/ and the
# rest to build a ~24 KB worker, and shipping a 6 GB build context to produce three files.
#
# Deploy (no local build, no registry push):
#   1. push this directory to its own GitHub repo
#   2. RunPod console -> Serverless -> New Endpoint -> deploy from GitHub repo
#      Dockerfile path: Dockerfile      Container disk: >= 25 GB
#   3. put the endpoint id in the main repo's .env as RUNPOD_ENDPOINT_ID
#
# artifact.py is a VENDORED COPY of retrieval/embedding/artifact.py. It must stay
# byte-identical: the client verifies the model id and input checksum this codec writes, so a
# drifted copy would silently break that check. `make worker-bundle` refreshes it and
# tests/conformance/test_worker_bundle.py fails if the two ever differ.
FROM runpod/pytorch:2.8.0-py3.11-cuda12.8.1-cudnn-devel-ubuntu22.04

ENV KC_EMBED_DEVICE=cuda \
    HF_HOME=/opt/kc/hf \
    PYTHONUNBUFFERED=1

WORKDIR /opt/kc
COPY requirements.txt /opt/kc/requirements.txt
RUN pip install --no-cache-dir -r /opt/kc/requirements.txt runpod

COPY artifact.py            /opt/kc/artifact.py
COPY serverless_handler.py  /opt/kc/serverless_handler.py

# Preload BOTH models. A serverless container that downloads weights on first invocation
# turns every cold start into a multi-minute query.
RUN python -c "\
from sentence_transformers import SentenceTransformer, CrossEncoder; \
SentenceTransformer('BAAI/bge-large-en-v1.5'); \
CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2')"

CMD ["python", "-u", "/opt/kc/serverless_handler.py"]
