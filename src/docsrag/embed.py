"""
BGE-M3 embedding wrapper (dense only for Day 2; sparse added Day 3).

The model is loaded once as a module-level singleton — subsequent calls to
load_model() return the cached instance.  This avoids reloading ~2 GB of
weights on every embed call.

First run downloads BAAI/bge-m3 (~2 GB) to the HuggingFace cache.
Subsequent runs are instant.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

from tqdm import tqdm

if TYPE_CHECKING:
    from FlagEmbedding import BGEM3FlagModel

logger = logging.getLogger(__name__)

DENSE_DIM = 1024
_model: BGEM3FlagModel | None = None


def load_model() -> BGEM3FlagModel:
    """Return the BGE-M3 model, loading it on first call."""
    global _model
    if _model is None:
        from FlagEmbedding import BGEM3FlagModel

        logger.info("Loading BAAI/bge-m3 (first call may take a few minutes)...")
        _model = BGEM3FlagModel("BAAI/bge-m3", use_fp16=True)
        logger.info("BGE-M3 loaded.")
    return _model


def embed_dense(texts: list[str], batch_size: int = 32) -> list[list[float]]:
    """
    Embed a list of texts and return dense vectors (dim=1024).

    Shows a tqdm progress bar over batches.
    """
    model = load_model()
    all_vectors: list[list[float]] = []

    batches = [texts[i : i + batch_size] for i in range(0, len(texts), batch_size)]
    for batch in tqdm(batches, desc="Embedding (dense)", unit="batch"):
        output = model.encode(batch, batch_size=batch_size, return_dense=True)
        dense = output["dense_vecs"]
        all_vectors.extend(v.tolist() for v in dense)

    return all_vectors
