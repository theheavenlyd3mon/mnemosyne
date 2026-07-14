"""
Mnemosyne Information-Theoretic Binary Vectors — binarization helper.

This module now contains ONLY the standalone helper that survives from the
original Moorcheh-ITS binary-vector subsystem:

  * ``maximally_informative_binarization`` — sign-bit binarizer used by
    ``beam.py`` and the hindsight importer to generate a compact binary
    fingerprint of an embedding for optional bloom/secondary recall paths.

The ``BinaryVectorStore`` / ``FastBinarySearch`` / ``hamming_distance``
classes were removed: production never wrote to the standalone
``binary_vectors`` table (vector voice reads ``memory_embeddings`` via
sqlite-vec), so the SQLite store, its search loop, and the Hamming helper
were dead code. ``maximally_informative_binarization`` is kept because it
is genuinely imported and used by ``core/beam.py`` (4 call sites) and
``core/importers/hindsight.py``.
"""

import numpy as np
from typing import Optional

# --- Configuration ---
# Derive EMBEDDING_DIM from the embeddings module so it always matches
# the configured model (e.g. 384 for bge-small-en-v1.5, 1024 for
# multilingual-e5-large).  Previously hardcoded to 384, which silently
# truncated larger embeddings during binarization, losing up to 62.5%
# of information when a 1024-dim model was in use.
try:
    from mnemosyne.core.embeddings import EMBEDDING_DIM as _EMB_DIM
    EMBEDDING_DIM = _EMB_DIM
except ImportError:
    EMBEDDING_DIM = 384  # fallback for standalone / test use
BITS_PER_BYTE = 8
BYTES_PER_VECTOR = EMBEDDING_DIM // BITS_PER_BYTE


def maximally_informative_binarization(embedding) -> bytes:
    """Convert a float32 embedding to a binary representation.

    Algorithm: for each dimension, if value > 0, bit = 1, else bit = 0.
    This preserves the sign information which carries the most signal.

    Args:
        embedding: float32 numpy array of shape (EMBEDDING_DIM,)

    Returns:
        bytes: Binary representation (BYTES_PER_VECTOR bytes)
    """
    embedding = np.asarray(embedding).flatten()[:EMBEDDING_DIM]
    # Binarize: positive = 1, negative/zero = 0
    binary_bits = (embedding > 0).astype(np.uint8)
    # Pack bits into bytes (pad to a whole byte count).
    n_bytes = (len(binary_bits) + 7) // 8
    padded = np.pad(binary_bits, (0, n_bytes * 8 - len(binary_bits)), mode="constant")
    bytes_array = np.packbits(padded)
    return bytes(bytes_array)
