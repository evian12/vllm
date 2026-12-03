"""Deterministic token-prefix fingerprint for CDB-AV diagnostics."""

import hashlib
import os
import struct
import sys
from array import array
from collections.abc import Iterable


def _legacy_token_fingerprint(token_ids: Iterable[int]) -> str:
    h = hashlib.blake2b(digest_size=16, person=b"CDB-AV-prefix")

    count = 0
    for token in token_ids:
        if not isinstance(token, int) or not 0 <= token < 2**32:
            raise ValueError(f"Invalid token ID: {token!r}")
        h.update(struct.pack("<I", token))
        count += 1

    # Include the number of tokens to define the encoding unambiguously.
    h.update(struct.pack("<Q", count))
    return h.hexdigest()


# Bounded source encoding; do not cache fingerprints by length or request ID.
_CHUNK_SIZE = 256
_CHUNK_STRUCT = struct.Struct("<256I")
_mode = os.getenv("CDB_AV_FINGERPRINT_BATCH", "0").strip()
if _mode not in ("0", "1"):
    raise ValueError("CDB_AV_FINGERPRINT_BATCH must be '0' or '1'")
BATCH_ENABLED = _mode == "1"

_native_encode = os.getenv("CDB_EXPERIMENT_NATIVE_PREFIX_ENCODE", "0")
if _native_encode not in ("0", "1"):
    raise ValueError("CDB_EXPERIMENT_NATIVE_PREFIX_ENCODE must be '0' or '1'")
_NATIVE_TYPES = None
if _native_encode == "1":
    if array("I").itemsize != 4:
        raise RuntimeError("Native CDB prefix encoding requires 32-bit unsigned int")
    from vllm.v1.spec_decode import _cdb_av_prefix_types as _NATIVE_TYPES


def _native_token_fingerprint(token_ids):
    # Snapshot the list before checking its elements. Array conversion then
    # observes exactly the immutable values checked by the native predicate.
    if type(token_ids) not in (list, tuple) or len(token_ids) > 4096:
        return None
    tokens = tuple(token_ids)
    if len(tokens) > 4096 or _NATIVE_TYPES.all_builtin_ints(tokens) is not True:
        return None
    try:
        words = array("I", tokens)
    except OverflowError:
        return None  # Let the original validator report the invalid token.
    if sys.byteorder != "little":
        words.byteswap()
    h = hashlib.blake2b(words, digest_size=16, person=b"CDB-AV-prefix")
    h.update(struct.pack("<Q", len(words)))
    return h.hexdigest()


def _batched_token_fingerprint(token_ids: Iterable[int]) -> str:
    h = hashlib.blake2b(digest_size=16, person=b"CDB-AV-prefix")
    values = []
    count = 0
    for token in token_ids:
        if not isinstance(token, int) or not 0 <= token < 2**32:
            raise ValueError(f"Invalid token ID: {token!r}")
        values.append(token)
        count += 1
        if len(values) == _CHUNK_SIZE:
            h.update(_CHUNK_STRUCT.pack(*values))
            values.clear()
    if values:
        h.update(struct.pack(f"<{len(values)}I", *values))
    h.update(struct.pack("<Q", count))
    return h.hexdigest()


def token_fingerprint(token_ids: Iterable[int]) -> str:
    """The same uint32-LE token stream/count digest in either startup mode."""
    if _NATIVE_TYPES is not None:
        fingerprint = _native_token_fingerprint(token_ids)
        if fingerprint is not None:
            return fingerprint
    if BATCH_ENABLED:
        return _batched_token_fingerprint(token_ids)
    return _legacy_token_fingerprint(token_ids)
