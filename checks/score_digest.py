"""Canonical score digest of a prediction file (Addendum v2.2, section 17 "Canonical score digests"; section 9.2).
Code of Addendum v2.4b, item D09.

Within the blind manifest step each original gets a digest of the canonical bytes of its publishable event keys and
original-precision predictions; only the digest is written. A downloader recomputes it from the label-free release
alone, so the same function accepts the original layout (4, n: row, position, score, label) and the release layout
(3, n: row, position, score). The label row is never part of the digest.

Canonical bytes (version S17-score-digest/1):
  header  b"S17-score-digest/1\\n" + b"n=<n>\\n" + b"keys=<i8 row,position; sorted by row then position\\n" +
          b"pred=<dtype of the original scores, little endian>\\n"
  keys    int64 little endian, the (2, n) C-order array of (row, position) sorted by (row, position)
  scores  the score row in the same order, in its original dtype converted to little-endian byte order
The digest is SHA-256 of header + keys + scores. Keys must be non-negative integers and unique; otherwise the
function raises (the file fails the manifest step and is reported, never repaired).

The scores are hashed and never inspected: no statistic, rank or value of them is computed or written.

python -I score_digest.py FILE...      (prints "digest  file" per line; nothing else)
"""
import hashlib
import sys
from pathlib import Path

import numpy as np

VERSION = "S17-score-digest/1"


def canonical_bytes(A):
    if A.ndim != 2 or A.shape[0] not in (3, 4) or A.dtype.kind != "f":
        raise ValueError(f"layout {tuple(A.shape)} {A.dtype} is not (4, n) or (3, n) float")
    row, pos = np.asarray(A[0]), np.asarray(A[1])
    if not (np.isfinite(row).all() and np.isfinite(pos).all() and (row == np.floor(row)).all()
            and (pos == np.floor(pos)).all() and (row >= 0).all() and (pos >= 0).all()):
        raise ValueError("event keys are not non-negative integers")
    r, p = row.astype(np.int64), pos.astype(np.int64)
    order = np.lexsort((p, r))
    keys = np.stack([r[order], p[order]]).astype("<i8")
    if len(keys[0]) > 1 and ((np.diff(keys[0]) == 0) & (np.diff(keys[1]) == 0)).any():
        raise ValueError("duplicate event keys")
    dt_le = A.dtype.newbyteorder("<")
    scores = np.ascontiguousarray(np.asarray(A[2])[order]).astype(dt_le)
    head = (f"{VERSION}\nn={len(r)}\nkeys=<i8 row,position; sorted by row then position\npred={dt_le.str}\n").encode()
    return head + np.ascontiguousarray(keys).tobytes() + scores.tobytes()


def digest_array(A):
    return hashlib.sha256(canonical_bytes(A)).hexdigest()


def digest_bytes(raw):
    import io
    return digest_array(np.load(io.BytesIO(raw), allow_pickle=False))


def digest_file(path):
    return digest_bytes(Path(path).read_bytes())


if __name__ == "__main__":
    for f in sys.argv[1:]:
        print(f"{digest_file(f)}  {f}")
