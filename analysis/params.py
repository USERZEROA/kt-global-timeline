"""Loader of the registered parameters (Addendum v2.2, sections 8.6 and 8.7; interface S1 of
analysis/v24_interfaces.md). Owner: package A.

Every analysis script of Addendum v2.4, h5_pool.py and verdicts.py either reads its constants from
registered_params.yaml through load_params()/get(), or asserts with assert_agree() that a constant it already has
equals the registered value. assert_agree() prints nothing when the values agree, so outputs stay byte-identical.

The YAML file uses a subset in which every value is a JSON literal (see its header). This module parses that
subset itself, so no PyYAML is needed on the cluster's `python -I` environment; if PyYAML is importable, the
result of yaml.safe_load is compared with ours and any difference stops the caller.

    from params import load_params, get, assert_agree
    assert_agree("window.min_events", MIN_EVENTS)
"""
import hashlib
import json
import math
from pathlib import Path

DEFAULT_PATH = Path(__file__).resolve().parent / "registered_params.yaml"
_CACHE = {}


class ParamsError(SystemExit):
    """Raised when the parameter file cannot be parsed or a constant disagrees with it. A SystemExit, so a
    registered run stops with a non-zero exit and the message starts with 'V24-STOP PARAMS:'."""


def _strip_comment(line):
    """drop a trailing '  # comment' that is outside double-quoted strings"""
    out, inq, i = [], False, 0
    while i < len(line):
        c = line[i]
        if c == '"' and (i == 0 or line[i - 1] != "\\"):
            inq = not inq
        if not inq and c == "#" and (i == 0 or line[i - 1] in " \t"):
            break
        out.append(c)
        i += 1
    return "".join(out).rstrip()


def _parse(text):
    root = {}
    stack = [(-1, root)]                       # (indent, mapping)
    for n, raw in enumerate(text.splitlines(), 1):
        line = _strip_comment(raw)
        if not line.strip():
            continue
        indent = len(line) - len(line.lstrip(" "))
        if "\t" in line[:indent] or indent % 2:
            raise ParamsError(f"V24-STOP PARAMS: line {n}: indentation must be a multiple of two spaces")
        body = line.strip()
        if ":" not in body:
            raise ParamsError(f"V24-STOP PARAMS: line {n}: expected 'key: value'")
        key, _, val = body.partition(":")
        key, val = key.strip(), val.strip()
        while stack and indent <= stack[-1][0]:
            stack.pop()
        parent = stack[-1][1]
        if key in parent:
            raise ParamsError(f"V24-STOP PARAMS: line {n}: duplicate key {key!r}")
        if val == "":
            parent[key] = {}
            stack.append((indent, parent[key]))
        else:
            try:
                parent[key] = json.loads(val)
            except json.JSONDecodeError as e:
                raise ParamsError(f"V24-STOP PARAMS: line {n}: value of {key!r} is not a JSON literal ({e})")
    return root


def load_params(path=None):
    """Parsed registered_params.yaml as nested dicts (cached per path). With PyYAML installed, both parsers must
    give the same result."""
    p = Path(path) if path else DEFAULT_PATH
    key = str(p.resolve())
    if key not in _CACHE:
        text = p.read_text(encoding="utf-8")
        d = _parse(text)
        try:
            import yaml  # optional cross-check only
        except ImportError:
            yaml = None
        if yaml is not None and yaml.safe_load(text) != d:
            raise ParamsError(f"V24-STOP PARAMS: {p.name}: PyYAML and the subset parser disagree")
        _CACHE[key] = d
    return _CACHE[key]


def params_sha256(path=None):
    """SHA-256 of the parameter file bytes (recorded in S4 run headers and S5 meta)."""
    return hashlib.sha256((Path(path) if path else DEFAULT_PATH).read_bytes()).hexdigest()


def get(key, path=None):
    """Value at a dotted key, e.g. get('B.fold_paired') -> 1000. A missing key stops the caller."""
    d = load_params(path)
    for part in key.split("."):
        if not isinstance(d, dict) or part not in d:
            raise ParamsError(f"V24-STOP PARAMS: no registered parameter {key!r}")
        d = d[part]
    return d


def _equal(a, b, tol):
    if isinstance(a, bool) or isinstance(b, bool):
        return a is b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        if not (math.isfinite(a) and math.isfinite(b)):
            return False
        return abs(a - b) <= tol
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(_equal(x, y, tol) for x, y in zip(a, b))
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_equal(a[k], b[k], tol) for k in a)
    return a == b


def assert_agree(key, value, tol=0.0, path=None):
    """Stop (ParamsError, exit message 'V24-STOP PARAMS: ...') unless `value` equals the registered value at `key`
    (numbers within `tol`; default exact). Prints nothing when they agree."""
    reg = get(key, path)
    if not _equal(value, reg, tol):
        raise ParamsError(f"V24-STOP PARAMS: constant {key} = {value!r} differs from the registered value {reg!r}")


def tol_points(name):
    """A tolerance of section 8.7 expressed in points: tol.identity is 1e-8 AUC, i.e. 1e-6 points. tol.invariance
    is in probability and has no points form (raises)."""
    if name != "identity":
        raise ParamsError(f"V24-STOP PARAMS: tol.{name} is not an AUC tolerance")
    return 100.0 * get("tol.identity")
