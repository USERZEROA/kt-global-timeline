"""Manifest guard used inside registered runs (items D06/D09; interfaces S8 and S10 of analysis/v24_interfaces.md).
Owner: package D. Code of Addendum v2.4b.

Section 9.3: a registered run reads only the snapshot, checks the SHA-256 of every file it reads against the
manifest, stops at a mismatch, and stops unless the number of files read equals the number of manifest entries the
run should read (binding.json, runs[run_id].expected_entries). Section 17: a file used under a role other than its
bound role (an S file read as PG, one fold's copy read as another fold) stops the run; the same S file registered as
shared across windows passes even when it is read once (entries are counted as a set).

Switches: V24_MANIFEST=<manifest_v2freeze.json>  V24_BINDING=<binding.json>  V24_RUN_ID=<run_id>
          V24_SNAPSHOT=<root the manifest paths are relative to: the snapshot, or the run view built from it>
          V24_DROPPED=<JSON list of entry IDs that failed the key or finiteness check before the run> (optional;
                      written by run_registered.py for on_cell_failure = drop_dependent; such entries are removed from
                      the expected set and reading one stops the run)
          V24_GUARD_REPORT=<path> (optional; finish() writes its result there for the launcher's read log)
          V24_DERIVED=<JSON list of {entry_id, path, sha256}> (optional; written by run_registered.py: outputs of
                      earlier registered runs carried into the run view, decision D-31; they are read like manifest
                      entries and counted: each must be read)
Entries listed as view_entries in the binding (test files, split metadata) may also be read through the guard: their
hash is checked, but they are not counted (decision D-23).
With V24_MANIFEST unset, from_env() returns None and nothing changes in any script.

Stops are SystemExit('V24-STOP HASH|COUNT|BINDING: ...') as v24_schema.stop writes them; a run that stops writes no
output (section 9.1 step 4). Nothing here prints or returns a value of a prediction.
"""
import hashlib
import json
import os
from pathlib import Path


class GuardStop(SystemExit):
    """Raised as 'V24-STOP HASH|COUNT|BINDING: ...' (see v24_schema.stop)."""


def _stop(code, msg):
    raise GuardStop(f"V24-STOP {code}: {msg}")


def _sha_bytes(b):
    return hashlib.sha256(b).hexdigest()


def _norm(v):
    return "" if v is None else str(v)


class ManifestGuard:
    def __init__(self, manifest_path, binding_path, run_id, snapshot_root, dropped=None, report_path=None, derived=None):
        """Load the manifest (S8) and the binding of run_id; refuse a manifest whose SHA-256 differs from the one
        recorded in the binding file (stop BINDING)."""
        raw = Path(manifest_path).read_bytes()
        self.manifest_sha256 = _sha_bytes(raw)
        man = json.loads(raw)
        bind = json.loads(Path(binding_path).read_text(encoding="utf-8"))
        if bind.get("manifest_sha256") != self.manifest_sha256:
            _stop("BINDING", "the binding file was written for another manifest")
        if run_id not in bind.get("runs", {}):
            _stop("BINDING", f"run {run_id!r} has no binding")
        self.run_id = run_id
        self.root = Path(os.path.abspath(snapshot_root or Path(manifest_path).parent))
        self.by_path = {e["path"]: e for e in man["entries"]}
        self.by_id = {e["entry_id"]: e for e in man["entries"]}
        for d in (derived or []):                       # outputs of earlier registered runs (decision D-31)
            if d["path"] in self.by_path:
                _stop("BINDING", f"{d['path']}: a derived input has the path of a manifest entry")
            e = {"entry_id": d["entry_id"], "path": d["path"], "sha256": d["sha256"], "kind": "derived", "role": None}
            self.by_path[d["path"]] = e; self.by_id[d["entry_id"]] = e
        run = bind["runs"][run_id]
        self.view = set(run.get("view_entries", []))
        self.dropped = set(dropped or ())
        unknown = (set(run["expected_entries"]) | self.dropped) - set(self.by_id)
        if unknown:
            _stop("BINDING", f"{len(unknown)} bound entry IDs are not in the manifest")
        self.expected = (set(run["expected_entries"]) | {d["entry_id"] for d in (derived or [])}) - self.dropped
        self.read = set()
        self.report_path = report_path

    def _entry(self, path):
        p = Path(os.path.abspath(path))          # no resolve(): a run view links into the snapshot
        try:
            rel = p.relative_to(self.root).as_posix()
        except ValueError:
            _stop("HASH", f"{p.name}: read outside the snapshot")
        e = self.by_path.get(rel)
        if e is None:
            _stop("HASH", f"{rel}: not in the manifest")
        return rel, e

    def read_bytes(self, path, role):
        """Check and return the bytes of a file in one read, so the bytes used are the bytes hashed. Returns
        (entry_id, raw)."""
        rel, e = self._entry(path)
        raw = (self.root / rel).read_bytes()
        if _sha_bytes(raw) != e["sha256"]:
            _stop("HASH", f"{rel}: SHA-256 differs from the manifest")
        self._role(rel, e, role)
        if e["entry_id"] in self.expected:
            self.read.add(e["entry_id"])
        return e["entry_id"], raw

    def _role(self, rel, e, role):
        if e["entry_id"] in self.dropped:
            _stop("BINDING", f"{rel}: entry failed the check before the run and is excluded")
        if e["entry_id"] not in self.expected and e["entry_id"] not in self.view:
            _stop("BINDING", f"{rel}: not bound to run {self.run_id}")
        if role:
            have = e.get("role") or {}
            for k, v in role.items():
                if v is None:
                    continue
                if _norm(have.get(k)) != _norm(v):
                    _stop("BINDING", f"{rel}: read as {k}={v!r}, bound as {have.get(k)!r}")

    def check(self, path, role):
        """Before a file is used: resolve `path` under the snapshot, compute its SHA-256, look up its entry, and
        compare the entry's role {benchmark, model_variant, canonical_arm, q, fold, seed, R_draw} with `role`
        (keys given as None are not compared). Returns the entry_id. A file read twice is counted once."""
        return self.read_bytes(path, role)[0]

    def finish(self):
        """After the last read and before the first output is written: the set of entry IDs read must equal
        binding.runs[run_id].expected_entries minus the dropped entries (stop COUNT otherwise). Returns {"n_read",
        "n_expected", "entry_ids"} for the read log (S10)."""
        res = {"n_read": len(self.read), "n_expected": len(self.expected), "entry_ids": sorted(self.read),
               "n_dropped": len(self.dropped), "manifest_sha256": self.manifest_sha256, "run_id": self.run_id}
        if self.report_path:
            Path(self.report_path).write_text(json.dumps(res, sort_keys=True) + "\n", encoding="utf-8")
        if self.read != self.expected:
            _stop("COUNT", f"read {len(self.read)} entries, the run should read {len(self.expected)} "
                           f"(missing {len(self.expected - self.read)}, not bound {len(self.read - self.expected)})")
        return res


def from_env():
    """ManifestGuard built from the V24_* switches, or None if V24_MANIFEST is unset."""
    if not os.environ.get("V24_MANIFEST"):
        return None
    dropped, derived = [], []
    if os.environ.get("V24_DROPPED"):
        dropped = json.loads(Path(os.environ["V24_DROPPED"]).read_text(encoding="utf-8"))
    if os.environ.get("V24_DERIVED"):
        derived = json.loads(Path(os.environ["V24_DERIVED"]).read_text(encoding="utf-8"))
    return ManifestGuard(os.environ["V24_MANIFEST"], os.environ["V24_BINDING"], os.environ["V24_RUN_ID"],
                         os.environ.get("V24_SNAPSHOT", ""), dropped, os.environ.get("V24_GUARD_REPORT") or None, derived)
