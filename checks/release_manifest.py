"""Release manifest and replay (Addendum v2.2, section 17 "Two manifests" and "Statistical content digest"). Code of
Addendum v2.4b, item D11b (package D). Written and tested on synthetic kits only.

package   At packaging, every original is first checked against the frozen input manifest (SHA-256 of its bytes in the
          snapshot, and its canonical score digest). A versioned, deterministic transformation (S17-delabel/1, digest =
          SHA-256 of its version line and source text) keeps the event keys and the predictions in their original dtype
          and precision and removes the label row: (4, n) -> (3, n), C order, little endian, written by np.save. The
          canonical score digest of the public file must equal the original's (checks/score_digest.py, decision D-8).
          The release manifest lists, file by file: the SHA-256 of the frozen manifest, the original entry ID, path and
          SHA-256, the score digest, the transformation version and digest, the public file name and its SHA-256.
          Any failure stops the packaging and nothing is written.
verify    The downloader's check: the release manifest names the frozen manifest whose SHA-256 the receipt certifies;
          if the frozen manifest is given, every release row must match its entry (SHA-256 of the original and score
          digest); every public file must have the listed SHA-256 and, recomputed from the public bytes alone, the
          listed score digest. With --labels, the replay joins local labels by key: the local test file's SHA-256 must
          equal the one given (from the frozen manifest), every public key must have a label, and the AUC of each file
          is recomputed. Reading public files with labels is allowed only on a synthetic kit, or after the second
          receipt is verified (registered mode: the verification record VR/1, decision D-2).
replay    Runs one command twice, at different times, each in a fresh copy of a source folder with a clean environment
          (no PYTHON* or V24_* variable, python -I is expected in the command), and compares the SHA-256 of every
          listed output and, for S4 record files, the statistical content digest (checks/content_digest.py).

python -I release_manifest.py package --manifest M.json --snapshot SNAP --entries IDS.json --out DIR
python -I release_manifest.py verify  --release DIR/release_manifest.json --public DIR --frozen-sha256 H
                                      [--manifest M.json] [--labels TEST.csv --labels-sha256 H] [--mode synthetic|registered
                                      --kit ROOT --verify-record VR.json]
python -I release_manifest.py replay  --src DIR --cmd "python -I make.py" --outputs a.json,b.tex [--records a.json]
                                      [--gap SECONDS]
python -I release_manifest.py fixtures
"""
import argparse
import csv
import inspect
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "analysis"))
import content_digest as CD  # noqa: E402
import score_digest as SD  # noqa: E402
import v24d_common as C  # noqa: E402

SCRIPT_SHA = C.sha256_file(Path(__file__))
TRANSFORM_VERSION = "S17-delabel/1"
RELEASE_COLUMNS = ("frozen_manifest_sha256", "entry_id", "original_path", "original_sha256", "score_digest_sha256",
                   "transformation", "transformation_sha256", "public_name", "public_sha256")


class Stop(SystemExit):
    pass


# ------------------------------------------------------------------ transformation
def delabel(A):
    """(4, n) float array -> (3, n): event keys (row, position) and predictions in their original dtype; the label row
    is dropped. C order, little-endian dtype; values are copied bit for bit."""
    if A.ndim != 2 or A.shape[0] != 4 or A.dtype.kind != "f":
        raise ValueError(f"original layout {tuple(A.shape)} {A.dtype} is not (4, n) float")
    return np.ascontiguousarray(A[:3]).astype(A.dtype.newbyteorder("<"), copy=False)


def transform_bytes(raw):
    A = np.load(io.BytesIO(raw), allow_pickle=False)
    buf = io.BytesIO()
    np.save(buf, delabel(A), allow_pickle=False)
    return buf.getvalue()


TRANSFORM_SHA = C.sha256_bytes((TRANSFORM_VERSION + "\n" + inspect.getsource(delabel) + inspect.getsource(transform_bytes)).encode())


def public_name(path):
    return "public/" + path


# ------------------------------------------------------------------ package
# ------------------------------------------------------------------ host names and machine paths (decision-record item 5)
HOST_KEYS = {"host", "hostname", "node", "nodelist", "nodename", "SLURMD_NODENAME", "SLURM_NODELIST", "SLURM_JOB_NODELIST",
             "SLURM_SUBMIT_HOST", "HOSTNAME", "HOST"}
HOST_RX = re.compile(r"(compsci-cluster-[\w-]+|\bfitz-\d+\b|\blinux\d+\b|\bdcc-[\w-]+|[\w.-]+\.duke\.edu|"
                     r"/usr/(?:project/)?xtmp/[\w./-]*|/home/[\w.-]+[\w./-]*|[A-Za-z]:[\\/]Users[\\/][^\s\"']*)")
SCRUBBED = "<removed>"


def scrub(obj):
    """a copy of a JSON value without host or node fields and with host names and machine paths replaced: output headers
    and run records record the host (section 17 output headers; decision-record item 5), the public files do not"""
    if isinstance(obj, dict):
        return {k: scrub(v) for k, v in obj.items() if k not in HOST_KEYS}
    if isinstance(obj, list):
        return [scrub(v) for v in obj]
    if isinstance(obj, str):
        return HOST_RX.sub(SCRUBBED, obj)
    return obj


def host_leaks(raw):
    """host or node names, or machine paths, in the bytes of a public text file (JSON keys included)"""
    try:
        txt = raw.decode("utf-8")
    except UnicodeDecodeError:
        return []
    hits = [m.group(0) for m in HOST_RX.finditer(txt)]
    hits += [f'key "{k}"' for k in HOST_KEYS if re.search(rf'"{re.escape(k)}"\s*:', txt)]
    return hits


def package(manifest, snapshot, entry_ids, out, headers=()):
    """headers: output-header sidecars (or other JSON run records) to publish under public/headers/, scrubbed"""
    out = Path(out)
    mraw = Path(manifest).read_bytes(); msha = C.sha256_bytes(mraw); man = json.loads(mraw)
    by_id = {e["entry_id"]: e for e in man["entries"]}
    rows, blobs, probs = [], {}, []
    for eid in sorted(set(entry_ids)):
        e = by_id.get(eid)
        if e is None or e["kind"] != "prediction":
            probs.append(f"{eid}: not a prediction entry of the frozen manifest"); continue
        raw = (Path(snapshot) / e["path"]).read_bytes()
        if C.sha256_bytes(raw) != e["sha256"]:
            probs.append(f"{e['path']}: original differs from the frozen manifest (SHA-256)"); continue
        dg = SD.digest_bytes(raw)
        if e.get("score_digest_sha256") and dg != e["score_digest_sha256"]:
            probs.append(f"{e['path']}: canonical score digest differs from the frozen manifest"); continue
        pub = transform_bytes(raw)
        if SD.digest_bytes(pub) != dg:
            probs.append(f"{e['path']}: the transformation changed keys or predictions"); continue
        name = public_name(e["path"])
        blobs[name] = pub
        rows.append({"frozen_manifest_sha256": msha, "entry_id": eid, "original_path": e["path"], "original_sha256": e["sha256"],
                     "score_digest_sha256": dg, "transformation": TRANSFORM_VERSION, "transformation_sha256": TRANSFORM_SHA,
                     "public_name": name, "public_sha256": C.sha256_bytes(pub)})
    hdrs = []
    for h in headers or ():
        h = Path(h)
        pub = (json.dumps(scrub(json.loads(h.read_text(encoding="utf-8"))), indent=1, sort_keys=True) + "\n").encode()
        if host_leaks(pub):
            probs.append(f"{h.name}: host names remain after scrubbing")
        name = f"public/headers/{h.name}"
        blobs[name] = pub
        hdrs.append({"public_name": name, "public_sha256": C.sha256_bytes(pub), "original_sha256": C.sha256_file(h),
                     "transformation": "scrub host and node names and machine paths"})
    if probs:
        raise Stop("packaging stops (nothing written): " + "; ".join(probs[:5]) + (f" (+{len(probs) - 5})" if len(probs) > 5 else ""))
    if out.exists() and any(out.iterdir()):
        raise Stop(f"packaging stops: {out} is not empty")
    for name, b in blobs.items():
        p = out / name; p.parent.mkdir(parents=True, exist_ok=True); p.write_bytes(b)
    rel = {"schema": "S17-release/1", "frozen_manifest_sha256": msha, "transformation": TRANSFORM_VERSION,
           "transformation_sha256": TRANSFORM_SHA, "packager_sha256": SCRIPT_SHA, "files": rows, "headers": hdrs}
    (out / "release_manifest.json").write_text(json.dumps(rel, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    with open(out / "release_manifest.tsv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, RELEASE_COLUMNS, delimiter="\t", lineterminator="\n"); w.writeheader(); w.writerows(rows)
    leaks = {str(q.relative_to(out)): host_leaks(q.read_bytes()) for q in out.rglob("*") if q.is_file() and q.suffix in (".json", ".tsv", ".txt")}
    leaks = {k: v for k, v in leaks.items() if v}
    if leaks:
        shutil.rmtree(out)
        raise Stop(f"packaging stops (nothing kept): host names in {sorted(leaks)[:3]}")
    print(f"packaged {len(rows)} files; release manifest SHA-256 {C.sha256_file(out / 'release_manifest.json')}")
    return rel


# ------------------------------------------------------------------ verify (downloader)
def auc(y, s):
    y = np.asarray(y, int); s = np.asarray(s, float)
    pos, neg = s[y == 1], s[y == 0]
    if not len(pos) or not len(neg):
        return None
    o = np.argsort(s, kind="mergesort"); r = np.empty(len(s)); r[o] = np.arange(1, len(s) + 1)
    _u, inv, cnt = np.unique(s, return_inverse=True, return_counts=True)
    sums = np.bincount(inv, weights=r); r = (sums / cnt)[inv]
    return float((r[y == 1].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def verify(release, public_root, frozen_sha256, manifest=None, labels=None, labels_sha256=None, mode="synthetic", kit=None,
           verify_record=None):
    rel = json.loads(Path(release).read_text(encoding="utf-8"))
    res = {"frozen_manifest": rel["frozen_manifest_sha256"] == frozen_sha256, "files": [], "pass": True, "problems": []}
    if not res["frozen_manifest"]:
        res["problems"].append("the release names another frozen manifest than the receipt certifies")
    by_id = None
    if manifest:
        mraw = Path(manifest).read_bytes()
        if C.sha256_bytes(mraw) != frozen_sha256:
            res["problems"].append("the frozen manifest given is not the certified one")
        by_id = {e["entry_id"]: e for e in json.loads(mraw)["entries"]}
    if rel.get("transformation_sha256") != TRANSFORM_SHA or rel.get("transformation") != TRANSFORM_VERSION:
        res["problems"].append("the release was made with another transformation version")
    lab = None
    if labels:
        root = Path(kit or public_root)
        try:
            if mode == "synthetic":
                C.gate("synthetic", root, [labels] + [Path(public_root) / r["public_name"] for r in rel["files"]])
            else:
                C.gate("registered", root, (), verify_record, frozen_sha256)
        except C.GateRefused as e:
            raise Stop(str(e))
        if C.sha256_file(labels) != labels_sha256:
            res["problems"].append("local label file differs from the certified test file")
        else:
            import expected_keys as EK
            ek = EK.expected_keys(str(labels))
            lab = {(int(a), int(b)): int(c) for a, b, c in zip(ek["row"], ek["pos"], ek["label"])}
    for r in rel["files"]:
        f = {"public_name": r["public_name"], "entry_id": r["entry_id"]}
        p = Path(public_root) / r["public_name"]
        raw = p.read_bytes() if p.is_file() else b""
        f["public_sha256_ok"] = C.sha256_bytes(raw) == r["public_sha256"]
        try:
            f["score_digest_ok"] = SD.digest_bytes(raw) == r["score_digest_sha256"]
        except Exception:
            f["score_digest_ok"] = False
        if by_id is not None:
            e = by_id.get(r["entry_id"])
            f["frozen_entry_ok"] = bool(e and e["sha256"] == r["original_sha256"] and e.get("score_digest_sha256") == r["score_digest_sha256"]
                                        and e["path"] == r["original_path"])
        if lab is not None and f["public_sha256_ok"]:
            A = np.load(io.BytesIO(raw), allow_pickle=False)
            keys = [(int(a), int(b)) for a, b in zip(A[0], A[1])]
            miss = sum(1 for k in keys if k not in lab)
            f["keys_without_label"] = miss
            f["auc"] = auc([lab[k] for k in keys], A[2]) if not miss else None
        ok = f["public_sha256_ok"] and f["score_digest_ok"] and f.get("frozen_entry_ok", True) and f.get("keys_without_label", 0) == 0
        if not ok:
            res["problems"].append(f"{r['public_name']}: " + ", ".join(k for k in ("public_sha256_ok", "score_digest_ok", "frozen_entry_ok")
                                                                    if f.get(k) is False) + (" keys without label" if f.get("keys_without_label") else ""))
        res["files"].append(f)
    for q in sorted(Path(public_root).rglob("*")):
        if q.is_file() and q.suffix in (".json", ".tsv", ".txt") and host_leaks(q.read_bytes()):
            res["problems"].append(f"{q.name}: host or node names in a public file")
    res["pass"] = not res["problems"]
    return res


# ------------------------------------------------------------------ replay in clean environments
def clean_env():
    keep = ("PATH", "SYSTEMROOT", "SYSTEMDRIVE", "WINDIR", "TEMP", "TMP", "HOME", "USERPROFILE", "LANG", "LC_ALL",
            "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS")
    return {k: v for k, v in os.environ.items() if k in keep}


def replay(src, cmd, outputs, records=(), gap=1.0, analysis_version="replay", manifest_sha256="", inputs=()):
    runs = []
    for i in range(2):
        if i:
            time.sleep(gap)
        d = Path(tempfile.mkdtemp(prefix=f"replay{i}_"))
        try:
            shutil.copytree(src, d / "w")
            t0 = C.now_et()
            r = subprocess.run(cmd, shell=True, cwd=str(d / "w"), env=clean_env(), capture_output=True, text=True)
            run = {"start": C.iso(t0), "rc": r.returncode, "outputs": {}, "content_digest": None}
            for o in outputs:
                p = d / "w" / o
                run["outputs"][o] = C.sha256_file(p) if p.is_file() else None
            recs = []
            for o in records:
                p = d / "w" / o
                if p.is_file():
                    recs += json.loads(p.read_text(encoding="utf-8"))["records"]
            if records:
                run["content_digest"] = CD.digest(recs, None, analysis_version, manifest_sha256, inputs)
            runs.append(run)
        finally:
            shutil.rmtree(d, ignore_errors=True)
    same = (all(r["rc"] == 0 for r in runs) and runs[0]["outputs"] == runs[1]["outputs"]
            and all(v is not None for v in runs[0]["outputs"].values()) and runs[0]["content_digest"] == runs[1]["content_digest"])
    return {"runs": runs, "pass": bool(same)}


# ------------------------------------------------------------------ fixtures
def fixtures():
    import fixtures_v24 as FX
    import make_manifest as MM  # noqa: F401  (entry_id and kinds come from the same schema)
    import v24_schema as VS
    res = []

    def chk(name, c):
        res.append(bool(c)); print(f"{'PASS' if c else 'FAIL'}  {name}", flush=True)
    tmp = Path(tempfile.mkdtemp(prefix="d11b_"))
    try:
        kit = tmp / "kit"
        FX.make_kit(kit, models=("akt", "qdkt"), arms=("S", "G"), cutoffs=("70",), n_learners=24, n_dev_learners=30,
                    kinds={("akt", "S"): "perfect"})
        C.mark_synthetic(kit)
        preds = sorted(p for p in (kit / "ours_results/gt/plugin_pred").glob("*_test_fold*.npy"))
        test_csv = kit / "ours_data/fx/test_sequences_quelevel.csv"
        snap = tmp / "snap"; shutil.copytree(kit, snap)
        ents = []
        for p in preds + [test_csv]:
            rel = p.relative_to(kit).as_posix(); raw = p.read_bytes()
            ents.append({"entry_id": VS.entry_id(rel), "path": rel, "kind": "prediction" if p.suffix == ".npy" else "test_file",
                         "sha256": C.sha256_bytes(raw), "size": len(raw), "mtime_at_freeze": 0.0, "role": None,
                         "writer_sha256": None, "attestation": "awaiting_validation" if p.suffix == ".npy" else "none",
                         "score_digest_sha256": SD.digest_bytes(raw) if p.suffix == ".npy" else None, "submanifest": "main"})
        mp = tmp / "manifest_v2freeze.json"; mp.write_text(json.dumps({"schema": "S8/1", "entries": ents}, sort_keys=True))
        msha = C.sha256_file(mp)
        ids = [e["entry_id"] for e in ents if e["kind"] == "prediction"]
        out = kit / "release"
        rel, _o = _quiet(package, mp, snap, ids, out)
        rows = rel["files"] if isinstance(rel, dict) else []
        chk("package: every original checked against the frozen manifest and released (label row removed)",
            len(rows) == len(preds) and all(np.load(out / r["public_name"]).shape[0] == 3 for r in rows))
        chk("labelled original and label-free release have different file digests and the same score digest",
            all(r["public_sha256"] != r["original_sha256"] for r in rows)
            and all(SD.digest_file(out / r["public_name"]) == r["score_digest_sha256"] == SD.digest_file(snap / r["original_path"]) for r in rows))
        A0 = np.load(snap / rows[0]["original_path"]); A1 = np.load(out / rows[0]["public_name"])
        chk("keys and predictions are kept bit for bit in their dtype",
            A1.dtype == A0.dtype and np.array_equal(A0[:3].view(np.uint8), A1.view(np.uint8)))
        tsha = next(e["sha256"] for e in ents if e["kind"] == "test_file")
        v, _o = _quiet(verify, out / "release_manifest.json", out, msha, mp, test_csv, tsha, "synthetic", kit)
        auc_orig = {}
        for r in rows:
            A = np.load(snap / r["original_path"]); auc_orig[r["public_name"]] = auc(A[3], A[2])
        chk("verify: both stages pass; keys, predictions and recomputed AUCs agree with the originals",
            isinstance(v, dict) and v["pass"] and all(f["auc"] is not None and abs(f["auc"] - auc_orig[f["public_name"]]) < 1e-12
                                                      for f in v["files"]))
        perfect = [f for f in v["files"] if "fx_akt_none_test" in f["public_name"]]
        chk("verify: the 'perfect' synthetic model replays with AUC 1", perfect and all(f["auc"] == 1.0 for f in perfect))
        # one prediction value of an original changed -> packaging fails
        bad_snap = tmp / "snap_bad"; shutil.copytree(snap, bad_snap)
        p0 = bad_snap / rows[1]["original_path"]; A = np.load(p0); A[2, 3] = np.nextafter(A[2, 3], 2.0); np.save(p0, A)
        r2, _o = _quiet(package, mp, bad_snap, ids, tmp / "rel_bad")
        chk("one prediction of an original changed -> packaging stops, nothing written",
            isinstance(r2, SystemExit) and not (tmp / "rel_bad" / "release_manifest.json").exists())
        # one prediction value of a released file changed -> download check fails
        pub = tmp / "kit" / "release_bad"; shutil.copytree(out, pub)
        pp = pub / rows[2]["public_name"]; A = np.load(pp); A[2, 0] = A[2, 0] * 0.5 + 0.25; np.save(pp, A)
        v2, _o = _quiet(verify, pub / "release_manifest.json", pub, msha, mp)
        chk("one prediction of a released file changed -> verify fails for that file only",
            isinstance(v2, dict) and not v2["pass"] and sum(not f["public_sha256_ok"] for f in v2["files"]) == 1)
        # rank-preserving change with a regenerated delivery manifest -> detected by the original receipt
        pub2 = tmp / "kit" / "release_regen"; shutil.copytree(out, pub2)
        rm = json.loads((pub2 / "release_manifest.json").read_text())
        r0 = rm["files"][0]; pp = pub2 / r0["public_name"]; A = np.load(pp)
        o = np.argsort(A[2], kind="stable"); i = int(o[-1]); A[2, i] = np.nextafter(A[2, i], 1.0)   # keeps every rank
        np.save(pp, A); r0["public_sha256"] = C.sha256_file(pp); r0["score_digest_sha256"] = SD.digest_file(pp)
        (pub2 / "release_manifest.json").write_text(json.dumps(rm, indent=1, sort_keys=True))
        v3, _o = _quiet(verify, pub2 / "release_manifest.json", pub2, msha, mp)
        v4, _o = _quiet(verify, out / "release_manifest.json", out, msha, mp)
        chk("one probability changed keeping every rank, delivery manifest regenerated -> detected by the frozen "
            "manifest (original receipt); the original release passes",
            isinstance(v3, dict) and not v3["pass"] and v3["files"][0]["public_sha256_ok"] and v3["files"][0]["score_digest_ok"]
            and v3["files"][0]["frozen_entry_ok"] is False and isinstance(v4, dict) and v4["pass"])
        v5, _o = _quiet(verify, out / "release_manifest.json", out, "0" * 64)
        chk("a release naming another frozen manifest than the certified one fails", isinstance(v5, dict) and not v5["pass"])
        lab2 = tmp / "kit" / "labels_other.csv"; shutil.copyfile(test_csv, lab2)
        with open(lab2, "a") as fh:
            fh.write("\n")
        v6, _o = _quiet(verify, out / "release_manifest.json", out, msha, mp, lab2, tsha, "synthetic", kit)
        chk("replay labels whose hash differs from the certified test file are refused", isinstance(v6, dict) and not v6["pass"])
        v7, _o = _quiet(verify, out / "release_manifest.json", out, msha, mp, test_csv, tsha, "registered", kit, None)
        chk("labels with the release on a real setting need a verified second receipt (refused without VR/1)",
            isinstance(v7, SystemExit))
        # host names: headers record the host; the published copies do not
        hd = tmp / "hdr"; hd.mkdir()
        (hd / "out.json.header.json").write_text(json.dumps({"run_id": "A", "host": "compsci-cluster-fitz-00", "output_sha256": "ab" * 32,
                                                             "env": {"SCHOOL_MAP": "/usr/xtmp/user/kit/ours_results/p1n/school_map.csv",
                                                                     "SLURMD_NODENAME": "linux00"}, "argv": ["<kit>", "70"],
                                                             "note": "ran on fitz-00.cs.example.edu"}))
        relh, _o = _quiet(package, mp, snap, ids[:2], kit / "release_h", [hd / "out.json.header.json"])
        pubh = (kit / "release_h/public/headers/out.json.header.json").read_text() if isinstance(relh, dict) else ""
        chk("published output headers carry no host or node name and no machine path; other fields are kept",
            isinstance(relh, dict) and "fitz" not in pubh and "linux00" not in pubh and "xtmp" not in pubh and '"host"' not in pubh
            and '"SLURMD_NODENAME"' not in pubh and '"output_sha256"' in pubh and "<kit>" in pubh
            and not any(host_leaks(q.read_bytes()) for q in (kit / "release_h").rglob("*.json")))
        (kit / "release_h/public/leak.json").write_text(json.dumps({"host": "linux01"}))
        vh, _o = _quiet(verify, kit / "release_h/release_manifest.json", kit / "release_h", msha, mp)
        chk("verify flags a public file that carries a host name", isinstance(vh, dict) and not vh["pass"]
            and any("host" in x for x in vh["problems"]))
        # clean-environment replay: tables, macros and the content digest are regenerated
        src = tmp / "replay_src"; src.mkdir()
        shutil.copytree(out, src / "release")
        shutil.copyfile(test_csv, src / "test.csv")
        (src / "make.py").write_text(
            "import json, sys, io\nfrom pathlib import Path\nimport numpy as np\n"
            f"sys.path.insert(0, {str(HERE)!r})\nimport release_manifest as RM, expected_keys as EK\n"
            "ek = EK.expected_keys('test.csv'); lab = {(int(a), int(b)): int(c) for a, b, c in zip(ek['row'], ek['pos'], ek['label'])}\n"
            "rel = json.loads(Path('release/release_manifest.json').read_text()); recs = []; tex = []\n"
            "for r in sorted(rel['files'], key=lambda r: r['entry_id']):\n"
            "    A = np.load('release/' + r['public_name']); a = RM.auc([lab[(int(x), int(y))] for x, y in zip(A[0], A[1])], A[2])\n"
            "    recs.append({'record_key': r['entry_id'], 'point': a, 'ci': [None, None], 'n_valid': int(A.shape[1]), 'n_nan': 0, 'evaluable': True, 'reason': None})\n"
            "    tex.append('\\\\newcommand{\\\\v%s}{%.4f}' % (''.join(ch for ch in r['entry_id'] if ch.isalpha())[-12:], a))\n"
            "Path('records.json').write_text(json.dumps({'records': recs}, sort_keys=True))\n"
            "Path('macros.tex').write_text('\\n'.join(tex) + '\\n')\n"
            "Path('table.tsv').write_text(''.join('%s\\t%r\\n' % (r['record_key'], r['point']) for r in recs))\n", encoding="utf-8")
        rp = replay(src, f'"{sys.executable}" -I make.py', ["records.json", "macros.tex", "table.tsv"], ["records.json"], gap=1.0)
        chk("two replays at different times from clean environments give the same tables, macros and content digest",
            rp["pass"] and rp["runs"][0]["start"] != rp["runs"][1]["start"])
        (src / "make_bad.py").write_text((src / "make.py").read_text() + "import time\nPath('table.tsv').write_text(str(time.time_ns()))\n")
        rb = replay(src, f'"{sys.executable}" -I make_bad.py', ["records.json", "macros.tex", "table.tsv"], ["records.json"], gap=0.1)
        chk("a replay whose table depends on the wall clock fails", not rb["pass"])
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print(f"{sum(res)} of {len(res)} release fixtures pass")
    print("D11B_FIXTURES_" + ("PASS" if all(res) else "FAIL"))
    return all(res)


def _quiet(f, *a, **k):
    from contextlib import redirect_stdout
    buf = io.StringIO()
    with redirect_stdout(buf):
        try:
            r = f(*a, **k)
        except SystemExit as e:
            r = e
    return r, buf.getvalue()


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("package"); p.add_argument("--manifest", required=True); p.add_argument("--snapshot", required=True)
    p.add_argument("--entries", required=True); p.add_argument("--out", required=True); p.add_argument("--headers", nargs="*", default=[])
    p = sub.add_parser("verify"); p.add_argument("--release", required=True); p.add_argument("--public", required=True)
    p.add_argument("--frozen-sha256", required=True); p.add_argument("--manifest", default="")
    p.add_argument("--labels", default=""); p.add_argument("--labels-sha256", default="")
    p.add_argument("--mode", choices=("synthetic", "registered"), default="synthetic"); p.add_argument("--kit", default="")
    p.add_argument("--verify-record", default="")
    p = sub.add_parser("replay"); p.add_argument("--src", required=True); p.add_argument("--cmd", required=True)
    p.add_argument("--outputs", required=True); p.add_argument("--records", default=""); p.add_argument("--gap", type=float, default=60.0)
    sub.add_parser("fixtures")
    a = ap.parse_args(argv)
    if a.cmd == "fixtures":
        return 0 if fixtures() else 1
    if a.cmd == "package":
        package(a.manifest, a.snapshot, json.loads(Path(a.entries).read_text(encoding="utf-8")), a.out, a.headers)
        return 0
    if a.cmd == "verify":
        r = verify(a.release, a.public, a.frozen_sha256, a.manifest or None, a.labels or None, a.labels_sha256 or None,
                   a.mode, a.kit or None, a.verify_record or None)
        print(json.dumps({"pass": r["pass"], "problems": r["problems"][:20], "files": len(r["files"])}, sort_keys=True))
        return 0 if r["pass"] else 1
    r = replay(a.src, a.cmd, [x for x in a.outputs.split(",") if x], [x for x in a.records.split(",") if x], a.gap)
    print(json.dumps(r, sort_keys=True))
    return 0 if r["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
