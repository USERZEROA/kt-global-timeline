"""Verification of the receipts (Addendum v2.2, section 1.6 step 6 and criteria; section 1.4). Code of Addendum v2.4b,
item D11. Its record (VR/1) is the gate that every reader of real prediction files checks (checks/v24d_common.gate).

Checks, each reported with pass or fail and counts (no file content is printed):
  rfc3161     each RFC 3161 reply verifies against its data file (openssl ts -verify -data ... -CAfile ...); its time
              is read from the reply. A receipt counts as timestamped if at least one reply verifies.
  ots         each OpenTimestamps proof commits to the SHA-256 of its data file (the digest in the proof header), and
              is classed 'complete' (a Bitcoin block-header attestation is present) or 'pending'. Receipts named in
              require_ots_complete must be complete (coordinator: the first receipt's proof is upgraded before the
              first reading). A log of 'ots verify' run on the cluster can be attached and is recorded by hash.
  order       the latest verified time of each receipt is no later than the earliest verified time of the next one
              in 'order' (first receipt <= v2.4a receipt <= second receipt).
  bytes       every line "SHA-256  name" of each receipt's data file names bytes that exist: a file under the
              listing root, or a path at a commit of the repository ('git:<commit>'); listings whose name ends in
              _digest.txt are checked in turn against their folder (digest_roots).
  deposit     every file of the first receipt other than the arXiv files is in the deposit archive, byte-identical to
              the public commit.
  coverage    the second receipt's list names the SHA-256 of the input manifest in use and of the registered-analysis
              manifest in use.
  rules       every repository file of the registered-analysis manifest has its registered SHA-256 at the pushed
              commit (or the installed tree): replacing any registered rule or verdict rule between the two receipts
              fails here even if the predictions and the first receipt are unchanged (fixture of section 1.6 step 5).
  push        the dated note at the pushed commit contains the manifest SHA-256.
  no_read     no read-log entry of a registered (real) reading is earlier than the second receipt.
  osf         the anonymous link was opened without login and shows no identity (manual; recorded, not blocking).

python -I verify_receipts.py --config CONFIG.json --out VR.json
CONFIG: {"repo", "receipts": [{"name", "data", "tsr": [{"tsa", "path", "ca", "untrusted"}], "ots", "ots_verify_log",
          "listing_roots": {prefix: dir | "git:<commit>"}, "digest_roots": {name: dir}}],
         "order": [names], "require_ots_complete": [names], "deposit": {"zip", "prefix", "commit", "receipt"},
         "second": name, "manifest", "registered_manifest", "rules_commit" | null, "install_root",
         "push": {"commit", "note_path"}, "read_log", "osf_link_checked": bool}
"""
import argparse
import csv
import datetime as dt
import hashlib
import json
import re
import subprocess
import sys
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import v24d_common as C  # noqa: E402

SCRIPT_SHA = C.sha256_file(Path(__file__))
OTS_MAGIC = b"\x00OpenTimestamps\x00\x00Proof\x00\xbf\x89\xe2\xe8\x84\xe8\x92\x94"
OTS_BITCOIN = bytes.fromhex("0588960d73d71901")
OTS_PENDING = bytes.fromhex("83dfe30d2ef90c8e")
REGISTERED_READERS = ("analysis/run_registered.py", "checks/finite_check.py", "checks/blind_keys.py")


def git_bytes(repo, commit, rel):
    r = subprocess.run(["git", "-C", str(repo), "show", f"{commit}:{rel}"], capture_output=True)
    return r.stdout if r.returncode == 0 else None


def rfc3161(data, tsr, ca, untrusted=None):
    """(verified, time or None, detail). The data is passed as its SHA-256 (-digest) and the other files through an
    ASCII temporary folder, because openssl on Windows cannot open paths with non-ASCII characters."""
    import shutil
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        def asc(p, n):
            q = Path(td) / n; shutil.copyfile(p, q); return str(q)
        dg = hashlib.sha256(Path(data).read_bytes()).hexdigest()
        tsr_a = asc(tsr, "reply.tsr")
        cmd = ["openssl", "ts", "-verify", "-digest", dg, "-in", tsr_a, "-CAfile", asc(ca, "ca.pem")]
        if untrusted:
            cmd += ["-untrusted", asc(untrusted, "untrusted.pem")]
        v = subprocess.run(cmd, capture_output=True, text=True)
        rep = subprocess.run(["openssl", "ts", "-reply", "-in", tsr_a, "-text"], capture_output=True, text=True)
    ok = "Verification: OK" in v.stdout
    m = re.search(r"Time stamp: (\w{3} +\d+ \d\d:\d\d:\d\d(?:\.\d+)? \d{4}) GMT", rep.stdout)
    t = None
    if m:
        s = re.sub(r"\.\d+", "", m.group(1))
        t = dt.datetime.strptime(" ".join(s.split()), "%b %d %H:%M:%S %Y").replace(tzinfo=dt.timezone.utc)
    return ok, t, ("OK" if ok else (v.stderr.strip().splitlines() or ["failed"])[-1][:160])


def ots_status(data, ots):
    raw = Path(ots).read_bytes()
    if not raw.startswith(OTS_MAGIC) or len(raw) < len(OTS_MAGIC) + 34 or raw[len(OTS_MAGIC) + 1] != 0x08:
        return False, "not an OpenTimestamps SHA-256 proof"
    dg = raw[len(OTS_MAGIC) + 2:len(OTS_MAGIC) + 34]
    if dg != hashlib.sha256(Path(data).read_bytes()).digest():
        return False, "the proof commits to another digest"
    return True, "complete" if OTS_BITCOIN in raw else ("pending" if OTS_PENDING in raw else "no attestation")


def listing(path):
    out = []
    for ln in Path(path).read_text(encoding="utf-8").splitlines():
        if ln.strip() and not ln.startswith("#"):
            sha, name = ln.split("  ", 1)
            out.append((sha.strip(), name.strip()))
    return out


def resolve(repo, roots, name, base):
    pre = max((p for p in roots if name.startswith(p)), key=len, default=None)
    if pre is None:
        p = Path(base) / name
        return p.read_bytes() if p.is_file() else None
    root, rest = roots[pre], name[len(pre):]
    if root.startswith("git:"):
        return git_bytes(repo, root[4:], rest)
    p = Path(root) / rest
    return p.read_bytes() if p.is_file() else None


def check_listing(repo, data, roots, digest_roots, seen=None):
    """(n listed, problems)"""
    seen = seen or set()
    n, probs = 0, []
    for sha, name in listing(data):
        n += 1
        b = resolve(repo, roots, name, Path(data).parent)
        if b is None:
            probs.append(f"{name}: not found"); continue
        if hashlib.sha256(b).hexdigest() != sha:
            probs.append(f"{name}: SHA-256 differs"); continue
        if name in digest_roots and name not in seen:
            seen.add(name)
            m, p2 = check_listing(repo, Path(data).parent / name, {"": digest_roots[name]}, digest_roots, seen)
            n += m; probs += [f"{name} -> {x}" for x in p2]
    return n, probs


def verify(cfg):
    repo = cfg.get("repo")
    checks, times = [], {}

    def add(name, ok, detail, blocking=True):
        checks.append({"check": name, "pass": bool(ok), "detail": detail, "blocking": blocking})
    by = {r["name"]: r for r in cfg["receipts"]}
    for r in cfg["receipts"]:
        vt = []
        for t in r.get("tsr", []):
            if not Path(t["path"]).is_file():
                add(f"rfc3161 {r['name']} {t['tsa']}", False, "reply file missing", blocking=False); continue
            ok, tm, det = rfc3161(r["data"], t["path"], t["ca"], t.get("untrusted"))
            add(f"rfc3161 {r['name']} {t['tsa']}", ok, f"{det}; time {tm.isoformat() if tm else None}", blocking=False)
            if ok and tm:
                vt.append(tm)
        add(f"rfc3161 {r['name']} (at least one authority)", bool(vt), f"{len(vt)} verified repl(ies)")
        times[r["name"]] = vt
        if r.get("ots"):
            ok, st = ots_status(r["data"], r["ots"])
            need = r["name"] in cfg.get("require_ots_complete", [])
            add(f"ots {r['name']}", ok and (st == "complete" or not need), st + ("" if not need else "; complete proof required"))
            if r.get("ots_verify_log"):
                add(f"ots verify log {r['name']}", True, f"sha256 {C.sha256_file(r['ots_verify_log'])}", blocking=False)
        n, probs = check_listing(repo, r["data"], r.get("listing_roots", {}), r.get("digest_roots", {}))
        add(f"bytes {r['name']}", not probs, f"{n} listed, {len(probs)} problem(s)" + (f": {probs[:5]}" if probs else ""))
    order = cfg.get("order", [])
    for x, y in zip(order, order[1:]):
        ok = bool(times.get(x)) and bool(times.get(y)) and max(times[x]) <= min(times[y])
        add(f"order {x} <= {y}", ok, f"{max(times[x]).isoformat() if times.get(x) else None} <= "
                                     f"{min(times[y]).isoformat() if times.get(y) else None}")
    dep = cfg.get("deposit")
    if dep:
        z = zipfile.ZipFile(dep["zip"])
        members = {i.filename[len(dep["prefix"]):]: i.filename for i in z.infolist() if i.filename.startswith(dep["prefix"])
                   and not i.is_dir()}
        probs, n = [], 0
        for sha, name in listing(by[dep["receipt"]]["data"]):
            if name.startswith("arXiv/"):
                continue
            n += 1
            gb = git_bytes(repo, dep["commit"], name)
            if name not in members:
                probs.append(f"{name}: not in the deposit"); continue
            zb = z.read(members[name])
            if gb is None or zb != gb or hashlib.sha256(zb).hexdigest() != sha:
                probs.append(f"{name}: deposit differs from the commit or the receipt")
        add("deposit = commit", not probs, f"{n} files compared, {len(probs)} problem(s)" + (f": {probs[:5]}" if probs else ""))
    sec = by[cfg["second"]]
    lst = dict((name, sha) for sha, name in listing(sec["data"]))
    msha, rsha = C.sha256_file(cfg["manifest"]), C.sha256_file(cfg["registered_manifest"])
    add("coverage manifest", lst.get("manifest_v2freeze.json") == msha, "input manifest in use is the one certified")
    add("coverage registered-analysis manifest", lst.get("registered_analysis_manifest.tsv") == rsha,
        "registered-analysis manifest in use is the one certified")
    probs, n = [], 0
    for row in csv.DictReader((ln for ln in open(cfg["registered_manifest"], encoding="utf-8") if not ln.startswith("#")),
                              delimiter="\t"):
        if row["location"] != "repo":
            continue
        n += 1
        if cfg.get("rules_commit"):
            b = git_bytes(repo, cfg["rules_commit"], row["path"])
        else:
            p = Path(cfg["install_root"]) / row["path"]
            b = p.read_bytes() if p.is_file() else None
        if b is None or hashlib.sha256(b).hexdigest() != row["sha256"]:
            probs.append(row["path"])
    add("rules unchanged", not probs, f"{n} registered files, {len(probs)} changed or missing" + (f": {probs[:5]}" if probs else ""))
    if cfg.get("push"):
        nb = git_bytes(repo, cfg["push"]["commit"], cfg["push"]["note_path"])
        add("push note names the manifest", nb is not None and msha in nb.decode("utf-8", "replace"),
            f"note {cfg['push']['note_path']} at {cfg['push']['commit'][:12]}")
    else:
        add("push note names the manifest", False, "no push record given")
    t2 = min(times[cfg["second"]]) if times.get(cfg["second"]) else None
    early = 0
    if cfg.get("read_log") and Path(cfg["read_log"]).is_file():
        for ln in open(cfg["read_log"], encoding="utf-8"):
            if not ln.strip():
                continue
            e = json.loads(ln)
            real = any(e.get("script", "").startswith(s) for s in REGISTERED_READERS) and "refused" not in e.get("status", "") \
                and not e.get("run_id", "").startswith("synthetic")
            if real and (t2 is None or C.parse_time(e["time"]) <= t2):
                early += 1
    add("no registered reading before the second receipt", t2 is not None and early == 0, f"{early} early entries")
    add("osf anonymous link", bool(cfg.get("osf_link_checked")), "checked by hand" if cfg.get("osf_link_checked")
        else "not yet checked", blocking=False)
    ok = all(c["pass"] for c in checks if c["blocking"])
    return {"schema": "VR/1", "pass": ok, "verified_at": C.iso(C.now_et()), "script_sha256": SCRIPT_SHA,
            "manifest_sha256": msha, "registered_manifest_sha256": rsha,
            "receipt_times": {k: [t.isoformat() for t in v] for k, v in times.items()}, "checks": checks}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    cfg = json.loads(Path(a.config).read_text(encoding="utf-8"))
    res = verify(cfg)
    res["config_sha256"] = C.sha256_file(a.config)
    Path(a.out).write_text(json.dumps(res, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    for c in res["checks"]:
        print(f"{'PASS' if c['pass'] else 'FAIL'}{'' if c['blocking'] else ' (report)'}  {c['check']}: {c['detail']}")
    print(f"verification {'PASSES' if res['pass'] else 'FAILS'}; record {a.out}")
    return 0 if res["pass"] else 2


if __name__ == "__main__":
    sys.exit(main())
