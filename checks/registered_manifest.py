"""Final registered-analysis manifest and the bundle of the second receipt (Addendum v2.2, section 1.6 steps 5-6 and
criteria; section 8.6 labels; section 5.6 recorded times). Code of Addendum v2.4b, item D10.

build   Lists, file by file with version and SHA-256, every addendum, script, parameter file, verdict generator,
        fixture, run definition, registration table, section 12 result table and ledger in force (default patterns
        below, or --spec), the cluster-only code given with its hashes (--extra-hashes: the code of the Addendum v2.3
        series N1-N12, p1x_foldboot.py, p1x_shadow_kit.py, p1x_newexp.py and the installed copies), and the items
        registered by description only, each with the label of section 8.6 (--by-description). For a committed
        file the SHA-256 is that of the committed bytes (git show HEAD:path), which the public commit serves and the
        cluster installs; an uncommitted file is hashed as it is on disk and marked 'uncommitted'. Columns: location
        (repo | cluster | description), path, kind, version (commit of the last change in the repository, or
        'uncommitted'), sha256, status ('code' or the section 8.6 label), note.
receipt Writes the second-receipt bundle into --out: copies of the files it covers, receipt1_digest.txt (SHA-256 and
        path of every file of the first receipt folder, sorted; the SHA-256 of this listing is "the digest of the
        first receipt"), an optional digest listing of the v2.4a receipt, and receipt2_manifest.txt, one line
        "SHA-256  name" per covered file: the input manifest, the binding, the p1x sub-manifest, the post-freeze list,
        the manifest job record, the first-receipt digest, the v2.4a receipt digest and the registered-analysis
        manifest. Then an RFC 3161 query over receipt2_manifest.txt (openssl ts -query -sha256 -cert; the query holds
        the hash and a nonce only).
stamp   Sends one RFC 3161 query to a timestamp authority with curl (DigiCert or FreeTSA) and verifies the reply with
        openssl. Only the query, i.e. a hash and a nonce, leaves the machine.
OTS     OpenTimestamps runs on the cluster (the Windows client cannot install it): copy receipt2_manifest.txt alone to
        a temporary folder and run
          ${OTS:-ots} stamp receipt2_manifest.txt
        (OTS: the OpenTimestamps client of the cluster environment, from the environment; default 'ots' on PATH)
        which submits only the SHA-256 (with a random nonce) to the calendars; copy the .ots file back. Upgrade later
        with 'ots upgrade' and keep the pending proof: save the upgraded proof under a new name, because the bytes of
        every receipt file are certified by the next receipt and must stay as they were.

Files of a receipt folder must never be changed after the receipt that certifies them; a later proof is a new file.

python -I registered_manifest.py build --repo R --out RAM.tsv [--spec SPEC.tsv] [--extra-hashes X.tsv]
                                       [--by-description D.tsv]
python -I registered_manifest.py receipt --manifest-dir DIR --receipt1 DIR --ram RAM.tsv --out DIR [--receipt-v24a DIR]
python -I registered_manifest.py stamp --tsq Q --tsa digicert|freetsa --out TSR [--ca CA] [--untrusted TSACERT]
python -I registered_manifest.py completeness --runs registration/v24_runs.tsv --ram RAM.tsv --repo R --out DIR
                                              [--read-log LOG] [--headers GLOB ...] [--by-description D.tsv]
"""
import argparse
import csv
import fnmatch
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import v24d_common as C  # noqa: E402

SCRIPT_SHA = C.sha256_file(Path(__file__))
LABEL_86 = "registered by description; code committed after the first v2 reading"
LABELS = (LABEL_86, "exploratory")
COLS = ["location", "path", "kind", "version", "sha256", "status", "note"]
TSA_URL = {"digicert": "http://timestamp.digicert.com", "freetsa": "https://freetsa.org/tsr"}
# (pattern, kind); the first match wins; files matching no pattern are not in force and are not listed
DEFAULT_SPEC = [
    ("ADDENDUM_v2*.md", "addendum"),
    ("analysis/title_rule.py", "verdict_generator"), ("analysis/verdicts.py", "verdict_generator"),
    ("analysis/text_rules.py", "verdict_generator"), ("analysis/render_v2.py", "verdict_generator"), ("paper/gen_tables_v2.py", "verdict_generator"),
    ("paper/verify_claims_v2.py", "verdict_generator"),
    ("analysis/registered_params.yaml", "params"), ("analysis/params.py", "script"),
    ("analysis/v24_interfaces.md", "interface"),
    ("analysis/*.py", "script"), ("analysis/cluster/*/*.py", "script"), ("analysis/*.csv", "table"),
    ("checks/test_*.py", "fixture"), ("checks/fixtures_v24.py", "fixture"),
    ("checks/*.py", "script"), ("checks/*.tsv", "table"),
    ("registration/v24_runs.tsv", "run_definition"), ("registration/v24_binding_rules.tsv", "run_definition"),
    ("registration/verdicts_config_v24.json", "run_definition"),
    ("registration/verdicts_config_v24_sources.json", "run_definition"),
    ("registration/c12_results.tsv", "c12_result"), ("registration/c12/*.tsv", "c12_result"),
    ("registration/named_cells*.tsv", "ledger"), ("registration/training_table.tsv", "ledger"),
    ("registration/*.tsv", "table"), ("registration/*.txt", "table"),
    ("models/*.py", "script"), ("scripts/*.sh", "script"), ("paper/*.py", "script"), ("configs/*", "table"),
]


def read_tsv(path):
    return list(csv.DictReader((ln for ln in open(path, encoding="utf-8") if not ln.startswith("#")), delimiter="\t"))


def git(repo, *args):
    return subprocess.run(["git", "-C", str(repo)] + list(args), capture_output=True, text=True).stdout.strip()


def version_of(repo, rel):
    """commit of the last change if the working file equals the committed blob, else 'uncommitted'"""
    c = git(repo, "log", "-1", "--format=%H", "--", rel)
    if not c:
        return "uncommitted"
    blob = git(repo, "rev-parse", f"HEAD:{rel}")
    work = git(repo, "hash-object", rel)
    return c if blob and blob == work else "uncommitted"


def build(a):
    repo = Path(a.repo)
    spec = [(r["pattern"], r["kind"]) for r in read_tsv(a.spec)] if a.spec else DEFAULT_SPEC
    rows = []
    files = sorted(p.relative_to(repo).as_posix() for p in repo.rglob("*")
                   if p.is_file() and ".git" not in p.parts and "__pycache__" not in p.parts)
    for rel in files:
        kind = next((k for pat, k in spec if fnmatch.fnmatch(rel, pat) and rel.count("/") == pat.count("/")), None)
        if kind is None:
            continue
        ver = version_of(repo, rel)
        if ver == "uncommitted":
            sha = C.sha256_file(repo / rel)
        else:                         # the committed bytes (what the public commit serves; no line-ending filter)
            sha = C.sha256_bytes(subprocess.run(["git", "-C", str(repo), "show", f"HEAD:{rel}"], capture_output=True).stdout)
        rows.append({"location": "repo", "path": rel, "kind": kind, "version": ver, "sha256": sha, "status": "code",
                     "note": ""})
    for r in (read_tsv(a.extra_hashes) if a.extra_hashes else []):
        if len(r["sha256"]) != 64:
            raise SystemExit(f"extra hashes: bad SHA-256 for {r['path']}")
        rows.append({"location": "cluster", "path": r["path"], "kind": r["kind"], "version": r.get("version", ""),
                     "sha256": r["sha256"], "status": "code", "note": r.get("note", "")})
    for r in (read_tsv(a.by_description) if a.by_description else []):
        if r["label"] not in LABELS:
            raise SystemExit(f"by-description: label must be one of {LABELS}")
        rows.append({"location": "description", "path": r["item"], "kind": "by_description", "version": "",
                     "sha256": "", "status": r["label"], "note": r.get("note", "")})
    with open(a.out, "w", newline="", encoding="utf-8") as fh:
        fh.write(f"# Registered-analysis manifest (Addendum v2.2 section 1.6 step 5). Generator SHA-256 {SCRIPT_SHA}; "
                 f"repository HEAD {git(repo, 'rev-parse', 'HEAD') or 'none'}; written {C.iso(C.now_et())}.\n")
        w = csv.DictWriter(fh, COLS, delimiter="\t", lineterminator="\n"); w.writeheader(); w.writerows(rows)
    unc = sum(r["version"] == "uncommitted" for r in rows if r["location"] == "repo")
    print(f"registered-analysis manifest: {len(rows)} rows ({sum(r['location'] == 'repo' for r in rows)} repository files, "
          f"{unc} uncommitted; {sum(r['location'] == 'cluster' for r in rows)} cluster files; "
          f"{sum(r['location'] == 'description' for r in rows)} by description); SHA-256 {C.sha256_file(a.out)}")
    return rows


def digest_listing(folder, out):
    folder = Path(folder)
    lines = [f"{C.sha256_file(p)}  {p.relative_to(folder).as_posix()}"
             for p in sorted(folder.rglob("*")) if p.is_file()]
    Path(out).write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    return C.sha256_file(out)


def _ascii_run(cmd_with_files, outputs=()):
    """run openssl with its files copied through an ASCII temporary folder (openssl on Windows cannot open
    non-ASCII paths); cmd items given as ('in', path) are copied in, ('out', path) are copied back"""
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        cmd, back = [], []
        for i, x in enumerate(cmd_with_files):
            if isinstance(x, tuple):
                q = str(Path(td) / f"f{i}")
                if x[0] == "in":
                    shutil.copyfile(x[1], q)
                else:
                    back.append((q, x[1]))
                cmd.append(q)
            else:
                cmd.append(x)
        r = subprocess.run(cmd, capture_output=True, text=True)
        for q, dst in back:
            if Path(q).exists():
                shutil.copyfile(q, dst)
    return r


def write_query(digest_hex, out):
    r = _ascii_run(["openssl", "ts", "-query", "-digest", digest_hex, "-sha256", "-cert", "-out", ("out", out)])
    if r.returncode != 0 or not Path(out).exists():
        raise SystemExit(f"openssl ts -query failed: {r.stderr.strip()[:200]}")


def receipt(a):
    md, out = Path(a.manifest_dir), Path(a.out)
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} is not empty")
    out.mkdir(parents=True, exist_ok=True)
    names = ["manifest_v2freeze.json", "binding.json", "manifest_p1x.json", "manifest_postfreeze.json", "manifest_job.json"]
    for n in names:
        shutil.copyfile(md / n, out / n)
    shutil.copyfile(a.ram, out / "registered_analysis_manifest.tsv")
    digest_listing(a.receipt1, out / "receipt1_digest.txt")
    covered = names + ["receipt1_digest.txt"]
    if a.receipt_v24a:
        digest_listing(a.receipt_v24a, out / "receipt_v24a_digest.txt"); covered.append("receipt_v24a_digest.txt")
    covered.append("registered_analysis_manifest.tsv")
    body = ["# Second receipt of Addendum v2.2 (section 1.6, step 5): the input manifest and its companions, the digest",
            "# of the first receipt (and of the v2.4a receipt), and the final registered-analysis manifest.",
            "# Format: SHA-256, two spaces, file name (the files are kept next to this list)."]
    body += [f"{C.sha256_file(out / n)}  {n}" for n in covered]
    (out / "receipt2_manifest.txt").write_text("\n".join(body) + "\n", encoding="utf-8", newline="\n")
    dg = C.sha256_file(out / "receipt2_manifest.txt")
    for tsa in ("digicert", "freetsa"):
        write_query(dg, out / f"receipt2_{tsa}.tsq")
    print(f"receipt2_manifest.txt SHA-256 {C.sha256_file(out / 'receipt2_manifest.txt')}; queries written for DigiCert "
          f"and FreeTSA; OpenTimestamps on the cluster (see the module text)")


def stamp(a):
    q = Path(a.tsq)
    if q.stat().st_size > 200:          # a query is a hash, a nonce and flags; anything larger is not a query
        raise SystemExit("refused: the query file is too large to be a timestamp query")
    txt = _ascii_run(["openssl", "ts", "-query", "-in", ("in", q), "-text"])
    if txt.returncode != 0 or "Message data" not in txt.stdout:
        raise SystemExit("refused: not an RFC 3161 query")
    body = q.read_bytes()                       # the query (hash + nonce) is the only thing sent
    r = subprocess.run(["curl", "-sS", "--fail", "-H", "Content-Type: application/timestamp-query", "--data-binary",
                        "@-", TSA_URL[a.tsa]], input=body, capture_output=True)
    if r.returncode != 0:
        raise SystemExit(f"timestamp request failed: {r.stderr.decode(errors='replace').strip()[:200]}")
    Path(a.out).write_bytes(r.stdout)
    rep = _ascii_run(["openssl", "ts", "-reply", "-in", ("in", a.out), "-text"])
    print(next((ln for ln in rep.stdout.splitlines() if "Time stamp" in ln), "no time in the reply"))
    if a.ca:
        cmd = ["openssl", "ts", "-verify", "-queryfile", ("in", q), "-in", ("in", a.out), "-CAfile", ("in", a.ca)]
        if a.untrusted:
            cmd += ["-untrusted", ("in", a.untrusted)]
        v = _ascii_run(cmd)
        print("verification:", "OK" if "Verification: OK" in v.stdout else "FAILED")


COMPLETENESS_COLS = ["item", "kind", "registered_at", "script", "code_sha256", "code_version", "commit_time",
                     "first_read_time", "output", "output_sha256", "reason_not_run"]
SCORE_READERS = ("checks/finite_check.py",)          # read row 2 (finiteness only) after the manifest hash


def completeness(a):
    """Completeness registry for verdicts.py (request A-R6; section 8.6 l.602): one row per registered run of
    registration/v24_runs.tsv and per item registered by description. code_sha256 and code_version come from the
    registered-analysis manifest; commit_time from git; first_read_time is the earliest read-log line of the run with
    status ok; output and output_sha256 from the header sidecars written by analysis/run_registered.py. Location in the
    paper and whether a rule fired are package A's columns. Also writes read_log_summary.json: first_v2_reading (the
    earliest read of prediction scores: a registered run or the finiteness check) and first_registered_run."""
    import glob
    import json
    sys.path.insert(0, str(HERE.parent / "analysis"))
    import v24_schema as VS
    ram = {r["path"]: r for r in read_tsv(a.ram) if r["location"] == "repo"}
    log = []
    if a.read_log and Path(a.read_log).is_file():
        log = [json.loads(ln) for ln in open(a.read_log, encoding="utf-8") if ln.strip()]
    hdrs = {}
    for pat in a.headers or []:
        for h in glob.glob(pat, recursive=True):
            d = json.loads(Path(h).read_text(encoding="utf-8"))
            hdrs.setdefault(d["run_id"], []).append((h[:-len(".header.json")], d))
    rows = []
    for r in VS.load_runs(a.runs):
        rr = ram.get(r["script"], {})
        ver = rr.get("version", "")
        ct = git(a.repo, "show", "-s", "--format=%cI", ver) if ver and ver != "uncommitted" else ""
        reads = sorted(C.parse_time(e["time"]) for e in log if e.get("run_id") == r["run_id"] and e.get("status") == "ok")
        hs = sorted(hdrs.get(r["run_id"], []))
        rows.append({"item": r["run_id"], "kind": "run", "registered_at": r["section"], "script": r["script"],
                     "code_sha256": rr.get("sha256", ""), "code_version": ver, "commit_time": ct,
                     "first_read_time": C.iso(reads[0]) if reads else "",
                     "output": ";".join(Path(o).as_posix() for o, _d in hs),
                     "output_sha256": ";".join(d["output_sha256"] for _o, d in hs),
                     "reason_not_run": "" if hs else ("not run" if not reads else "run without an output header")})
    for r in (read_tsv(a.by_description) if a.by_description else []):
        rows.append({"item": r["item"], "kind": "by_description", "registered_at": r.get("section", ""), "script": "",
                     "code_sha256": "", "code_version": "", "commit_time": "", "first_read_time": "", "output": "",
                     "output_sha256": "", "reason_not_run": r["label"]})
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    with open(out / "completeness_registry.tsv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, COMPLETENESS_COLS, delimiter="\t", lineterminator="\n"); w.writeheader(); w.writerows(rows)
    runs = {r["item"] for r in rows if r["kind"] == "run"}
    t_run = sorted(C.parse_time(e["time"]) for e in log if e.get("run_id") in runs and e.get("status") == "ok")
    t_any = sorted(C.parse_time(e["time"]) for e in log if e.get("status") == "ok" and
                   (e.get("run_id") in runs or e.get("script") in SCORE_READERS))
    summ = {"first_v2_reading": C.iso(t_any[0]) if t_any else None, "first_registered_run": C.iso(t_run[0]) if t_run else None,
            "read_log_sha256": C.sha256_file(a.read_log) if a.read_log and Path(a.read_log).is_file() else None,
            "entries": len(log)}
    (out / "read_log_summary.json").write_text(json.dumps(summ, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    print(f"completeness registry: {len(rows)} items; first v2 reading {summ['first_v2_reading']}")
    return rows, summ


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("build"); p.add_argument("--repo", required=True); p.add_argument("--out", required=True)
    p.add_argument("--spec", default=""); p.add_argument("--extra-hashes", default=""); p.add_argument("--by-description", default="")
    p = sub.add_parser("receipt"); p.add_argument("--manifest-dir", required=True); p.add_argument("--receipt1", required=True)
    p.add_argument("--ram", required=True); p.add_argument("--out", required=True); p.add_argument("--receipt-v24a", default="")
    p = sub.add_parser("stamp"); p.add_argument("--tsq", required=True); p.add_argument("--tsa", choices=tuple(TSA_URL), required=True)
    p.add_argument("--out", required=True); p.add_argument("--ca", default=""); p.add_argument("--untrusted", default="")
    p = sub.add_parser("completeness"); p.add_argument("--runs", required=True); p.add_argument("--ram", required=True)
    p.add_argument("--repo", required=True); p.add_argument("--out", required=True); p.add_argument("--read-log", default="")
    p.add_argument("--headers", nargs="*"); p.add_argument("--by-description", default="")
    a = ap.parse_args(argv)
    {"build": build, "receipt": receipt, "stamp": stamp, "completeness": completeness}[a.cmd](a)
    return 0


if __name__ == "__main__":
    sys.exit(main())
