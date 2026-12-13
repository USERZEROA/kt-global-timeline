"""Write-time attestation of prediction files (Addendum v2.2, section 4.2(d); interface S7 of the v2.4 work plan). Code of
Addendum v2.4a.

From the push of Addendum v2.2 (2026-12-13 07:56:55 US Eastern), the process that writes a prediction file, or a step
of the same job run immediately after it, checks that the number of scores equals the independently expected number
of targets and that every value is finite, and records the outcome, the version of the check, the identity of the fit
and the SHA-256 of the written bytes in the blind ledger, which receives nothing else. A fold whose attestation fails
is a failed run under section 4.2(a).

What is checked. The written bytes are read once; their SHA-256 is computed and the array is parsed from the same
bytes, so the attested hash is that of the checked content. The array must have the layout of every writer of this
study, shape (4, n) with rows (row, position, score, label), and a floating dtype; n must equal the number of
expected targets that expected_keys.py generates from the split file the writer read (kind and fold as below); every
value must be finite. Nothing else is computed: no key is compared with the expected keys (section 9.6, item 6: no
check of the keys of real prediction files before V2_FREEZE), no score is summarised, and nothing of the content is
printed. The output line gives PASS or FAIL, the file, n, the expected n, whether all values are finite and the SHA-256.

The job step. 'run' wraps one training command of the queue or of a CPU batch job:
    python -I write_attest.py run --kit K --ledger L [--name TASK] -- kt17_more.py ../pykt-toolkit <ds> <model> <f> ...
It derives, from the command line alone, the prediction files the command will write (fit_outputs below, from the
sources of the writers: kt17_plugin/more/backoff/tune/tune_q/mkc.py l.375-378 and the like, kt17_cokt.py l.65 and
l.480-483, kt25_bestlrplus.py l.211, l.241, l.247), runs the command with the same interpreter in the same working
directory, and, if it exits with 0, attests each of those files. A file that is missing or was not rewritten by this
run fails. The exit code is the command's if it is not 0; otherwise 0 if every attestation passes and 3 if one fails,
so the queue worker moves the task to failed/. After V2_FREEZE (a record written by freeze_time.py exists) a command
whose outputs lie under a registered output root is refused with exit code 4 before it starts: post-freeze runs are
written to new paths (section 5.5; freeze_time.py redirect).

Version of Addendum v2.4a-2: Best-LR+ commands may also call kt25_bestlrplus_fix.py (the --fix_setting/--fix_C refits
of section 13.2), which writes the same names; the tag follows the cluster copy that wrote the fits (027f079e, l.208-211):
TS_SHIFT unset means "0" (suffix _ts0), and NO_TS=1 adds _nots.

python -I write_attest.py run --kit K --ledger L [--name NAME] [--freeze-record F] -- <script> <args...>
python -I write_attest.py attest --kit K --ledger L --pred P --csv SPLIT_CSV --kind test|test_window|valid [--fold f]
                                 --fit JSON
python -I write_attest.py outputs --kit K -- <script> <args...>        (dry run: the files a command would write)
"""
import argparse
import datetime as dt
import hashlib
import io
import json
import os
import socket
import subprocess
import sys
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import expected_keys as EK  # noqa: E402

ET = ZoneInfo("America/New_York")
PUSH_V22 = dt.datetime(2026, 12, 13, 7, 56, 55, tzinfo=ET)    # push of Addendum v2.2: the rule starts here
KT17 = {"kt17_plugin.py", "kt17_more.py", "kt17_backoff.py", "kt17_tune.py", "kt17_tune_q.py", "kt17_mkc.py"}
BASES = ["assist2017", "algebra2005", "assist2009", "nips_task34", "ednet", "assist2012", "bridge2algebra2006", "xes3g5m",
         "junyi2015", "slepemapy"]


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


CHECK_VERSION = sha256_file(Path(__file__))
EXPECTED_KEYS_VERSION = sha256_file(HERE / "expected_keys.py")


def now_et():
    return dt.datetime.now(tz=ET)


def split_ds(ds):
    for b in sorted(BASES, key=len, reverse=True):
        if ds == b:
            return b, "std"
        if ds.startswith(b + "_"):
            return b, ds[len(b) + 1:]
    return tuple(ds.split("_", 1)) if "_" in ds else (ds, "std")


def _arg(tokens, name, default=None, n=1):
    if name in tokens:
        i = tokens.index(name)
        return tokens[i + 1:i + 1 + n] if n > 1 else tokens[i + 1]
    return default


def _seed_of(tag, seed_arg):
    import re
    m = re.search(r"_s(\d)(?:$|_)", tag or "")
    if m:
        return int(m.group(1))
    return 0 if seed_arg in (None, "42") else int(seed_arg)


def _identity(script, ds, model, fold, tag, seed_arg, kind):
    base, arm = split_ds(ds)
    q = next((arm[i:i + 2] for i in range(len(arm) - 1) if arm[i:i + 2].isdigit()), "70")
    r = arm if arm.startswith("r") and arm[1:3].isdigit() else ""
    return {"benchmark": base, "dataset": ds, "arm": arm, "q": q, "model": model, "fold": int(fold), "seed": _seed_of(tag, seed_arg),
            "R": r, "tag": tag, "kind": kind, "script": script}


def fit_outputs(tokens, cwd):
    """[(identity, prediction path, split csv, kind, fold)] that the command writes, from its command line alone"""
    tokens = list(tokens)
    script = os.path.basename(tokens[0]); args = tokens[1:]
    cwd = Path(cwd)
    out = []
    if script in KT17 or script == "kt17_cokt.py":
        if "--save_pred" not in args:
            return out
        repo = (cwd / args[0]).resolve()
        if script == "kt17_cokt.py":
            ds, fold = args[1], args[2]; model = "cokt"; prior = "none"
            tag = (_arg(args, "--tag", "") or "") + ("" if _arg(args, "--peer_mode", "causal") == "causal" else "_official")
        else:
            ds, model, fold = args[1], args[2], args[3]
            prior = _arg(args, "--prior")
            if prior is None:
                prior = "none" if (script == "kt17_mkc.py" and ("--kc_expand" in args or "--no_test" in args)) else "ig"
            tag = _arg(args, "--tag", "") or ""
        examples = repo / "examples"                    # the wrappers chdir there before reading dpath and writing --out
        out_dir = Path(_arg(args, "--out", str(Path(tokens[0]).resolve().parent / "kt_results")))
        out_dir = out_dir if out_dir.is_absolute() else (examples / out_dir)
        dc = json.load(open(repo / "configs" / "data_config.json"))[ds]
        dpath = Path(dc["dpath"]); dpath = dpath if dpath.is_absolute() else (examples / dpath)
        splits = ("valid",) if (script == "kt17_mkc.py" and "--no_test" in args) else ("valid", "test")
        for sp in splits:
            csvf = dpath / (dc["train_valid_file_quelevel"] if sp == "valid" else dc["test_file_quelevel"])
            name = f"{ds}_cokt_none{tag}_{sp}_fold{fold}.npy" if script == "kt17_cokt.py" else \
                f"{ds}_{model}_{prior}{tag}_{sp}_fold{fold}.npy"
            out.append((_identity(script, ds, model, fold, tag, _arg(args, "--seed"), sp), out_dir / "plugin_pred" / name, csvf, sp,
                        int(fold)))
    elif script in ("kt25_bestlrplus.py", "kt25_bestlrplus_fix.py"):
        data_dir, ds = Path(args[0]), args[1]
        data_dir = data_dir if data_dir.is_absolute() else cwd / data_dir
        folds = [0, 1, 2, 3, 4]
        if "--folds" in args:
            i = args.index("--folds") + 1; folds = []
            while i < len(args) and not args[i].startswith("--"):
                folds.append(int(args[i])); i += 1
        kinds = (_arg(args, "--kinds", "test,test_window")).replace(":", ",").split(",")
        out_dir = Path(_arg(args, "--out", str(Path(tokens[0]).resolve().parent / "kt_results")))
        out_dir = out_dir if out_dir.is_absolute() else cwd / out_dir
        mode = os.environ.get("TS_SHIFT", "0")          # as the cluster copy 027f079e reads it (l.208)
        tag = f"{ds}_question_bestlrplus{'' if mode == '3' else '_ts' + mode}{'_nots' if os.environ.get('NO_TS') == '1' else ''}"
        for f in folds:
            out.append((_identity(script, ds, "bestlrplus", f, "", None, "valid"), out_dir / f"{tag}_valid_fold{f}.npy",
                        data_dir / ds / "train_valid_sequences_quelevel.csv", "valid", f))
            for k in kinds:
                out.append((_identity(script, ds, "bestlrplus", f, "", None, k), out_dir / f"{tag}_{k}_fold{f}.npy",
                            data_dir / ds / f"{k}_sequences_quelevel.csv", k, f))
    else:
        raise SystemExit(f"write_attest: no output rule for {script}")
    return out


def read_header(path):
    """shape and dtype from the .npy header, without loading the array (section 1.3(a))"""
    with open(path, "rb") as fh:
        ver = np.lib.format.read_magic(fh)
        shape, fortran, dtype = (np.lib.format.read_array_header_1_0(fh) if ver == (1, 0)
                                 else np.lib.format.read_array_header_2_0(fh))
    return tuple(shape), np.dtype(dtype)


def attest_bytes(raw, n_expected):
    """(n_scores, finite_all, pass, sha256, reason) of the written bytes"""
    sha = hashlib.sha256(raw).hexdigest()
    try:
        A = np.load(io.BytesIO(raw), allow_pickle=False)
    except Exception as e:     # truncated or not an array
        return None, False, False, sha, f"unreadable ({type(e).__name__})"
    if A.ndim != 2 or A.shape[0] != 4 or A.dtype.kind != "f":
        return None, False, False, sha, f"layout {A.shape} {A.dtype} is not (4, n) float"
    n = int(A.shape[1])
    fin = bool(np.isfinite(A).all())
    ok = fin and n == int(n_expected)
    reason = "" if ok else ("count differs from the expected number of targets" if n != int(n_expected) else "non-finite value")
    del A
    return n, fin, ok, sha, reason


def _rel(path, kit):
    try:
        return Path(path).resolve().relative_to(Path(kit).resolve()).as_posix()
    except ValueError:
        return str(Path(path).resolve())


def append_ledger(ledger, rec):
    line = json.dumps(rec, sort_keys=True) + "\n"
    Path(ledger).parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(ledger, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644)
    try:
        try:
            import fcntl
            fcntl.lockf(fd, fcntl.LOCK_EX)
        except ImportError:
            pass
        os.write(fd, line.encode())
        os.fsync(fd)
    finally:
        os.close(fd)


def attest_file(kit, ledger, pred, csv_path, kind, fold, fit, name="", written_after=None):
    pred = Path(pred)
    rec = {"file": _rel(pred, kit), "fit": fit, "check_version_sha256": CHECK_VERSION,
           "expected_keys_sha256": EXPECTED_KEYS_VERSION, "split_file": _rel(csv_path, kit),
           "job_id": os.environ.get("SLURM_JOB_ID", ""), "task": name, "host": socket.gethostname()}
    n_exp = EK.expected_count(csv_path, kind, fold if kind == "valid" else None, "all")
    rec["n_expected"] = n_exp
    if not pred.exists():
        rec.update({"n_scores": None, "finite_all": False, "pass": False, "sha256": None, "reason": "missing"})
    elif written_after is not None and pred.stat().st_mtime_ns <= written_after:
        rec.update({"n_scores": None, "finite_all": False, "pass": False, "sha256": None,
                    "reason": "not rewritten by this run"})
    else:
        raw = pred.read_bytes()
        n, fin, ok, sha, reason = attest_bytes(raw, n_exp)
        rec.update({"n_scores": n, "finite_all": fin, "pass": ok, "sha256": sha, "reason": reason,
                    "size": len(raw), "mtime_ns": pred.stat().st_mtime_ns})
    rec["time"] = now_et().isoformat(timespec="seconds")
    append_ledger(ledger, rec)
    print(f"ATTEST {'PASS' if rec['pass'] else 'FAIL'} {rec['file']} n={rec['n_scores']} expected={n_exp} "
          f"finite={rec['finite_all']} sha256={rec['sha256']}" + (f" ({rec['reason']})" if rec["reason"] else ""), flush=True)
    return rec


def default_freeze_record(kit):
    return Path(kit) / "p1n" / "freeze" / "V2_FREEZE.json"


def cmd_run(a, rest):
    if not rest:
        raise SystemExit("run: no command after --")
    cwd = Path.cwd()
    outs = fit_outputs(rest, cwd)
    fr = Path(a.freeze_record) if a.freeze_record else default_freeze_record(a.kit)
    if fr.exists():
        import freeze_time as FT
        bad = [str(p) for _i, p, _c, _k, _f in outs if FT.under_registered_root(p, a.kit)]
        if bad:
            print(f"refused: V2_FREEZE is recorded ({fr}); this command would write under a registered output root: "
                  f"{bad[0]} ... ({len(bad)} files). Redirect it with freeze_time.py redirect.", flush=True)
            return 4
    before = {str(p): (p.stat().st_mtime_ns if p.exists() else -1) for _i, p, _c, _k, _f in outs}
    t_start = now_et().isoformat(timespec="seconds")
    print(f"write_attest: job step around [{' '.join(rest)}], {len(outs)} prediction files expected, start {t_start}", flush=True)
    rc = subprocess.call([sys.executable, "-I", "-X", "utf8"] + list(rest), cwd=str(cwd))
    if rc != 0:
        print(f"write_attest: command exited with {rc}; nothing attested (failed run, section 4.2(a))", flush=True)
        return rc
    ok = True
    for ident, p, csvf, kind, fold in outs:
        rec = attest_file(a.kit, a.ledger, p, csvf, kind, fold, ident, a.name, written_after=before[str(p)])
        ok &= rec["pass"]
    if not ok:
        print("write_attest: ATTESTATION FAILED (failed run under section 4.2(a))", flush=True)
        return 3
    return 0


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    rest = []
    if "--" in argv:
        i = argv.index("--"); rest = argv[i + 1:]; argv = argv[:i]
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("run"); p.add_argument("--kit", required=True); p.add_argument("--ledger", required=True)
    p.add_argument("--name", default=""); p.add_argument("--freeze-record", default="")
    p = sub.add_parser("attest"); p.add_argument("--kit", required=True); p.add_argument("--ledger", required=True)
    p.add_argument("--pred", required=True); p.add_argument("--csv", required=True); p.add_argument("--kind", required=True)
    p.add_argument("--fold", type=int); p.add_argument("--fit", required=True); p.add_argument("--name", default="")
    p = sub.add_parser("outputs"); p.add_argument("--kit", required=True)
    a = ap.parse_args(argv)
    if a.cmd == "run":
        return cmd_run(a, rest)
    if a.cmd == "attest":
        rec = attest_file(a.kit, a.ledger, a.pred, a.csv, a.kind, a.fold, json.loads(a.fit), a.name)
        return 0 if rec["pass"] else 3
    for ident, p, csvf, kind, fold in fit_outputs(rest, Path.cwd()):
        print(f"{kind}\t{fold}\t{p}\t{csvf}\t{json.dumps(ident, sort_keys=True)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
