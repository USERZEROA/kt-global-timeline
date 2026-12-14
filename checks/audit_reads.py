"""Audit of earlier reads (Addendum v2.2, section 1.5). Code of Addendum v2.4b, item D07. It runs once the manifest
hash is committed (the window ends there) and before the first reading (decision log item 15). Its output is a hit
list with the file, the time and the cell of each hit and never a value, the channel coverage table of Appendix A,
and counts. It never prints, stores or returns a matched line.

scan     Channels come from a JSON config; each channel is a list of path patterns and a type:
           jsonl_transcript  coding-agent session transcripts and agent event logs (Claude Code, Codex): every JSON line
                             is a record; its text fields are scanned line by line; the time is the record's
                             'timestamp' (else the file's modification time)
           text              shell histories, monitoring output, queue and job logs, working notes; the time is the
                             file's modification time (an upper bound of the time of the line)
           access_log        access metadata (TSV: time, process, path): a read of a prediction file by a process that
                             is not a permitted writer, reader or manifest process is a hit with disclosure
                             'undetermined'; a channel without access metadata is reported as unobservable for silent
                             reads
         Patterns are those of checks/audit_patterns.py (frozen with Addendum v2.2): the families TEST_AUC and TEST_ACC
         (holdout metrics, single-line and the multi-line JSON blocks of kt14_pairs2.py) and ANALYSIS (printed
         analysis statistics) are hits; TEST_WINDOW alone and validation metrics are not. One hit is counted per
         record (transcript) or line group and cell, whatever the number of matching lines, so a disclosure of test
         accuracy alone counts once for its cell in single-line and multi-line form. Disclosure: the channel's class
         ('disclosed' for transcripts, event logs, monitoring output shown to agents and working notes; 'generated'
         for job logs that only the writing process wrote), and 'generated' for any file under a sealed root
         (an output written only to the sealed destination counts as generated, not disclosed).
         Cell: the dataset tag (benchmark and arm), model, fold and seed found in the matching record or line group
         (JSON fields "dataset", "model", "fold", or tokens such as assist2017_gt70 and the model names); hypothesis
         families from registration/named_cells.tsv. A hit whose cell cannot be identified keeps empty cell fields
         and family 'other' with pattern suffix ':cell_unidentified'.
poscontrol-recount
         Recounts the denominator of the positive control by job (r31 stats-PC4): printed a test metric / exited
         before scoring as shown independently by the scheduler's exit status / unknown, and checks 4,952 + 118 =
         5,070 against poscontrol_v1.tsv.
v2-before
         Lists by name and time only the v2 cells (not frozen v1 cells, checks/v2_rules.py) with a completed batch job
         that ended before Addendum v2 was committed (2026-12-10 14:41 US Eastern); queue tasks are listed with the
         end of their worker job as an upper bound, or as undetermined.

python -I audit_reads.py scan --config C.json --out DIR
python -I audit_reads.py poscontrol-recount --poscontrol poscontrol_v1.tsv --jobs jobs.tsv --out DIR
python -I audit_reads.py v2-before --design design_cells.tsv --jobs jobs.tsv --out DIR [--before ISO]
"""
import argparse
import csv
import datetime as dt
import glob
import json
import os
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "analysis"))
import audit_patterns as AP  # noqa: E402
import v24d_common as C  # noqa: E402
import v24_io  # noqa: E402
import v24_schema as VS  # noqa: E402

SCRIPT_SHA = C.sha256_file(Path(__file__))
HIT_FAMILIES = ("TEST_AUC", "TEST_ACC", "ANALYSIS")
NB, NA = r"(?<![A-Za-z0-9])", r"(?![A-Za-z0-9])"          # '_' separates tokens in file and dataset names
DS_RX = re.compile(NB + r"(" + "|".join(sorted(VS.BENCHMARKS, key=len, reverse=True)) +
                   r"|fx[0-9a-z]*)(?:_(gt\d\d|pg\d\du|pg\d\d|r\d\d[bc]?|lp\d\d|p\d\d|v\d\df\d))?" + NA)
MODEL_RX = re.compile(NB + r"(" + "|".join(sorted(set(VS.MODELS) | {"probe", "s_full"}, key=len, reverse=True)) + r")" + NA)
FOLD_RX = re.compile(r'(?:"fold"\s*:\s*|' + NB + r'fold[ _]?)(\d)' + NA)
SEED_RX = re.compile(r"_s([12])" + NA)
PRED_RX = re.compile(r"_(test_window|test|valid)_fold\d+\.npy$")
V2_COMMIT = dt.datetime(2026, 12, 10, 14, 41, tzinfo=C.ET)


# ------------------------------------------------------------------ line groups
def families_of(lines):
    """set of hit families in a group of lines (single-line patterns and the multi-line JSON blocks)"""
    n = AP.scan_lines(lines)
    return {f for f in HIT_FAMILIES if n.get(f, 0) > 0}


def cell_of(text):
    """(benchmark, model, arm, q, fold, seed) found in a text; empty strings when absent"""
    m = DS_RX.search(text)
    bench, tag = (m.group(1), m.group(2) or "std") if m else ("", "")
    mm = MODEL_RX.search(text[m.end():] if m else text) or MODEL_RX.search(text)
    model = mm.group(1) if mm else ""
    model = {"probe": "ours", "s_full": "ours"}.get(model, model)
    q = re.search(r"\d\d", tag).group(0) if tag and tag != "std" else ""
    f = FOLD_RX.search(text)
    s = SEED_RX.search(text)
    return bench, model, tag, q, (f.group(1) if f else ""), (s.group(1) if s else ("0" if bench else ""))


def load_families(named_cells):
    fam = defaultdict(set)
    if named_cells and Path(named_cells).is_file():
        for r in csv.DictReader(open(named_cells, encoding="utf-8"), delimiter="\t"):
            m = VS.MODEL_ALIASES.get(r["model"], r["model"])
            for g in r["groups"].split(","):
                if re.fullmatch(r"H[1-6]", g.strip()):
                    fam[(m, r["benchmark"], r["arm"])].add(g.strip())
    return fam


def record_texts(obj):
    """all string values of a JSON record, in order"""
    if isinstance(obj, str):
        yield obj
    elif isinstance(obj, dict):
        for k in sorted(obj):
            yield from record_texts(obj[k])
    elif isinstance(obj, list):
        for x in obj:
            yield from record_texts(x)


def record_time(obj):
    for k in ("timestamp", "time", "created_at"):
        v = obj.get(k) if isinstance(obj, dict) else None
        if isinstance(v, str):
            try:
                return C.parse_time(v)
            except ValueError:
                pass
    return None


# ------------------------------------------------------------------ scan
def groups_of_file(path, ctype):
    """yield (time or None, lines) per record (transcripts) or per block of up to 60 lines (text)"""
    if ctype == "jsonl_transcript":
        with open(path, encoding="utf-8", errors="replace") as fh:
            for ln in fh:
                try:
                    obj = json.loads(ln)
                except ValueError:
                    yield None, [ln]; continue
                lines = []
                for s in record_texts(obj):
                    lines += s.splitlines()
                yield record_time(obj), lines
    else:
        with open(path, encoding="utf-8", errors="replace") as fh:
            buf = []
            for ln in fh:
                buf.append(ln.rstrip("\n"))
                if len(buf) >= 60 and not any(AP.OPEN_BLOCK.match(x) for x in buf[-12:]):
                    yield None, buf; buf = []
            if buf:
                yield None, buf


def scan_channel(ch, start, end, sealed, fam, permitted):
    hits, cov = [], {"files": 0, "records_in_window": 0, "first": None, "last": None}
    paths = sorted({p for pat in ch["paths"] for p in glob.glob(pat, recursive=True) if Path(p).is_file()})
    for p in paths:
        mt = dt.datetime.fromtimestamp(os.stat(p).st_mtime, tz=C.ET)
        if mt < start:
            continue
        cov["files"] += 1
        if ch["type"] == "access_log":
            for r in csv.DictReader(open(p, encoding="utf-8"), delimiter="\t"):
                t = C.parse_time(r["time"])
                if not (start <= t <= end) or not PRED_RX.search(r["path"]):
                    continue
                cov["records_in_window"] += 1
                if any(x in r["process"] for x in permitted):
                    continue
                b, m, tag, q, f, s = cell_of(Path(r["path"]).name)
                hits.append({"channel": ch["name"], "file": p, "time": C.iso(t), "benchmark": b, "model": m, "arm": tag,
                             "q": q, "fold": f, "seed": s, "pattern_id": "ACCESS:prediction_file", "disclosure": "undetermined"})
            continue
        disc = "generated" if any(C.under(p, r) for r in sealed) else ch["disclosure"]
        for t, lines in groups_of_file(p, ch["type"]):
            t = t or mt
            if not (start <= t <= end):
                continue
            cov["records_in_window"] += 1
            cov["first"] = min(filter(None, [cov["first"], t])); cov["last"] = max(filter(None, [cov["last"], t]))
            fams = families_of(lines)
            if not fams:
                continue
            seen = set()
            for i, ln in enumerate(lines):          # cell of each matching line, from the line and up to 40 lines before
                if not families_of([ln]) and not (AP.ML_AUC.match(ln) or AP.ML_ACC.match(ln)):
                    continue
                ctx = "\n".join(lines[max(0, i - 40):i + 1])
                cell = cell_of(ln) if DS_RX.search(ln) else cell_of(ctx)
                seen.add(cell)
            for cell in sorted(seen or {("",) * 6}):
                b, m, tag, q, f, s = cell
                hits.append({"channel": ch["name"], "file": p, "time": C.iso(t), "benchmark": b, "model": m, "arm": tag,
                             "q": q, "fold": f, "seed": s,
                             "pattern_id": "+".join(sorted(fams)) + ("" if b else ":cell_unidentified"),
                             "disclosure": disc})
    for h in hits:
        fs = sorted(fam.get((h["model"], h["benchmark"], h["arm"]), set()))
        h["family"] = ",".join(fs) if fs else "other"
        if h["arm"]:                                  # S12 writes canonical arms; an R hit marks every R draw of the cell
            try:
                h["arm"] = v24_io.canonical_from_tag(h["arm"])[0]
            except ValueError:
                h["arm"] = "other:" + h["arm"]
    return hits, cov, len(paths)


def scan(a):
    cfg = json.loads(Path(a.config).read_text(encoding="utf-8"))
    start = C.parse_time(cfg.get("window_start", C.iso(C.WINDOW_START)))
    end = C.parse_time(cfg["window_end"])
    fam = load_families(cfg.get("named_cells"))
    sealed = cfg.get("sealed_roots", [])
    permitted = cfg.get("permitted_readers", [])
    hits, cov_rows = [], []
    for ch in cfg["channels"]:
        h, cov, n_paths = scan_channel(ch, start, end, sealed, fam, permitted)
        hits += h
        gaps = list(ch.get("gaps", []))
        if ch["type"] != "access_log" and not ch.get("access_metadata"):
            gaps.append("silent reads unobservable (no access metadata)")
        if n_paths == 0:
            gaps.append("no file matched the channel's paths")
        cov_rows.append({"channel": ch["name"], "type": ch["type"],
                         "dates": f"{C.iso(cov['first']) or ''} .. {C.iso(cov['last']) or ''}",
                         "files_scanned": cov["files"], "records_in_window": cov["records_in_window"],
                         "automatic_writes": ch.get("automatic_writes", ""), "permitted_processing": ch.get("permitted", ""),
                         "disclosure_evidence": ch["disclosure"] if ch["type"] != "access_log" else "access metadata",
                         "gaps": "; ".join(gaps), "hits": len(h)})
    for i, h in enumerate(hits, 1):
        h["hit_id"] = f"A{i:05d}"
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    with open(out / "audit_hits.tsv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, VS.AUDIT_COLUMNS, delimiter="\t", lineterminator="\n", extrasaction="ignore")
        w.writeheader(); w.writerows(hits)
    ccols = ["channel", "type", "dates", "files_scanned", "records_in_window", "automatic_writes", "permitted_processing",
             "disclosure_evidence", "gaps", "hits"]
    with open(out / "audit_coverage.tsv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, ccols, delimiter="\t", lineterminator="\n"); w.writeheader(); w.writerows(cov_rows)
    summ = {"script_sha256": SCRIPT_SHA, "patterns_sha256": C.sha256_file(HERE / "audit_patterns.py"),
            "config_sha256": C.sha256_file(a.config), "window": [C.iso(start), C.iso(end)], "hits": len(hits),
            "by_disclosure": dict(Counter(h["disclosure"] for h in hits)), "by_family": dict(Counter(h["family"] for h in hits)),
            "by_channel": dict(Counter(h["channel"] for h in hits)),
            "hits_tsv_sha256": C.sha256_file(out / "audit_hits.tsv"), "coverage_tsv_sha256": C.sha256_file(out / "audit_coverage.tsv"),
            "positive_control_self_test": AP.self_test()}
    (out / "audit_summary.json").write_text(json.dumps(summ, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({k: summ[k] for k in ("hits", "by_disclosure", "by_family", "by_channel")}, sort_keys=True))
    return summ


# ------------------------------------------------------------------ positive control and v2 cells before Addendum v2
FAILED_STATES = ("FAILED", "CANCELLED", "TIMEOUT", "OUT_OF_MEMORY", "NODE_FAIL", "PREEMPTED")


def poscontrol_recount(a):
    jobs = {r["jobid"]: r for r in csv.DictReader(open(a.jobs, encoding="utf-8"), delimiter="\t")}
    rows = list(csv.DictReader(open(a.poscontrol, encoding="utf-8"), delimiter="\t"))
    out_rows, cnt = [], Counter()
    for r in rows:
        jid = r["job"].rsplit("_", 1)[-1]
        if int(r["test_auc"]) > 0:
            cls = "printed a test metric"
        else:
            j = jobs.get(jid, {})
            ex = j.get("exit", "")
            bad = j.get("state", "").split()[0] in FAILED_STATES if j.get("state") else False
            nonzero = bool(ex) and ex.split(":")[0] not in ("0", "")
            cls = ("exited before scoring (scheduler exit status)" if (bad or nonzero) and r["group"].startswith("batch")
                   else "unknown")
        cnt[cls] += 1
        out_rows.append({"group": r["group"], "job": r["job"], "class": cls})
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    with open(out / "poscontrol_recount.tsv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, ["group", "job", "class"], delimiter="\t", lineterminator="\n"); w.writeheader(); w.writerows(out_rows)
    tot = len(rows)
    res = {"jobs": tot, "classes": dict(cnt), "registered": {"printed": 4952, "error_before_scoring": 118, "total": 5070},
           "agrees_with_registered_total": tot == 5070 and cnt["printed a test metric"] == 4952}
    (out / "poscontrol_recount.json").write_text(json.dumps(res, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(res, sort_keys=True))
    return res


def v2_before(a):
    import v2_rules as V
    before = C.parse_time(a.before) if a.before else V2_COMMIT
    jobs = {r["jobid"]: r for r in csv.DictReader(open(a.jobs, encoding="utf-8"), delimiter="\t")}
    cells = {}
    for r in csv.DictReader(open(a.design, encoding="utf-8"), delimiter="\t"):
        if r["state"] not in ("COMPLETED", "completed", "done") or V.v1_cell(r["model"], r["base"], r["arm"]):
            continue
        j = jobs.get(r["jobid"], {})
        end = C.parse_time(j["end"]) if j.get("end") and j["end"] not in ("Unknown", "None") else None
        if r["source"] == "batch":
            if end is None or end >= before:
                continue
            when, how = end, "batch job end"
        else:
            if end is not None and end < before:
                when, how = end, "upper bound (end of the queue worker job)"
            elif j.get("start") and C.parse_time(j["start"]) < before:
                when, how = None, "undetermined (the worker job spans the time of Addendum v2)"
            else:
                continue
        key = (r["model"], r["base"], r["arm"], r["seed"])
        if key not in cells or (when is not None and (cells[key][0] is None or when < cells[key][0])):
            cells[key] = (when, how)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    with open(out / "v2_cells_before_addendum_v2.tsv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh, delimiter="\t", lineterminator="\n"); w.writerow(["model", "benchmark", "arm", "seed", "first_completed", "basis"])
        for k, (t, how) in sorted(cells.items()):
            w.writerow(list(k) + [C.iso(t), how])
    print(f"v2 cells with a completed run before {C.iso(before)}: {len(cells)} (names and times only)")
    return cells


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("scan"); p.add_argument("--config", required=True); p.add_argument("--out", required=True)
    p = sub.add_parser("poscontrol-recount"); p.add_argument("--poscontrol", required=True); p.add_argument("--jobs", required=True)
    p.add_argument("--out", required=True)
    p = sub.add_parser("v2-before"); p.add_argument("--design", required=True); p.add_argument("--jobs", required=True)
    p.add_argument("--out", required=True); p.add_argument("--before", default="")
    a = ap.parse_args(argv)
    {"scan": scan, "poscontrol-recount": poscontrol_recount, "v2-before": v2_before}[a.cmd](a)
    return 0


if __name__ == "__main__":
    sys.exit(main())
