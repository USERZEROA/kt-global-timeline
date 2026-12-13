"""Search patterns of the audit of earlier reads (Addendum v2.2, section 1.5), taken from the print statements of every
producing script. A scan returns counts per pattern family and never a matched line or value.

Print statements (line numbers of kt17_more.py and kt17_backoff.py from the cluster copies, of the other scripts from the
repository copies in models/ and analysis/):
  kt17_plugin.py l.124 / kt17_more.py l.383 / kt17_backoff.py l.390 / kt17_cokt.py l.460  "epoch N: valid AUC x"   (validation)
  kt17_plugin.py l.140 / kt17_more.py l.405 / kt17_backoff.py l.412 / kt17_cokt.py l.477  log(json.dumps(res)):
      one line {"dataset": ..., "valid_auc": ..., "test": {"auc": x, "acc": y, "n": n}, "test_window": {...} or null}
  kt14_pairs2.py l.283  "fold F: best round R valid AUC x | test AUC x ACC y | test_window AUC x ACC y (Ns)"
  kt14_pairs2.py l.285  print(json.dumps(summ, indent=1)): multi-line {"test": {"auc": x, "acc": y}, "test_window": {...}}
  kt25_bestlrplus.py l.249  "fold F: setting S C c valid AUC x | test AUC x ACC y | test_window AUC x ACC y"
  kt25_bestlrplus.py l.253  log(json.dumps(summ)): one line {"test": {"auc": x, "acc": y, "auc_folds": [...]}, ...}
  analysis output (gt_analyze3.py l.420, l.493; p1_rank_horizon.py "gap"; school_summary.py l.64)
Families: TEST_AUC (holdout AUC, the positive control requires one hit per log), TEST_ACC (holdout accuracy),
TEST_WINDOW (the word test_window), ANALYSIS (printed analysis statistics).
"""
import re

SINGLE = {
    "TEST_AUC": [re.compile(r'"test(?:_window)?"\s*:\s*\{\s*"auc"\s*:', re.I),
                 re.compile(r"\|\s*test(?:_window)?\s+AUC\s+[0-9.]", re.I)],
    "TEST_ACC": [re.compile(r'"test(?:_window)?"\s*:\s*\{[^}]*"acc"\s*:', re.I),
                 re.compile(r"\|\s*test(?:_window)?\s+AUC\s+\S+\s+ACC\s+[0-9.]", re.I),
                 re.compile(r"\btest(?:[ _]window)?\s+acc(?:uracy)?\b\s*[:=]?\s*[0-9.]", re.I)],
    "TEST_WINDOW": [re.compile(r"\btest_window\b")],
    "ANALYSIS": [re.compile(r"AUC x100"), re.compile(r"^\s+(?:std|r|p|pg|pgu|v|gt)-(?:gt|r|p|pg|pgu|v|std)\s+[+-]?\d+\.\d+\s+\["),
                 re.compile(r"\bgap\s+[+-]\d+\.\d+"), re.compile(r"\bgrp\s+\d+\.\d+\s+rnd\s+\d+\.\d+\s+diff\s+[+-]")],
}
# diagnostic family (not a disclosure rule): any line with 'auc' and a decimal value once validation-AUC phrases are removed
VALID_PHRASES = re.compile(r'valid(?:ation)?[ _]auc"?\s*[:=]?\s*[-+]?\d*\.?\d+(?:e[-+]?\d+)?|pop_lr prior alone: valid AUC\s*\S+', re.I)
ANY_AUC = re.compile(r"auc[^0-9\n]{0,40}\d\.\d|\d\.\d[^\n]{0,20}\bauc\b", re.I)
OPEN_BLOCK = re.compile(r'^\s*"(test|test_window)"\s*:\s*\{\s*$')
CLOSE_BLOCK = re.compile(r"^\s*\}")
ML_AUC = re.compile(r'^\s*"auc"\s*:')
ML_ACC = re.compile(r'^\s*"acc"\s*:')


def scan_lines(lines):
    """counts per family; the multi-line JSON of kt14_pairs2.py (indent=1) is followed block by block"""
    n = {k: 0 for k in SINGLE}
    n["OTHER_AUC_VALUE"] = 0
    block = None
    for line in lines:
        hit = False
        for fam, rxs in SINGLE.items():
            if any(rx.search(line) for rx in rxs):
                n[fam] += 1; hit = hit or fam in ("TEST_AUC", "ANALYSIS")
        if not hit and ANY_AUC.search(VALID_PHRASES.sub("", line)):
            n["OTHER_AUC_VALUE"] += 1
        if OPEN_BLOCK.match(line):
            block = OPEN_BLOCK.match(line).group(1)
            continue
        if block and CLOSE_BLOCK.match(line):
            block = None
            continue
        if block:
            if ML_AUC.match(line):
                n["TEST_AUC"] += 1
            if ML_ACC.match(line):
                n["TEST_ACC"] += 1
    return n


def scan_file(path):
    with open(path, errors="replace") as fh:
        return scan_lines(fh)


def self_test():
    """synthetic lines built from the print statements above, including the new-model wrappers (no v1 log exists for them)"""
    cases = [
        ('[   120s] {"dataset": "assist2017_gt70", "model": "dkt", "prior": "none", "fold": 0, "valid_auc": 0.7, '
         '"test": {"auc": 0.71, "acc": 0.7, "n": 100}, "test_window": {"auc": 0.7, "acc": 0.7, "n": 9}}', "TEST_AUC"),
        ('[   300s] {"dataset": "assist2017", "model": "cokt", "fold": 0, "valid_auc": 0.7, "test": {"auc": 0.7, "acc": 0.6, "n": 5}, "test_window": null}', "TEST_AUC"),
        ("fold 0: best round 120 valid AUC 0.7000 | test AUC 0.7100 ACC 0.6900 | test_window AUC 0.7000 ACC 0.6800 (12s)", "TEST_AUC"),
        ("[    40s] fold 2: setting d3 C 1.0 valid AUC 0.7000 | test AUC 0.7200 ACC 0.7000", "TEST_AUC"),
    ]
    ok = all(scan_lines([l])[fam] >= 1 for l, fam in cases)
    ml = ['{', ' "test": {', '  "auc": 0.7,', '  "acc": 0.6', ' },', ' "test_window": {', '  "auc": 0.7,', '  "acc": 0.6', ' }', '}']
    n = scan_lines(ml)
    ok = ok and n["TEST_AUC"] == 2 and n["TEST_ACC"] == 2
    neg = ["[    10s] epoch 3: valid AUC 0.7012", "fold 1: best round 80 valid AUC 0.6", '{"valid": {"auc": 0.7}}', "worker finished rc=0"]
    ok = ok and all(scan_lines([l])["TEST_AUC"] == 0 for l in neg)
    ana = ["\n=== synth (q=70%, T=1000); post-T test events; AUC x100; 95% two-level bootstrap (learners x replicates, B=1000)",
           "      std-gt  +1.00 [+0.50, +1.50] folds [0, 1, 2, 3, 4]", "  synth     H5 first 7 days: gap +1.00 [+0.50, +1.50] n=2000",
           "sch1 synth     folds [0, 1] grp 70.00 rnd 71.00 diff -1.00 [-1.50, -0.50]"]
    ok = ok and all(scan_lines([l])["ANALYSIS"] >= 1 for l in ana)
    return ok


if __name__ == "__main__":
    print("self-test", "PASS" if self_test() else "FAIL")
