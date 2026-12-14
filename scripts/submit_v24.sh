#!/bin/bash
# Registered runs of Addendum v2.2 section 9.4 and of Addendum v2.4, read from registration/v24_runs.tsv (interface S9).
# Every run goes through the launcher analysis/run_registered.py (package D), which checks the script hashes, the receipts,
# the manifest and the binding before the script starts, sets the run's variables from v24_runs.tsv and writes the header
# sidecar of each output (sections 9.1, 9.6, 17). Launcher paths come from RAM, MANIFEST, BINDING, SNAPSHOT,
# FREEZE_RECORD, READ_LOG, WORK (and VERIFY_RECORD; SUPPLEMENT_DIR, the folder of the supplementary captures of
# registration/v24_supplements.tsv, for the runs admitted there, decision D-45).
#
#   bash scripts/submit_v24.sh <kit> --dry-run [run_id ...]     print the environment and command line of each run
#   bash scripts/submit_v24.sh <kit> --submit  [run_id ...]     submit (CPU, partition compsci), dependencies from `after`
#   bash scripts/submit_v24.sh <kit> --mc20k <run_id>           print the section 6.9 re-run of one run: the same script,
#                                                               streams and keys, every bootstrap size set to 20,000
#                                                               (argument B and V22_B / CL_B), OUT_SUFFIX + "_mc20k",
#                                                               FITDRAWS_OUT and records under the same rule (decision log 10)
# V2_FREEZE (server local time, "YYYY-mm-dd HH:MM") replaces <V2_FREEZE>; <kit> replaces <kit>. Nothing runs without it.
set -eu
KIT=${1:?kit}; MODE=${2:?mode}; shift 2
HERE=$(cd "$(dirname "$0")/.." && pwd)
PY=${PY:-python}
[ "$MODE" = "--dry-run" ] || [ "$MODE" = "--mc20k" ] || [ -n "${V2_FREEZE:-}" ] || { echo "set V2_FREEZE"; exit 2; }
"$PY" -I - "$HERE" "$KIT" "$MODE" "${V2_FREEZE:-<V2_FREEZE>}" "$@" <<'EOF'
import json, os, shlex, subprocess, sys
here, kit, mode, freeze, only = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5:]
sys.path.insert(0, here + "/analysis")
import v24_schema as S
runs = S.load_runs(here + "/registration/v24_runs.tsv")
by = {r["run_id"]: r for r in runs}
sel = [by[i] for i in only] if only else runs
MEM = {"gt_analyze3.py": "96G", "p1_rank_horizon.py": "96G", "paired_v24.py": "96G", "h5_pool.py": "8G", "pykt_fidelity.py": "16G"}
V1 = ["assist2017", "algebra2005", "assist2009", "nips_task34", "ednet", "assist2012", "bridge2algebra2006", "xes3g5m"]


def time_for(r):
    """explicit wall time (cluster rule: every job at most one day): Junyi 2015 or Slepemapy in the run 1-00:00:00,
    XES3G5M 12:00:00, every other run 6:00:00. The benchmarks of a run are ONLY_DS if set, else the eight v1 benchmarks
    plus EXTRA_DS; a run whose ID names a benchmark (V24_FITDRAWS_<ds>, V24_FITDRAWS_CL_<ds>) uses that one."""
    env = r["env"]
    ds = env["ONLY_DS"].split(",") if env.get("ONLY_DS") else V1 + [d for d in env.get("EXTRA_DS", "").split(",") if d]
    named = [d for d in V1 + ["junyi2015", "slepemapy"] if r["run_id"].endswith("_" + d)]
    if named:
        ds = named
    if not r["script"].endswith(("gt_analyze3.py", "p1_rank_horizon.py", "pykt_fidelity.py")):
        return "6:00:00"
    if {"junyi2015", "slepemapy"} & set(ds):
        return "1-00:00:00"
    if "xes3g5m" in ds:
        return "12:00:00"
    return "6:00:00"


def cmd(r, mc=False):
    env = {k: v.replace("<V2_FREEZE>", freeze) for k, v in r["env"].items()}
    argv = [a.replace("<kit>", kit) for a in r["argv"]]
    if mc:
        if r["script"].endswith("h5_pool.py"):
            if "--lead" in argv:
                argv = argv[:2] + [a + "_mc20k" for a in argv[2:]]
            else:
                argv[1] += "_mc20k"
            for k in ("H5_REF_SUFFIX",):
                if k in env:
                    env[k] += "_mc20k"
        else:
            if len(argv) >= 3 and argv[2].isdigit() and int(argv[2]) > 0:
                argv[2] = "20000"
            for k in ("V22_B", "CL_B"):
                if k in env:
                    env[k] = "20000"
            env["OUT_SUFFIX"] = env.get("OUT_SUFFIX", "") + "_mc20k"
    return env, argv


if mode == "--mc20k":
    for r in sel:
        env, argv = cmd(r, mc=True)
        print(f"MC20K_{r['run_id']}: " + " ".join(f"{k}={shlex.quote(v)}" for k, v in sorted(env.items())) +
              f" python -I {r['script']} " + " ".join(map(shlex.quote, argv)))
    sys.exit(0)
ids = {}
for r in sel:
    env, argv = cmd(r)
    L = os.environ.get
    line = (f"cd {shlex.quote(here)} && python -I analysis/run_registered.py --install-root {shlex.quote(here)} "
            f"--ram {L('RAM', '<registered_analysis_manifest.tsv>')} --runs registration/v24_runs.tsv --run-id {r['run_id']} "
            f"--manifest {L('MANIFEST', '<manifest>')} --binding {L('BINDING', '<binding.json>')} --snapshot {L('SNAPSHOT', '<snapshot>')} "
            f"--freeze-record {L('FREEZE_RECORD', '<V2_FREEZE.json>')} --read-log {L('READ_LOG', '<read_log.jsonl>')} "
            f"--work {L('WORK', '<work>')}/{r['run_id']}" + (f" --verify-record {L('VERIFY_RECORD')}" if L('VERIFY_RECORD') else "")
            + (f" --supplement-dir {L('SUPPLEMENT_DIR')}" if L('SUPPLEMENT_DIR') else ""))   # D-45: the X1 retry supplement
    if mode == "--dry-run":                    # the launcher applies the run's own variables from v24_runs.tsv
        print(f"{r['run_id']}\tafter={','.join(r['after']) or '-'}\ttime={time_for(r)}\tmem={MEM.get(r['script'].split('/')[-1], '16G')}\t{line}\n\t(script) " + " ".join(f"{k}={shlex.quote(v)}" for k, v in sorted(env.items()))
              + f" python -I {r['script']} " + " ".join(map(shlex.quote, argv)))
        continue
    if any(L(k) is None for k in ("RAM", "MANIFEST", "BINDING", "SNAPSHOT", "FREEZE_RECORD", "READ_LOG", "WORK")):
        sys.exit("set RAM, MANIFEST, BINDING, SNAPSHOT, FREEZE_RECORD, READ_LOG and WORK (and VERIFY_RECORD) for the launcher")
    dep = [ids[a] for a in r["after"] if a in ids]
    sb = ["sbatch", "--parsable", "-p", "compsci", "-c", "4", f"--mem={MEM.get(r['script'].split('/')[-1], '16G')}", f"--time={time_for(r)}",
          "-J", f"p1v24_{r['run_id']}",
          "-o", f"{kit}/logs/p1v24_{r['run_id']}_%j.out"] + ([f"--dependency=afterok:{':'.join(dep)}"] if dep else []) + ["--wrap", line]
    ids[r["run_id"]] = subprocess.run(sb, capture_output=True, text=True, check=True).stdout.strip()
    print(ids[r["run_id"]], r["run_id"])
EOF
