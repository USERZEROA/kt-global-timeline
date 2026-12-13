"""Shared definitions of Addendum v2.2, section 1.1: which Paper 1 cell is outside the frozen v1 analysis, the time rule,
and the file-name patterns of every kind of output, taken from the sources of the scripts that write them.

Sources read for the patterns. Line numbers of kt17_more.py and kt17_backoff.py are those of the cluster copies (SHA-256
prefixes 663c3353, 1e6dc21e); those of kt17_plugin.py, kt17_cokt.py, kt25_bestlrplus.py and kt14_pairs2.py are those of
the repository copies in models/ (the cluster copies 2ace5719, 4c5dbfe7, 027f079e and 1040a743 write the same names):
  kt17_plugin.py      l.142 plugin_<ds>_<model>_<prior><tag>_f<fold>.json; l.146 plugin_pred/<ds>_<model>_<prior><tag>_<split>_fold<f>.npy
  kt17_more.py        l.398 audit_<ds>_<model>_f<f>.json; l.407 plugin_*.json; l.409-411 plugin_pred/*.npy (DKT, SAKT, DTransformer)
  kt17_backoff.py     l.405 audit_<ds>_<model>_f<f>.json; l.414 plugin_*.json; l.418 plugin_pred/*.npy (qdktb)
  kt17_cokt.py        l.472 audit_<ds>_cokt<tag>_f<f>.json; l.479 plugin_<ds>_cokt_none<tag>_f<f>.json; l.483 plugin_pred/<ds>_cokt_none<tag>_<split>_fold<f>.npy
  kt25_bestlrplus.py  l.211 tag <ds>_question_bestlrplus<suffix>; l.241 <tag>_valid_fold<f>.npy; l.247 <tag>_<kind>_fold<f>.npy; l.254 <tag>_summary[_f<folds>].json
  kt14_pairs2.py      l.133 tag <ds>_question_<tag>; l.271 <tag>_valid_fold<f>.npy; l.281 <tag>_<kind>_fold<f>.npy; l.286 <tag>_summary[_folds<F>].json
  logs: ours_cpu.sbatch / plug_pair.sbatch / ours_task.sbatch --output=logs/%x_%j_%N.out; queue worker logs/wq_<NAME>_<jobid>.out
"""
import datetime as dt
import re
from zoneinfo import ZoneInfo

BASES = ["assist2017", "algebra2005", "assist2009", "nips_task34", "ednet", "assist2012", "bridge2algebra2006", "xes3g5m",
         "junyi2015", "slepemapy"]
MAIN5 = ["assist2017", "algebra2005", "assist2009", "nips_task34", "ednet"]
V1_8 = MAIN5 + ["assist2012", "bridge2algebra2006", "xes3g5m"]
ORIG_SEQ = {"akt", "simplekt", "sparsekt", "qdkt"}
PROBE = {"s_full": "probe", "pop_only": "probe_pop_only", "marginal": "probe_marginal"}
NEW = {"dkt", "sakt", "dtransformer", "qdktb", "cokt"}
WRAPPER_MODELS = "akt|simplekt|sparsekt|qdkt|dkt|sakt|dtransformer|qdktb|cokt"
# arms of the frozen v1 analysis (q = 0.6, 0.7, 0.8 on the eight v1 benchmarks; school-split arms of the v1 school analysis)
V1_ARMS = {"std", "gt60", "gt70", "gt80", "r60", "r70", "r70b", "r70c", "r80", "p70", "pg70", "pg70u",
           "v70f0", "v70f1", "v70f2", "v70f3", "v70f4", "schA_grp", "schA_rnd", "sch1_grp", "sch1_rnd", "sch3_grp", "sch3_rnd"}
BESTLR_V1_ARMS = {"std", "gt70", "r70", "p70", "v70f0", "v70f1", "v70f2", "v70f3", "v70f4"}
CUTOFF = dt.datetime(2026, 12, 10, 12, 0, tzinfo=ZoneInfo("America/New_York"))
CUTOFF_EPOCH = CUTOFF.timestamp()

PATTERNS = [  # (kind, regex on the path relative to the kit, move?)
    ("plugin_json", re.compile(r"(?:^|/)plugin_(?P<ds>.+)_(?P<model>" + WRAPPER_MODELS + r")_(?P<prior>none|ig|pop_mlp|pop_lr)(?P<tag>.*)_f(?P<fold>\d+)\.json$"), True),
    ("audit_json", re.compile(r"(?:^|/)audit_(?P<ds>.+)_(?P<model>" + WRAPPER_MODELS + r")(?P<tag>.*)_f(?P<fold>\d+)\.json$"), True),
    ("prediction", re.compile(r"(?:^|/)plugin_pred/(?P<ds>.+)_(?P<model>" + WRAPPER_MODELS + r")_(?P<prior>none|ig|pop_mlp|pop_lr)(?P<tag>.*)_(?P<split>valid|test|test_window)_fold(?P<fold>\d+)\.npy$"), False),
    ("summary_json", re.compile(r"(?:^|/)(?P<ds>[^/]+?)_question_(?P<tag>[A-Za-z0-9_]+?)_summary(?:_folds(?P<folds1>\d+)|_f(?P<folds2>\d+))?\.json$"), True),
    ("prediction", re.compile(r"(?:^|/)(?P<ds>[^/]+?)_question_(?P<tag>[A-Za-z0-9_]+?)_(?P<split>valid|test|test_window)_fold(?P<fold>\d+)\.npy$"), False),
]
LOG_QUEUE = re.compile(r"^wq_(?P<name>.+)_(?P<jobid>\d+)\.out$")
LOG_BATCH = re.compile(r"^(?P<job>.+)_(?P<jobid>\d+)_(?P<node>[^_]+)\.out$")


def split_ds(ds):
    ds = ds.replace("assist2009_asof", "assist2009")
    for b in sorted(BASES, key=len, reverse=True):
        if ds == b:
            return b, "std"
        if ds.startswith(b + "_"):
            return b, ds[len(b) + 1:]
    return None, None


def seed_of(tag):
    m = re.search(r"_s(\d)(?:$|_)", tag or "")
    return int(m.group(1)) if m else 0


def v1_cell(model, base, arm, retuned=False):
    """True if the cell belongs to the frozen v1 analysis (section 1.1(a) and section 16); seeds are subject to the time rule"""
    if base not in V1_8 or retuned:
        return False
    if model in ORIG_SEQ or model in PROBE.values():
        return arm in V1_ARMS
    if model == "bestlrplus":
        return base in MAIN5 and arm in BESTLR_V1_ARMS
    return False


def v2_reason(model, base, arm, mtime, retuned=False):
    """reason a file of this cell is a v2 output (section 1.1), or None"""
    if base is None:
        return None
    if not v1_cell(model, base, arm, retuned):
        return "cell rule 1.1(a)"
    if mtime >= CUTOFF_EPOCH:
        return "time rule 1.1(b)"
    return None
