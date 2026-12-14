"""Shadow kit: run the registered v2.2 analysis scripts unchanged on addendum v2.3 outputs (N9; items X1, X6, X8).

  python -I p1x_shadow_kit.py <spec.json> <manifest> [<manifest> ...] <out kit>     build a shadow kit
  python -I p1x_shadow_kit.py --verify <kit> [<manifest> ...]                       re-hash every link of a built kit
  python -I p1x_shadow_kit.py --make_spec MODE [options] [--out spec.json]          write a spec (MODE below)

A shadow kit has the layout the scripts expect (ours/, ours_data/, pykt-toolkit/data/, ours_results/...). Every file in
it is a symbolic link and every directory is a real directory, so p1_rank_horizon.py, gt_analyze3.py and
pykt_fidelity.py write their outputs inside the shadow kit and never into a frozen folder. Before anything is created,
each link target is resolved, looked up in the manifest(s) and hashed. A target that is not listed, is not a regular
file, or whose SHA-256 (or size) differs from the manifest makes the build refuse (exit code 3) and nothing is
created. The kit gets shadow_manifest.json: link path, target, SHA-256, size and mtime of every link, the SHA-256 of
the spec, of each manifest and of this script. --verify re-hashes every target against shadow_manifest.json (and the
manifests, if given) before and after a run.

Spec (JSON): {"root": "<base for relative targets; default the spec's folder>",
              "links": [{"path": "<path inside the kit>", "target": "<file>"}, ...],
              "dirs": ["<directory inside the kit to create empty>", ...]}
Manifests: JSON {"root": ..., "files": [{"path", "sha256"[, "size", "mtime"]}, ...]} (relative paths against "root",
default the manifest's folder), a JSON object {"<path>": "<sha256>" or {"sha256": ...}}, or sha256sum text
("<sha256>  <path>" per line). Paths are compared after resolving symbolic links (os.path.realpath), so
/usr/xtmp/... and /usr/project/xtmp/... name the same file. A path listed twice with different SHA-256 is refused.

--make_spec modes (they only write a spec; nothing is read except the manifests and file names):
  identity --kit K                       link every regular file under K to itself (fixtures)
  rank --kit K --manifest M... --ds D[,D] [--q 70] [--extra_models ...] [--seeds 0|all] [--scripts rank,gt,fid]
       [--replace REL=TARGET ...] [--add REL=TARGET ...]
                                         every file the named scripts can read for D (code, gt_info, test and
                                         training files, prediction files of every model, arm, fold and seed) that is
                                         listed in the manifests, linked to K/REL; --replace / --add point a path to
                                         another target (a new output)
  x6 --kit K --manifest M... --selection SEL   NIPS34, p1_rank_horizon; base qDKT and qdktb of S and PG replaced by the
                                         configuration each arm selected (p1x_select_valid.py selection.json)
  x8 --kit K --manifest M... --selection SEL   NIPS34, gt_analyze3 + pykt_fidelity; sparseKT S, G and PG replaced
  x1 --kit K --manifest M... --k 1|2|3   nips_task34_rs<k>: data of the resalted split, qDKT / qdktb and Best-LR+
                                         predictions of ours_results/p1x/rs linked to the paths p1_rank_horizon reads
"""
import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

TOOL = Path(__file__).resolve()


def sha256_file(p, chunk=1 << 22):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        while True:
            b = fh.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def sha256_bytes(b):
    return hashlib.sha256(b).hexdigest()


# ------------------------------------------------------------------ manifests
class ManifestError(Exception):
    pass


def load_manifests(paths):
    """{realpath: {"sha256", "size", "listed_as", "manifest"}} and {manifest path: SHA-256 of its bytes}"""
    idx, shas = {}, {}
    for mp in paths:
        mp = Path(mp); raw = mp.read_bytes(); shas[str(mp)] = sha256_bytes(raw)
        try:
            d = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            d = None
        entries = []
        if isinstance(d, dict) and isinstance(d.get("files"), list):
            root = Path(d.get("root") or mp.parent)
            for e in d["files"]:
                entries.append((root, e["path"], e["sha256"], e.get("size")))
        elif isinstance(d, dict):
            root = Path(d.get("root") or mp.parent) if isinstance(d.get("root"), str) else mp.parent
            for k, v in d.items():
                if k == "root":
                    continue
                entries.append((root, k, v if isinstance(v, str) else v["sha256"], None if isinstance(v, str) else v.get("size")))
        else:
            for line in raw.decode("utf-8").splitlines():
                if not line.strip():
                    continue
                sha, path = line.split(None, 1)
                entries.append((mp.parent, path.strip().lstrip("*"), sha, None))
        for root, path, sha, size in entries:
            q = Path(path)
            q = q if q.is_absolute() else Path(root) / q
            key = os.path.realpath(q)
            sha = str(sha).lower()
            if key in idx and idx[key]["sha256"] != sha:
                raise ManifestError(f"{key} is listed twice with different SHA-256 ({idx[key]['manifest']}, {mp})")
            idx[key] = {"sha256": sha, "size": size, "listed_as": str(path), "manifest": str(mp)}
    return idx, shas


def check_against(idx, path):
    """resolve path, check it is a listed regular file with the listed SHA-256; returns (realpath, sha, size, mtime)"""
    real = os.path.realpath(path)
    if not os.path.isfile(real):
        raise ManifestError(f"not a regular file: {path}")
    m = idx.get(real)
    if m is None:
        raise ManifestError(f"not in any manifest: {real}")
    h = sha256_file(real)
    if h != m["sha256"]:
        raise ManifestError(f"SHA-256 differs from the manifest: {real} ({h[:16]}... vs {m['sha256'][:16]}...)")
    st = os.stat(real)
    if m["size"] is not None and int(m["size"]) != st.st_size:
        raise ManifestError(f"size differs from the manifest: {real}")
    return real, h, st.st_size, st.st_mtime


# ------------------------------------------------------------------ build and verify
def _safe_rel(rel):
    p = Path(rel)
    if p.is_absolute() or ".." in p.parts or str(rel) in ("", "."):
        raise ManifestError(f"link path must be relative and inside the kit: {rel}")
    return p


def build(spec_path, manifest_paths, out):
    spec_raw = Path(spec_path).read_bytes(); spec = json.loads(spec_raw.decode("utf-8"))
    root = Path(spec.get("root") or Path(spec_path).resolve().parent)
    out = Path(out)
    errors, plan, seen = [], [], set()
    try:
        idx, mshas = load_manifests(manifest_paths)
    except (ManifestError, OSError, KeyError, ValueError) as e:
        return _refuse([f"manifest: {e}"])
    if not manifest_paths:
        errors.append("no manifest given")
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        errors.append(f"output kit exists and is not empty: {out}")
    for e in spec.get("links", []):
        try:
            rel = _safe_rel(e["path"])
            if str(rel) in seen:
                raise ManifestError(f"link path given twice: {rel}")
            seen.add(str(rel))
            tgt = Path(e["target"]); tgt = tgt if tgt.is_absolute() else root / tgt
            real, h, size, mtime = check_against(idx, tgt)
            plan.append((rel, real, h, size, mtime))
        except (ManifestError, KeyError) as ex:
            errors.append(f"{e.get('path')}: {ex}")
    dirs = []
    for d in spec.get("dirs", []):
        try:
            dirs.append(_safe_rel(d))
        except ManifestError as ex:
            errors.append(str(ex))
    if errors:
        return _refuse(errors)
    out.mkdir(parents=True, exist_ok=True)
    for d in dirs:
        (out / d).mkdir(parents=True, exist_ok=True)
    for rel, real, h, size, mtime in plan:
        (out / rel).parent.mkdir(parents=True, exist_ok=True)
        os.symlink(real, out / rel)
    sm = {"created": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "tool": {"path": str(TOOL), "sha256": sha256_file(TOOL)},
          "spec": {"path": str(Path(spec_path).resolve()), "sha256": sha256_bytes(spec_raw)},
          "manifests": [{"path": str(Path(p).resolve()), "sha256": s} for p, s in mshas.items()],
          "dirs": [str(d) for d in dirs],
          "files": [{"path": str(rel), "target": real, "sha256": h, "size": size, "mtime": mtime} for rel, real, h, size, mtime in plan]}
    json.dump(sm, open(out / "shadow_manifest.json", "w"), indent=1)
    print(f"shadow kit {out}: {len(plan)} links, {len(dirs)} empty directories; every target listed and hashed")
    return 0


def _refuse(errors):
    print(f"REFUSED: {len(errors)} problem(s); nothing was created", file=sys.stderr)
    for e in errors[:200]:
        print("  " + e, file=sys.stderr)
    return 3


def verify(kit, manifest_paths=()):
    kit = Path(kit); sm = json.load(open(kit / "shadow_manifest.json"))
    idx = load_manifests(manifest_paths)[0] if manifest_paths else None
    bad, listed = [], set()
    for e in sm["files"]:
        link = kit / e["path"]; listed.add(e["path"])
        if not link.is_symlink() or os.readlink(link) != e["target"]:
            bad.append(f"{e['path']}: link changed"); continue
        if sha256_file(e["target"]) != e["sha256"]:
            bad.append(f"{e['path']}: target bytes changed")
        if idx is not None and (idx.get(os.path.realpath(e["target"]), {}).get("sha256") != e["sha256"]):
            bad.append(f"{e['path']}: not in the given manifests with this SHA-256")
    for dp, dn, fn in os.walk(kit):
        for f in fn:
            rel = os.path.relpath(os.path.join(dp, f), kit)
            if os.path.islink(os.path.join(dp, f)) and rel not in listed:
                bad.append(f"{rel}: link not in shadow_manifest.json")
    print(("VERIFIED" if not bad else "VERIFY FAILED") + f": {len(sm['files'])} links" + "".join("\n  " + b for b in bad[:100]))
    return 0 if not bad else 4


# ------------------------------------------------------------------ spec generators
CROSS = {"ours": "s_full", "pop_only": "pop_only", "marginal": "marginal", "bestlrplus": "bestlrplus"}
SEQ = ["akt", "simplekt", "sparsekt", "qdkt"]
FID_MODELS = ["akt", "simplekt", "sparsekt", "qdkt", "dkt", "sakt", "dtransformer"]


def arm_suffixes(q, f):
    """arm suffixes read by p1_rank_horizon (std, gt, r, p, pg-u, v) and gt_analyze3 (also pg)"""
    return ["", f"_gt{q}", f"_r{q}", f"_r{q}b", f"_r{q}c", f"_p{q}", f"_pg{q}", f"_pg{q}u", f"_v{q}f{f}"]


def rank_candidates(ds, q, models, seeds, scripts, folds=range(5)):
    """relative paths the named scripts can read for benchmark ds"""
    rel = []
    if "rank" in scripts:
        rel.append("ours/kt26_significance.py")
    rel += [f"pykt-toolkit/data/{ds}_gt{q}/gt_info.json", f"pykt-toolkit/data/{ds}_gt{q}/train_valid_sequences_quelevel.csv",
            f"ours_data/{'assist2009_asof' if ds == 'assist2009' else ds}/test_sequences_quelevel.csv",
            f"ours_data/{ds}/test_sequences_quelevel.csv"]
    if "gt" in scripts:
        rel.append(f"ours_data/{ds}/train_valid_sequences_quelevel.csv")
        rel += [f"pykt-toolkit/data/{ds}{s}/train_valid_sequences_quelevel.csv" for f in folds for s in arm_suffixes(q, f) if s]
    mods = list(models) + ([m for m in FID_MODELS if m not in models] if "fid" in scripts else [])
    for f in folds:
        for suf in arm_suffixes(q, f):
            for m in mods:
                if m == "bestlrplus":
                    rel.append(f"ours_results/gt_bestlr/{ds}{suf}_question_bestlrplus_test_fold{f}.npy")
                elif m in CROSS:
                    tag = CROSS[m]
                    rel.append(f"ours_results/{'strict' if tag == 's_full' else 'gt'}/{ds}_question_{tag}_test_fold{f}.npy" if suf == ""
                               else f"ours_results/gt/{ds}{suf}_question_{tag}_test_fold{f}.npy")
                else:
                    rel += [f"ours_results/gt/plugin_pred/{ds}{suf}_{m}_none{st}_test_fold{f}.npy" for st in seeds]
    return list(dict.fromkeys(rel))


def spec_rank(kit, manifests, dss, q="70", extra_models=(), seeds=("",), scripts=("rank",), replace=None, add=None, folds=range(5)):
    kit = Path(kit); idx = load_manifests(manifests)[0]
    models = list(CROSS) + SEQ + [m for m in extra_models if m]
    links, notes, rep = [], [], dict(replace or {})
    for ds in dss:
        for rel in rank_candidates(ds, q, models, seeds, scripts, folds):
            if rel in rep:
                continue
            real = os.path.realpath(kit / rel)
            if real in idx:
                links.append({"path": rel, "target": real})
            elif not rel.endswith(".npy") and os.path.exists(real):
                notes.append(f"exists but is not in a manifest (not linked): {rel}")
    for rel, tgt in list(rep.items()) + list((add or {}).items()):
        links.append({"path": rel, "target": str(tgt)})
    return {"root": str(kit), "links": links, "dirs": ["ours_results/p1n", "ours_results/gt"], "notes": notes,
            "made_by": {"tool": str(TOOL), "datasets": list(dss), "q": q, "models": models, "seeds": list(seeds), "scripts": list(scripts)}}


def spec_identity(kit):
    kit = Path(kit); links = []
    for dp, dn, fn in os.walk(kit):
        dn.sort()
        for f in sorted(fn):
            p = Path(dp) / f
            if p.is_file() and not p.is_symlink():
                links.append({"path": str(p.relative_to(kit)), "target": str(p.resolve())})
    return {"root": str(kit), "links": links, "dirs": []}


def _selected(sel_path, model, arm):
    s = json.load(open(sel_path))
    v = s["selected"].get(model, {}).get(arm)
    if not v:
        raise SystemExit(f"{sel_path}: no selection for {model} / {arm}; the shadow kit is not built (reading rule 6: not evaluable)")
    return v["tag"]


def spec_x6(kit, manifests, sel, ds="nips_task34", out_sub="ours_results/p1x/tuneq/plugin_pred", folds=range(5), extra_models=("dkt", "sakt", "dtransformer", "qdktb", "cokt")):
    """section 8.4: base qDKT and qdktb of S and PG replaced by each arm's selected configuration; everything else as frozen"""
    kit = Path(kit); rep = {}
    for m in ("qdkt", "qdktb"):
        for arm, suf in (("S", ""), ("PG", "_pg70u")):
            tag = _selected(sel, m, arm)
            for f in folds:
                rep[f"ours_results/gt/plugin_pred/{ds}{suf}_{m}_none_test_fold{f}.npy"] = str(kit / out_sub / f"{ds}{suf}_{m}_none{tag}_test_fold{f}.npy")
    return spec_rank(kit, manifests, [ds], "70", list(extra_models), ("",), ("rank",), rep, folds=folds)


def spec_x8(kit, manifests, sel, ds="nips_task34", out_sub="ours_results/p1x/tunesp/plugin_pred", folds=range(5), extra_models=("dkt", "sakt", "dtransformer", "qdktb", "cokt")):
    """section 10.4: sparseKT of S, G and PG replaced by the configuration selected on the S validation fold"""
    kit = Path(kit); tag = _selected(sel, "sparsekt", "S"); rep = {}
    for suf in ("", "_gt70", "_pg70u"):
        for f in folds:
            rep[f"ours_results/gt/plugin_pred/{ds}{suf}_sparsekt_none_test_fold{f}.npy"] = str(kit / out_sub / f"{ds}{suf}_sparsekt_none{tag}_test_fold{f}.npy")
    return spec_rank(kit, manifests, [ds], "70", list(extra_models), ("",), ("gt", "fid"), rep, folds=folds)


def spec_x1(kit, manifests, k, base="nips_task34", rs_root="ours_results/p1x/rs", folds=range(5)):
    """section 3.4: the resalted benchmark <base>_rs<k>; predictions of the new runs at the paths p1_rank_horizon reads"""
    kit = Path(kit); ds = f"{base}_rs{k}"; add = {}
    for suf in ("", "_pg70u"):
        for f in folds:
            for m in ("qdkt", "qdktb"):
                n = f"{ds}{suf}_{m}_none_test_fold{f}.npy"; add[f"ours_results/gt/plugin_pred/{n}"] = str(kit / rs_root / "gt" / "plugin_pred" / n)
            n = f"{ds}{suf}_question_bestlrplus_test_fold{f}.npy"; add[f"ours_results/gt_bestlr/{n}"] = str(kit / rs_root / "gt_bestlr" / n)
    sp = spec_rank(kit, manifests, [ds], "70", (), ("",), ("rank",), None, add, folds=folds)
    sp["links"] = [e for e in sp["links"] if not e["path"].endswith(".npy") or e["path"] in add]   # predictions: the new runs only
    return sp


def main(argv):
    if argv and argv[0] == "--verify":
        if len(argv) < 2:
            raise SystemExit("usage: --verify <kit> [manifest ...]")
        return verify(argv[1], argv[2:])
    if argv and argv[0] == "--make_spec":
        ap = argparse.ArgumentParser(prog="p1x_shadow_kit.py --make_spec")
        ap.add_argument("mode", choices=["identity", "rank", "x1", "x6", "x8"]); ap.add_argument("--kit", required=True)
        ap.add_argument("--manifest", action="append", default=[]); ap.add_argument("--ds", default="")
        ap.add_argument("--q", default="70"); ap.add_argument("--extra_models", default=""); ap.add_argument("--seeds", default="0", choices=["0", "all"])
        ap.add_argument("--scripts", default="rank"); ap.add_argument("--replace", action="append", default=[]); ap.add_argument("--add", action="append", default=[])
        ap.add_argument("--selection", default=""); ap.add_argument("--k", type=int, default=0); ap.add_argument("--out", default="")
        a = ap.parse_args(argv[1:])
        if a.mode == "identity":
            sp = spec_identity(a.kit)
        elif a.mode == "rank":
            sp = spec_rank(a.kit, a.manifest, [d for d in a.ds.split(",") if d], a.q, [m for m in a.extra_models.split(",") if m],
                           ("",) if a.seeds == "0" else ("", "_s1", "_s2"), tuple(a.scripts.split(",")),
                           dict(r.split("=", 1) for r in a.replace), dict(r.split("=", 1) for r in a.add))
        elif a.mode == "x6":
            sp = spec_x6(a.kit, a.manifest, a.selection)
        elif a.mode == "x8":
            sp = spec_x8(a.kit, a.manifest, a.selection)
        else:
            if a.k not in (1, 2, 3):
                raise SystemExit("x1 needs --k 1, 2 or 3")
            sp = spec_x1(a.kit, a.manifest, a.k)
        txt = json.dumps(sp, indent=1)
        if a.out:
            Path(a.out).write_text(txt + "\n")
        else:
            print(txt)
        for n in sp.get("notes", []):
            print("note: " + n, file=sys.stderr)
        return 0
    if len(argv) < 3:
        raise SystemExit(__doc__)
    return build(argv[0], argv[1:-1], argv[-1])


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
