"""The two input tables of the registered-analysis manifest (checks/registered_manifest.py build --extra-hashes and
--by-description; Addendum v2.2 section 1.6 step 5 and section 8.6). Package D, item D10.

by-description   One row per item registered by description only, labelled as section 8.6 requires ("registered by
                 description; code committed after the first v2 reading"): the secondary analyses and reading rules of
                 registration/v24_t2_items.tsv (each with the line of Addendum v2.2 that registers it), the readings of
                 X1-X8 with the bound +-m, and the rules of Addendum v2.5 that Addendum v2.4 section 7 lists (1, 2, 4, 8, 9,
                 10), each with its heading in Addendum v2.5.
extra-hashes     The code that runs on the cluster and is not a file of this repository, hashed where it is installed
                 (kit-relative paths; no host name): the Addendum v2.3 tools N1-N8, N11, N12 and the v2.3b queue tools
                 (checked against the SHA-256 stamped in Addendum v2.3 and v2.3b: a difference stops the table), the writer
                 scripts of the prediction files, the installed receipts of v2.4a, v2.4a-2 and v2.4b, the cluster run
                 definitions (capture, record chain, section 13.2 refits, X1 retry), the sealing tool, and the records that
                 the manifest job and the binding read (V2_FREEZE record, capture record, ledger at capture, X1 supplement
                 manifest).

python -I checks/ram_inputs.py by-description --repo R --out registration/ram_by_description.tsv
python -I checks/ram_inputs.py extra-hashes --kit K --out registration/ram_extra_hashes.tsv      (on the cluster)
"""
import argparse
import csv
import hashlib
import re
import sys
from pathlib import Path

LABEL_86 = "registered by description; code committed after the first v2 reading"
V25_RULES = (1, 2, 4, 8, 9, 10)                     # Addendum v2.4 section 7, last row

# (kit-relative path, kind, SHA-256 stamped in an addendum or "", note)
EXTRA = [
    ("p1x_dev/splits/make_resalt_split.py", "script", "b13433f2718099603ee0c2c340e7a05b0e7fa2a1fcf2c9debadfab86ad9c2c60", "v2.3 N1"),
    ("p1x_dev/splits/make_gt_fixedT.py", "script", "45c3b82cd1df660cb2deae2602e526a98e5b21718134c86d49f7a7d72ac2343c", "v2.3 N2"),
    ("p1x_dev/splits/make_min2.py", "script", "64b43e99aeb61528379a50ba55902d8303df784fa727639e0bd1e211e660fbe4", "v2.3 N3"),
    ("p1x_dev/splits/make_early_select.py", "script", "3f23db11a0b27b1aa927ce26e698e05565819b62d3d14b314a23a84f76dfc92d", "v2.3 N4"),
    ("p1x_dev/ours/kt17_mkc.py", "script", "81e8b50ec846f35acb1e6adca169d15d0df366037a27ce4449f56cd12827b428", "v2.3 N5"),
    ("p1x_dev/ours/kt17_tune_q.py", "script", "f1eb46ea4ed5ec5ccf0b4062d57501da3f622012db58db50c18424fc9ba41234", "v2.3 N6"),
    ("p1x_dev/checks/n24_invariants.py", "script", "8015c5e5d7b562329a3eb47f741d59614606ba62e506470fb6fd9aa20a642f1e", "v2.3 N8"),
    ("p1x_dev/p1n/p1x_queue.py", "script", "be83241331f5cd9ab17f6504391ff39c2c5759a209f25e0452159b15695ad785", "v2.3 N11"),
    ("p1x_dev/p1n/p1x_add_config.py", "script", "1d1ff8e2a3c720fd58c540d2a52aa74eab0d8f0d7d8add5bd6f0cc8a340370e2", "v2.3 N12"),
    ("p1x_dev/checks/test_p1x_splits.py", "fixture", "bba7ae9de13376d10165993c0b1f3db0a31ad1015d0604b93be58306fb0f10b2", "v2.3 test"),
    ("p1x_dev/checks/test_p1x_train.py", "fixture", "8d5159ba46738a037ba6a40d06d2971d919f3bef74bb7738f0b317d24247468e", "v2.3 test"),
    ("p1x_dev/p1n/p1x_queue_v23b.py", "script", "816f86559ba6cf85fd68d6362143f3d1d8c48826fdf64ef02cfad12ab66dd20b", "v2.3b"),
    ("p1x_dev/p1n/p1x_select_valid.py", "script", "012283c750667e59904a7accb02900a8b0a05ca8c847df234be456511d645d78", "v2.3b"),
    ("p1x_dev/p1n/p1x_stage2_wq.sh", "script", "958e0979412bd0c7152f2185bb5564d88c8a184511e3b779822075c027bf9c53", "v2.3b"),
    ("p1x_dev/checks/test_p1x_analysis.py", "fixture", "005407b4864c659b0d044181bff7561d9bd8dec708846450be5901d57e779217", "v2.3c test"),
    ("p1n/queue_h5_cokt.py", "script", "82a34d5526f652359b8d4e7d04a8e6c6e814a5c987a040cdbe66e81c87a5a3d5", "v2.3 section on X7"),
    ("ours/kt25_bestlrplus.py", "script", "027f079e6afdad954f3105282489c3981a747089c64bf2f16458cdcbba029dc5", "writer: Best-LR+"),
    ("ours/kt25_bestlrplus_fix.py", "script", "", "writer: section 13.2 refits"),
    ("ours/kt17_plugin.py", "script", "", "writer: AKT, qDKT, simpleKT, sparseKT"),
    ("ours/kt17_more.py", "script", "", "writer: DKT, SAKT, DTransformer"),
    ("ours/kt17_backoff.py", "script", "", "writer: qdktb"),
    ("ours/kt17_cokt.py", "script", "", "writer: CoKT"),
    ("ours/kt17_tune.py", "script", "", "writer: retuned runs"),
    ("ours/kt17_tune_q.py", "script", "", "writer: p1x tuneq (installed copy of N6)"),
    ("ours/kt17_mkc.py", "script", "", "writer: p1x mkc (installed copy of N5)"),
    ("ours/kt12b_generic.py", "script", "", "writer: probe"),
    ("ours/kt1_gbdt.py", "script", "", "imported by Best-LR+ and the probe"),
    ("ours/kt7_semantic.py", "script", "", "imported by the probe"),
    ("ours/kt8_rich.py", "script", "", "imported by Best-LR+ and the probe"),
    ("ours/kt9_rich2.py", "script", "", "imported by the probe"),
    ("ours/kt14_pairs2.py", "script", "", "probe feature code"),
    ("pykt-toolkit/pykt/datasets/que_data_loader.py", "script", "", "pyKT question-level loader of the kt17 wrappers"),
    ("p1n/make_pg_learner_folds.py", "script", "", "PG arm builder"),
    ("p1n/v24a/receipt_v24a_manifest.txt", "receipt", "", "installed v2.4a code"),
    ("p1n/v24a2/receipt_v24a2_manifest.txt", "receipt", "", "installed v2.4a-2 code"),
    ("p1n/v24a2/cluster/refit132.sbatch", "run_definition", "", "section 13.2 refits"),
    ("p1n/v24b/receipt_v24b_manifest.txt", "receipt", "", "installed v2.4b code (manifest job)"),
    ("p1n/freeze/freeze_capture.sbatch", "run_definition", "", "V2_FREEZE capture"),
    ("p1n/freeze/record_chain.sbatch", "run_definition", "", "freeze record chain"),
    ("p1n/x1retry/x1_bestlr_retry.sbatch", "run_definition", "f6d6126ec48002ee6b6cbf79ea30fc08731061cca3407674564323e7e4e0e827",
     "X1 retry, section 4.2(b)"),
    ("p1n/x1retry/capture_addendum.py", "script", "e072b04063b0ee445724517d67bfafdb466a577b296735c671a552eff3cb1407",
     "X1 supplementary capture"),
    ("p1n/v22_prepush/seal_v2_outputs.py", "script", "b4e9a91fa6413003de32719ee0ed6c673c8289be923df2dfd705d1d77f9f1cc9", "sealing tool"),
    ("p1n/freeze/V2_FREEZE.json", "record", "f22e90330e3c5f2257c74938a7e1e8578269a1c92b4f1189e39597c89e20c89c", "freeze record"),
    ("p1n/freeze/snapshot_V2FREEZE/capture_record.tsv", "record", "41b38f22a30ea4882dd35d139063bf06dad5be153f1221d9729995ad288c5dd4",
     "capture record"),
    ("p1n/freeze/snapshot_V2FREEZE/blind_ledger_at_capture.jsonl", "record",
     "5ae3b0f14c50eabe6e2007f9e195ac5a127d33e248a05f50383844f900ecbe5c", "write-time ledger at capture"),
    ("p1n/freeze/supplements/x1_retry/supplement_manifest.json", "record",
     "392219c38aba13a63a53710d68eb37174a06e24184ba742fb765a41fe13ff1e5", "X1 supplement manifest"),
]
COLS_X = ("path", "kind", "sha256", "version", "note")
COLS_D = ("item", "label", "note")


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def write(path, cols, rows, head):
    with open(path, "w", newline="", encoding="utf-8") as fh:
        fh.write(head)
        w = csv.DictWriter(fh, cols, delimiter="\t", lineterminator="\n"); w.writeheader(); w.writerows(rows)
    print(f"{path}: {len(rows)} rows, SHA-256 {sha(path)}")


def by_description(a):
    repo = Path(a.repo)
    rows = []
    t2 = list(csv.DictReader(open(repo / "registration/v24_t2_items.tsv", encoding="utf-8"), delimiter="\t"))
    for r in t2:
        name = f"secondary analysis {r['item']}" if r["kind"] == "secondary" else f"rule {r['item']} of section 7"
        rows.append({"item": f"Addendum v2.2 {name}", "label": LABEL_86, "note": f"registered at {r['registered_at']}"})
    rows.append({"item": "Readings of X1-X8 with the bound +-m (Addendum v2.3; Addendum v2.2 section 13)", "label": LABEL_86,
                 "note": "Addendum v2.4 section 7"})
    v25 = (repo / "ADDENDUM_v2_5.md").read_text(encoding="utf-8")
    for n in V25_RULES:
        m = re.search(rf"^## {n}\. (.+)$", v25, flags=re.M)
        if not m:
            raise SystemExit(f"Addendum v2.5 has no section {n}")
        rows.append({"item": f"Addendum v2.5 section {n}: {m.group(1).strip()}", "label": LABEL_86,
                     "note": "Addendum v2.4 section 7"})
    write(a.out, COLS_D, rows, "# Items registered by description only (Addendum v2.2 section 8.6), for registered_manifest.py "
                               "build --by-description; written by checks/ram_inputs.py.\n")
    return 0


def extra_hashes(a):
    kit = Path(a.kit)
    rows, bad = [], []
    for rel, kind, want, note in EXTRA:
        p = kit / rel
        if not p.is_file():
            bad.append(f"missing {rel}"); continue
        h = sha(p)
        if want and h != want:
            bad.append(f"{rel}: {h[:12]} differs from the stamped {want[:12]}")
        rows.append({"path": rel, "kind": kind, "sha256": h, "version": "stamped" if want else "installed", "note": note})
    if bad:
        raise SystemExit("stop: " + "; ".join(bad))
    write(a.out, COLS_X, rows, "# Cluster files in force (kit-relative paths), for registered_manifest.py build --extra-hashes; "
                               "written by checks/ram_inputs.py; stamped hashes checked.\n")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("by-description"); p.add_argument("--repo", required=True); p.add_argument("--out", required=True)
    p = sub.add_parser("extra-hashes"); p.add_argument("--kit", required=True); p.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    return by_description(a) if a.cmd == "by-description" else extra_hashes(a)


if __name__ == "__main__":
    sys.exit(main())
