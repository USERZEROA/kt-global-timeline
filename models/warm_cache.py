"""Build pyKT question-level dataset caches (.pkl) serially for the given data_config entries, so concurrent jobs
never write the same cache file (they otherwise read truncated pickles). Existing caches in these dirs are removed
first. python -I warm_cache.py <pykt repo> <config name> ..."""
import json, os, sys
from pathlib import Path
repo = Path(sys.argv[1]).resolve(); sys.path.insert(0, str(repo)); os.chdir(repo / "examples")
from pykt.datasets.que_data_loader import KTQueDataset
c = json.load(open(repo / "configs" / "data_config.json"))
for name in sys.argv[2:]:
    dc = c[name]; d = Path(dc["dpath"])
    for p in d.glob("*.pkl"):
        p.unlink()
    kw = dict(input_type=dc["input_type"], concept_num=dc["num_c"], max_concepts=dc["max_concepts"])
    for f in range(5):
        KTQueDataset(str(d / dc["train_valid_file_quelevel"]), folds=set(range(5)) - {f}, **kw)
        KTQueDataset(str(d / dc["train_valid_file_quelevel"]), folds={f}, **kw)
    KTQueDataset(str(d / dc["test_file_quelevel"]), folds={-1}, **kw)
    KTQueDataset(str(d / dc["test_window_file_quelevel"]), folds={-1}, **kw)
    print(name, "caches built:", sorted(p.name for p in d.glob("*.pkl")), flush=True)
