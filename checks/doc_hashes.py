"""Check every SHA-256 that the addenda and dated notes cite against the files of this repository.

Reads the Markdown documents, finds each SHA-256 (full, or a prefix written as `abcd1234…`) and the file it belongs to
(the first path in a table row, or the nearest path before it on the same line), and classifies it:

  OK          equals the file as it is now (working tree, or the commit given with --ref)
  HISTORICAL  equals an earlier committed version of that file (the commit is named)
  MISMATCH    a row of a two-column table headed "SHA-256" whose hash is not that of the file now: the table must be refreshed
  ELSEWHERE   does not match the file it was paired with, but equals another file of this repository now
  COMMIT      a prefix of a commit ID of this repository (not a SHA-256)
  CHECK       any other citation of a file of this repository that matches neither the file now nor any committed
              version (for example a version that was timestamped but never committed); read the line and decide
  EXTERNAL    the file is not in this repository (cluster files, receipts, deposits); checked with --receipts if given
  UNPAIRED    a hash with no file on its line that matches no file of this repository

It also lists the files changed since the last commit that no hash table covers, the files whose line endings would
change at commit, and every open marker ("[AT PUSH:", "[AT AUTHOR REVIEW" and "TBD").

  python -I checks/doc_hashes.py                      report on the working tree
  python -I checks/doc_hashes.py --write              also rewrite the hash cells of MISMATCH rows (tables only)
  python -I checks/doc_hashes.py --ref HEAD           report on the committed bytes (after the commit)
  python -I checks/doc_hashes.py --receipts <dir>     also check EXTERNAL hashes against the files of a folder

Exit status: 0 if there is no MISMATCH, 1 otherwise. Documents listed in FROZEN are only read, never rewritten.
"""
import argparse
import hashlib
import os
import re
import subprocess
import sys

DOCS = ["ADDENDUM_v2_4.md", "ADDENDUM_v2_5.md", "NOTES_2026-12-13.md", "README.md", "results/README.md",
        "registration/c12/12.13_text_table.md"]
FROZEN = ["ADDENDUM_v2_4a.md"]
FULL = re.compile(r"^[0-9a-f]{64}$")
PREFIX = re.compile(r"^([0-9a-f]{6,63})(?:…|\.\.\.)$")
PATHLIKE = re.compile(r"^\.gitattributes$|^[\w.*\-]+(?:/[\w.*\-<>|]+)*\.(?:py|tsv|md|yaml|json|jsonl|sh|sbatch|txt|csv|zip|tex|tsq|tsr|ots|token)$")
TICK = re.compile(r"`([^`]+)`")
MARKERS = re.compile(r"\[AT PUSH:[^\]]*\]|\[AT AUTHOR REVIEW[^\]]*\]|\bTBD\b")


def git(repo, *args, binary=False):
    r = subprocess.run(["git", "-C", repo, *args], capture_output=True)
    if r.returncode:
        return None
    return r.stdout if binary else r.stdout.decode("utf8", "replace")


def sha(b):
    return hashlib.sha256(b).hexdigest()


class Repo:
    def __init__(self, root, ref):
        self.root, self.ref = root, ref
        self.tracked = set((git(root, "ls-files") or "").split("\n")) - {""}
        self._hist = {}
        self._names = None

    def read(self, path):
        if self.ref:
            return git(self.root, "show", f"{self.ref}:{path}", binary=True)
        p = os.path.join(self.root, path)
        if os.path.isfile(p):
            with open(p, "rb") as f:
                return f.read()
        return None

    def all_files(self):
        if self._names is None:
            if self.ref:
                names = (git(self.root, "ls-tree", "-r", "--name-only", self.ref) or "").split("\n")
            else:
                names = []
                for d, dirs, files in os.walk(self.root):
                    dirs[:] = [x for x in dirs if x != ".git"]
                    for f in files:
                        names.append(os.path.relpath(os.path.join(d, f), self.root).replace(os.sep, "/"))
            self._names = sorted(n for n in names if n)
        return self._names

    def resolve(self, token):
        """Repository paths a backticked token may name: the path itself, or every file with that base name."""
        token = token.strip()
        if self.read(token) is not None:
            return [token]
        if "/" not in token:
            return [n for n in self.all_files() if n.rsplit("/", 1)[-1] == token]
        return []

    def current_index(self):
        """sha256 -> path for every file of the repository now."""
        if not hasattr(self, "_index"):
            self._index = {}
            for n in self.all_files():
                b = self.read(n)
                if b is not None:
                    self._index.setdefault(sha(b), n)
        return self._index

    def commit_of(self, token):
        m = PREFIX.match(token)
        t = m.group(1) if m else token
        if not re.fullmatch(r"[0-9a-f]{7,40}", t):
            return None
        out = git(self.root, "rev-parse", "--quiet", "--verify", t + "^{commit}")
        return out.strip() if out else None

    def find_anywhere(self, h):
        return next((p for k, p in self.current_index().items() if matches(h, k)), None)

    def history(self, path):
        """(commit, sha256) of every committed version of path."""
        if path not in self._hist:
            out = []
            for c in (git(self.root, "log", "--all", "--format=%h", "--", path) or "").split():
                b = git(self.root, "show", f"{c}:{path}", binary=True)
                if b is not None:
                    out.append((c, sha(b)))
            self._hist[path] = out
        return self._hist[path]


def cells(line):
    return [c.strip() for c in line.strip().strip("|").split("|")]


def citations(text):
    """Yield (line number, path token or None, hash text, is_full, in_hash_table, cell_index)."""
    in_table = False
    for n, line in enumerate(text.split("\n"), 1):
        s = line.strip()
        if s.startswith("|"):
            cs = cells(s)
            if len(cs) == 2 and cs[1] == "SHA-256":
                in_table = True
                continue
            if set(s) <= set("|-: "):
                continue
            if in_table and len(cs) == 2:
                paths = [t for t in TICK.findall(cs[0]) if PATHLIKE.match(t)]
                hs = TICK.findall(cs[1])
                h = hs[0] if hs else ""
                if FULL.match(h) or PREFIX.match(h):
                    yield n, (paths[0] if paths else None), h, bool(FULL.match(h)), True
                # hashes inside the file cell ("was `abcd…`") are earlier versions of the same file
                for t in TICK.findall(cs[0]):
                    if FULL.match(t) or PREFIX.match(t):
                        yield n, (paths[0] if paths else None), t, bool(FULL.match(t)), False
                continue
        else:
            in_table = False
        last_path = None
        for t in TICK.findall(line):
            if PATHLIKE.match(t):
                last_path = t
            elif FULL.match(t) or PREFIX.match(t):
                yield n, last_path, t, bool(FULL.match(t)), False


def matches(h, full_hash):
    m = PREFIX.match(h)
    return full_hash.startswith(m.group(1)) if m else h == full_hash


def check(repo, docs, receipts, write):
    rows, mismatches = [], 0
    rewrites = {}
    receipt_hashes = {}
    if receipts:
        for f in sorted(os.listdir(receipts)):
            p = os.path.join(receipts, f)
            if os.path.isfile(p):
                with open(p, "rb") as fh:
                    receipt_hashes[sha(fh.read())] = f
    for doc in docs:
        text = repo.read(doc)
        if text is None:
            rows.append((doc, 0, "MISSING-DOC", "", "", ""))
            continue
        text = text.decode("utf8")
        for n, ptok, h, full, table in citations(text):
            if ptok is None or not repo.resolve(ptok):
                c = None if full else repo.commit_of(h)
                where = repo.find_anywhere(h)
                ext = next((v for k, v in receipt_hashes.items() if matches(h, k)), "")
                if c:
                    rows.append((doc, n, "COMMIT", ptok or "", h, c))
                elif where:
                    rows.append((doc, n, "ELSEWHERE" if ptok else "OK", ptok or "", h, where))
                elif ptok is None:
                    rows.append((doc, n, "EXTERNAL" if ext else "UNPAIRED", "", h, ("= " + ext) if ext else ""))
                else:
                    rows.append((doc, n, "EXTERNAL", ptok, h, ("= " + ext) if ext else ""))
                continue
            cands = repo.resolve(ptok)
            status, note = None, ""
            for p in cands:
                cur = sha(repo.read(p))
                if matches(h, cur):
                    status, note = "OK", p
                    break
            if status is None:
                for p in cands:
                    hit = next((c for c, hh in repo.history(p) if matches(h, hh)), None)
                    if hit:
                        status, note = "HISTORICAL", f"{p} @ {hit}"
                        break
            if status is None:
                if table and len(cands) == 1 and doc not in FROZEN:
                    cur = sha(repo.read(cands[0]))
                    status, note = "MISMATCH", f"{cands[0]} is now {cur}"
                    mismatches += 1
                    if full:
                        rewrites.setdefault(doc, []).append((n, h, cur))
                elif repo.find_anywhere(h):
                    status, note = "ELSEWHERE", repo.find_anywhere(h)
                elif repo.commit_of(h):
                    status, note = "COMMIT", repo.commit_of(h)
                elif any(matches(h, k) for k in receipt_hashes):
                    status, note = "EXTERNAL", "= " + next(v for k, v in receipt_hashes.items() if matches(h, k))
                else:
                    status, note = "CHECK", ", ".join(cands)
            rows.append((doc, n, status, ptok, h, note))
    if write:
        for doc, subs in rewrites.items():
            p = os.path.join(repo.root, doc)
            with open(p, "rb") as f:
                lines = f.read().decode("utf8").split("\n")
            for n, old, new in subs:
                lines[n - 1] = lines[n - 1].replace(f"`{old}`", f"`{new}`")
            with open(p, "wb") as f:
                f.write("\n".join(lines).encode("utf8"))
            print(f"rewrote {len(subs)} hash cell(s) in {doc}")
    return rows, mismatches


def coverage(repo, docs):
    """Changed or untracked files that no hash-table row of the documents names."""
    covered = set()
    for doc in docs:
        b = repo.read(doc)
        if b is None:
            continue
        for _, ptok, _, _, table in citations(b.decode("utf8")):
            if table and ptok:
                covered.update(repo.resolve(ptok))
    out = git(repo.root, "status", "--porcelain", "--untracked-files=all") or ""
    changed = [l[3:].strip().strip('"') for l in out.split("\n") if l.strip()]
    return [c for c in changed if c not in covered and c not in docs and c not in FROZEN]


def eol_risk(repo, paths):
    """Files whose committed bytes would differ from the working tree (git's line-ending filters)."""
    if (git(repo.root, "config", "--get", "core.autocrlf") or "").strip() not in ("input", "true"):
        return []
    risky = []
    for p in sorted(set(paths)):
        b = repo.read(p)
        if b and b"\r\n" in b:
            filtered = git(repo.root, "hash-object", "--", p)
            raw = git(repo.root, "hash-object", "--no-filters", "--", p)
            if filtered != raw:
                risky.append(p)
    return risky


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo", default=os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    ap.add_argument("--docs", nargs="*", default=DOCS + FROZEN)
    ap.add_argument("--ref", default="")
    ap.add_argument("--receipts", default="")
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--all", action="store_true", help="also print the OK and HISTORICAL lines")
    a = ap.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    if a.write and a.ref:
        ap.error("--write works on the working tree only")
    repo = Repo(a.repo, a.ref)
    rows, mism = check(repo, a.docs, a.receipts, a.write)
    if a.write and mism:
        repo = Repo(a.repo, a.ref)
        rows, mism = check(repo, a.docs, a.receipts, False)
    counts = {}
    for r in rows:
        counts[r[2]] = counts.get(r[2], 0) + 1
    print(f"source: {'commit ' + a.ref if a.ref else 'working tree'}; citations: {len(rows)}; " +
          ", ".join(f"{k} {v}" for k, v in sorted(counts.items())))
    for doc, n, st, p, h, note in rows:
        if a.all or st not in ("OK", "HISTORICAL", "COMMIT"):
            print(f"{st:10s} {doc}:{n}  {p}  {h}  {note}")
    unl = coverage(repo, [d for d in a.docs if d not in FROZEN])
    print(f"changed or untracked files without a hash-table row: {len(unl)}")
    for p in unl:
        print(f"  UNLISTED  {p}")
    cited = [r[5].split(" ")[0] for r in rows if r[2] in ("OK", "MISMATCH")]
    for p in eol_risk(repo, cited):
        print(f"  EOL       {p} has CR LF and would be stored with LF; its committed hash will differ")
    for doc in a.docs:
        b = repo.read(doc)
        if b is None:
            continue
        for n, line in enumerate(b.decode("utf8").split("\n"), 1):
            for m in MARKERS.finditer(line):
                print(f"  OPEN      {doc}:{n}  {m.group(0)[:110]}")
        print(f"  DOC       {doc}  {sha(b)}")
    return 1 if mism else 0


if __name__ == "__main__":
    sys.exit(main())
