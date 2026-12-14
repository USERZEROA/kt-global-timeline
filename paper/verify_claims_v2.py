"""Check of the final paper's v2 numbers (Addendum v2.2, section 8.6, l.600 and l.602; work item A07; decision log
item 13: a new file, the v1 verify_claims.py is unchanged).

FAIL if
  (1) a number in the text is neither produced by a macro of numbers_v2.tex nor on the whitelist: years (1900-2099),
      section, table, figure, appendix, rule, item and addendum numbers, the values of analysis/registered_params.yaml
      (with their thousands, percent and point forms), and an optional allowlist file (one number per line, with the
      reason after '#');
  (2) a \\v... macro used in the text is not defined in numbers_v2.tex;
  (3) an item of the registration completeness table of verdicts.json has neither a location nor a reason;
  (4) the title (l.391, l.595; fix F8): every \\title{...} of the text must be \\title{\\vTitle}, or a literal title equal
      to the title of verdicts.json ("Any other title is a departure"); the \\vTitle of numbers_v2.tex must be that title;
  (5) the allowlist (decision log A-24 as decided by the coordinator): it may hold only numbers that are not results,
      i.e. page numbers, citation numbers and counts of the registration tables. Each line is
      '<number>  # <category>: <reason>' with category page, citation or registration_count; a number that is signed,
      has a decimal part or an exponent, or has no category, is result-like and fails. The file is frozen before the
      manifest hash: --allow needs --allow-sha256 <the SHA-256 committed with Addendum v2.4>, and a different file fails.
Comments, \\label, \\ref, \\cite, \\url, \\href, \\includegraphics, environment names, macro definitions and the
arguments of \\input are removed before numbers are read.

python -I paper/verify_claims_v2.py --tex main.tex [--tex more.tex] --numbers numbers_v2.tex --verdicts verdicts.json
    [--params analysis/registered_params.yaml] [--allow allow.txt --allow-sha256 <hex>]
"""
import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "analysis"))
import params as P   # noqa: E402

NUM_RE = re.compile(r"(?<![A-Za-z0-9.\\])[-+\u2212]?\d[\d,]*(?:\.\d+)?")
STRIP = [r"(?<!\\)%.*", r"\\(?:label|ref|eqref|cref|Cref|autoref|pageref|cite[a-z]*|url|input|include|includegraphics"
         r"|bibliography|bibliographystyle|usepackage|documentclass)\s*(?:\[[^\]]*\])*\s*\{[^}]*\}",
         r"\\href\{[^}]*\}", r"\\(?:begin|end)\{[^}]*\}(?:\{[^}]*\})?", r"\\(?:re)?newcommand\{[^}]*\}(?:\[\d\])?\{.*\}",
         r"\\v[A-Za-z]+", r"\\[a-zA-Z]+\*?(?:\[[^\]]*\])?", r"\[[0-9.]+(?:cm|pt|em|ex|in|mm)\]"]
CONTEXT = re.compile(r"(?:Section|Sections|Sec\.|section|sections|Table|Tables|Figure|Figures|Fig\.|Appendix|Appendices|"
                     r"rule|rules|Rule|item|items|Item|Addendum|Addenda|v|H|X|T|C|step|Step|Eq\.|Equation|tasks|task|"
                     r"page|pages|arXiv)[\s~]*$")


def param_numbers(params_path=None):
    """every numeric leaf of registered_params.yaml in the forms the text can use"""
    out = set()

    def walk(x):
        if isinstance(x, bool):
            return
        if isinstance(x, (int, float)):
            for v in (x, 100 * x if abs(x) < 1 else None):
                if v is None:
                    continue
                v = round(v, 10)
                out.update({repr(v), f"{v:g}", f"{v:,}", f"{v:,g}"})
                if float(v).is_integer():
                    out.update({str(int(v)), f"{int(v):,}"})
        elif isinstance(x, dict):
            for y in x.values():
                walk(y)
        elif isinstance(x, list):
            for y in x:
                walk(y)
    walk(P.load_params(params_path))
    return out


def defined_macros(numbers_tex):
    return set(re.findall(r"\\newcommand\{(\\v[A-Za-z]+)\}", numbers_tex))


def check_tex(text, defined, allowed):
    """list of (line, problem)"""
    probs = []
    for i, line in enumerate(text.splitlines(), 1):
        for m in re.findall(r"\\v[A-Za-z]+", re.sub(r"(?<!\\)%.*", "", line)):
            if m not in defined and not line.lstrip().startswith("\\newcommand"):
                probs.append((i, f"undefined macro {m}"))
        s = line
        for rx in STRIP:
            s = re.sub(rx, " ", s)
        for m in NUM_RE.finditer(s):
            tok = m.group(0).lstrip("+-\u2212")
            raw = tok.rstrip(",")
            if CONTEXT.search(s[:m.start()]):
                continue
            if re.fullmatch(r"(19|20)\d\d", raw):
                continue
            if raw in allowed or raw.replace(",", "") in allowed:
                continue
            probs.append((i, f"number {m.group(0)!r} not from a macro or the whitelist"))
    return probs


ALLOW_CATEGORIES = ("page", "citation", "registration_count")
ALLOW_LINE = re.compile(r"^\s*(\S+)\s*#\s*([a-z_]+)\s*:\s*(\S.*)$")


def read_allowlist(path, sha256):
    """(numbers, problems) of the allowlist (A-24): non-result numbers only, frozen by its SHA-256"""
    raw = Path(path).read_bytes()
    probs = []
    if sha256 is None:
        probs.append("allowlist given without --allow-sha256 (it is frozen before the manifest hash)")
    elif hashlib.sha256(raw).hexdigest() != sha256.lower():
        probs.append(f"allowlist SHA-256 {hashlib.sha256(raw).hexdigest()} is not the frozen {sha256}")
    nums = set()
    for i, ln in enumerate(raw.decode("utf-8").splitlines(), 1):
        if not ln.strip() or ln.lstrip().startswith("#"):
            continue
        m = ALLOW_LINE.match(ln)
        if not m:
            probs.append(f"allowlist line {i}: no '# <category>: <reason>' ({ln.strip()!r})")
            continue
        v, cat = m.group(1), m.group(2)
        if cat not in ALLOW_CATEGORIES:
            probs.append(f"allowlist line {i}: category {cat!r} is not one of {ALLOW_CATEGORIES}")
        elif not re.fullmatch(r"\d{1,3}(?:,\d{3})*|\d+", v):
            probs.append(f"allowlist line {i}: {v!r} is result-like (signed, decimal or exponent); only page, citation "
                         f"and registration-table counts may be listed")
        else:
            nums.add(v)
    return nums, probs


TITLE_RE = re.compile(r"\\title\s*(?:\[[^\]]*\])?\s*\{((?:[^{}]|\{[^{}]*\})*)\}")


def norm_title(t):
    return " ".join(t.replace("\\\\", " ").split())


def check_title(texts, numbers_tex, S5):
    """fix F8: \\title{\\vTitle}, or a literal equal to the S5 title; the \\vTitle macro must hold the S5 title"""
    want = S5.get("title", {}).get("title")
    probs = []
    if not want:
        return ["verdicts.json has no title"]
    for name, txt in texts:
        for t in TITLE_RE.findall(re.sub(r"(?<!\\)%.*", "", txt)):
            if t.strip() == "\\vTitle":
                continue
            if norm_title(t) != norm_title(want):
                probs.append(f"{name}: title {t.strip()!r} is neither \\vTitle nor the title of verdicts.json ({want!r}); "
                             f"any other title is a departure (l.391)")
    m = re.search(r"\\newcommand\{\\vTitle\}\{([^}]*)\}", numbers_tex)
    if m and norm_title(m.group(1).replace("\\_", "_")) != norm_title(want):
        probs.append(f"numbers_v2.tex: \\vTitle is {m.group(1)!r}, not the title of verdicts.json")
    return probs


def check_completeness(S5):
    return [r["item"] for r in S5.get("completeness", []) if not (r.get("location") or r.get("reason_not_run"))]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--tex", action="append", required=True)
    ap.add_argument("--numbers", required=True)
    ap.add_argument("--verdicts", required=True)
    ap.add_argument("--params", default=None)
    ap.add_argument("--allow", default=None)
    ap.add_argument("--allow-sha256", default=None)
    a = ap.parse_args(argv)
    numbers_tex = Path(a.numbers).read_text(encoding="utf-8")
    defined = defined_macros(numbers_tex)
    allowed = param_numbers(a.params)
    fails = []
    if a.allow:
        nums, probs = read_allowlist(a.allow, a.allow_sha256)
        allowed |= nums
        fails += [f"allowlist: {p}" for p in probs]
    texts = [(t, Path(t).read_text(encoding="utf-8")) for t in a.tex]
    for t, txt in texts:
        for ln, p in check_tex(txt, defined, allowed):
            fails.append(f"{t}:{ln}: {p}")
    S5 = json.loads(Path(a.verdicts).read_text(encoding="utf-8"))
    fails += [f"title: {p}" for p in check_title(texts, numbers_tex, S5)]
    for item in check_completeness(S5):
        fails.append(f"completeness: {item} has neither a location nor a reason")
    for f in fails:
        print("FAIL", f)
    print("PASS" if not fails else f"FAIL ({len(fails)})")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
