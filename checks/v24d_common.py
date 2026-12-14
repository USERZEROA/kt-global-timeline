"""Helpers shared by the package-D scripts of Addendum v2.4b (blinding, provenance, manifest, receipts): hashing,
US Eastern times, the read log (interface S10), and the two gates that decide whether a script may touch real
prediction files.

Gates (Addendum v2.2, sections 1.3(b), 1.4, 1.6 step 7, 9.6 item 4):
  * synthetic mode: the kit root must carry SYNTHETIC_KIT.json ({"synthetic": true}) written by a fixture, and every
    file must lie under that root. A real kit never carries the marker; the path of the real kit is refused as well.
  * registered mode: a verification record written by checks/verify_receipts.py must exist, say "pass", name the
    SHA-256 of the manifest in use, and carry a verification time that is not later than now. A real file checked at
    09:59 when the second receipt is verified at 10:00 is refused (fixture of section 1.3(b)).
Nothing in this module opens a prediction file.
"""
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
from zoneinfo import ZoneInfo

ET = ZoneInfo("America/New_York")
PUSH_V22 = dt.datetime(2026, 12, 13, 7, 56, 55, tzinfo=ET)     # push of Addendum v2.2 (section 4.2(d) starts here)
WINDOW_START = dt.datetime(2026, 12, 8, 16, 42, tzinfo=ET)       # audit window start (section 1.5)
REAL_KIT_MARKERS = ("/usr/xtmp/hy263/kt_duke",)                  # paths that are never a synthetic kit
SYNTH_MARKER = "SYNTHETIC_KIT.json"


def sha256_bytes(b):
    return hashlib.sha256(b).hexdigest()


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def now_et():
    return dt.datetime.now(tz=ET)


def iso(t):
    return t.isoformat(timespec="seconds") if t else None


def parse_time(s):
    t = dt.datetime.fromisoformat(str(s).replace("Z", "+00:00"))
    return t if t.tzinfo else t.replace(tzinfo=ET)


def append_jsonl(path, rec):
    """append one JSON line with an exclusive lock where the platform has one"""
    line = (json.dumps(rec, sort_keys=True, ensure_ascii=False) + "\n").encode("utf-8")
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(str(path), os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644)
    try:
        try:
            import fcntl
            fcntl.lockf(fd, fcntl.LOCK_EX)
        except ImportError:
            pass
        os.write(fd, line)
        os.fsync(fd)
    finally:
        os.close(fd)


def read_log_entry(read_log, *, t0, script, script_sha256, run_id, files, status, shown, purpose, entry_ids=None,
                   reader=""):
    """one S10 line: time, end, reader, script, script_sha256, run_id, files [{file, sha256, ...}], status, shown,
    purpose (+ entry_ids). Never a value."""
    import getpass
    import socket
    rec = {"time": iso(t0), "end": iso(now_et()), "reader": reader or f"{getpass.getuser()}@{socket.gethostname()}",
           "script": script, "script_sha256": script_sha256, "run_id": run_id, "files": files, "status": status,
           "shown": shown, "purpose": purpose}
    if entry_ids is not None:
        rec["entry_ids"] = sorted(entry_ids)
    append_jsonl(read_log, rec)
    return rec


class GateRefused(SystemExit):
    """raised when a script may not touch the files it was given (message starts with 'refused:')"""


def synthetic_kit_ok(kit):
    kit = Path(kit).resolve()
    if any(str(kit).replace("\\", "/").startswith(m) for m in REAL_KIT_MARKERS):
        return False, "the real kit is never synthetic"
    mk = kit / SYNTH_MARKER
    if not mk.is_file():
        return False, f"{SYNTH_MARKER} missing at the kit root"
    try:
        ok = json.loads(mk.read_text(encoding="utf-8")).get("synthetic") is True
    except (ValueError, OSError):
        ok = False
    return (ok, "" if ok else f"{SYNTH_MARKER} does not say synthetic: true")


def mark_synthetic(kit, note="fixture"):
    Path(kit, SYNTH_MARKER).write_text(json.dumps({"synthetic": True, "note": note}) + "\n", encoding="utf-8")


def under(path, root):
    try:
        Path(path).resolve().relative_to(Path(root).resolve())
        return True
    except ValueError:
        return False


def gate(mode, kit, files=(), verify_record=None, manifest_sha256=None, now=None):
    """Decide whether real or synthetic prediction files may be touched. Returns a dict for the read log; raises
    GateRefused otherwise. `now` is for the fixture of a verification time in the future only."""
    now = now or now_et()
    if mode == "synthetic":
        ok, why = synthetic_kit_ok(kit)
        if not ok:
            raise GateRefused(f"refused: synthetic mode on a kit that is not synthetic ({why})")
        bad = [str(f) for f in files if not under(f, kit)]
        if bad:
            raise GateRefused(f"refused: {len(bad)} file(s) lie outside the synthetic kit")
        return {"mode": "synthetic"}
    if mode != "registered":
        raise ValueError(mode)
    if not verify_record or not Path(verify_record).is_file():
        raise GateRefused("refused: no verification record of the second receipt (section 1.4)")
    vr = json.loads(Path(verify_record).read_text(encoding="utf-8"))
    if vr.get("schema") != "VR/1" or vr.get("pass") is not True:
        raise GateRefused("refused: the verification record does not pass")
    if not vr.get("verified_at") or parse_time(vr["verified_at"]) > now:
        raise GateRefused(f"refused: real files may be read only after the second receipt is verified "
                          f"(verified at {vr.get('verified_at')}, now {iso(now)}); section 1.3(b)")
    if manifest_sha256 is None or vr.get("manifest_sha256") != manifest_sha256:
        raise GateRefused("refused: the manifest in use is not the one whose digest was verified")
    return {"mode": "registered", "verify_record_sha256": sha256_file(verify_record), "verified_at": vr["verified_at"]}
