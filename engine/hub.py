"""Model weights from Hugging Face: downloaded once into the model folder, resumable, checked by SHA-256.

Folder: $BMS_MODEL_DIR, else ~/Library/Application Support/BMS Studio/models. Each file is pinned to a repo revision
and checksum, so a later push to the repo never changes what an installed engine loads.
"""
import hashlib
import json
import os
import time
import urllib.request
from pathlib import Path

MODELS = {
    "bms_chart.safetensors": dict(repo="qwopqwop/bms-studio-chart", rev="9f2db4131b1d521e814f9a834e59a5ead1b6546e",
                                  sha256="d349fc30d598721060cb0e5b32b3b127ce0ef3012b04aed5c432fb8e4023d529",
                                  size=2934226796, label="chart model"),
    "keysound.safetensors": dict(repo="qwopqwop/bms-studio-keysound", rev="a36840b20e620157d2cb8d0beff7e13986b715dc",
                                 sha256="13f71aa8abcedf8c4b29aaba6554d6b7528330a7430bfc6616b006e4ff80af83",
                                 size=398548308, label="keysound model"),
}
CHUNK = 1 << 20


def model_dir():
    d = os.environ.get("BMS_MODEL_DIR")
    d = Path(d).expanduser() if d else Path.home() / "Library/Application Support/BMS Studio/models"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _verified(path, spec):
    """A file counts as verified once its checksum matched; the stamp records size and mtime of that check."""
    stamp = path.with_name(path.name + ".ok")
    if not path.exists() or path.stat().st_size != spec["size"] or not stamp.exists():
        return False
    try:
        s = json.loads(stamp.read_text())
    except ValueError:
        return False
    st = path.stat()
    return s.get("sha256") == spec["sha256"] and s.get("size") == st.st_size and s.get("mtime") == st.st_mtime


def _stamp(path, spec):
    st = path.stat()
    path.with_name(path.name + ".ok").write_text(json.dumps(dict(sha256=spec["sha256"], size=st.st_size,
                                                                 mtime=st.st_mtime)))


def _sha256(path, h=None, progress=None, total=None):
    h = h or hashlib.sha256()
    done = 0
    with open(path, "rb") as f:
        while b := f.read(CHUNK * 8):
            h.update(b)
            done += len(b)
            if progress and total:
                progress(done / total, "Checking")
    return h


def model_path(name, progress=None, retries=5):
    """Local path of a model file, downloading it first if needed.
    progress(fraction, text) is called while downloading / checking."""
    spec = MODELS[name]
    path = model_dir() / name
    if _verified(path, spec):
        return path
    if path.exists() and path.stat().st_size == spec["size"]:          # e.g. copied in by hand: check it once
        if _sha256(path, progress=progress, total=spec["size"]).hexdigest() == spec["sha256"]:
            _stamp(path, spec)
            return path
        path.unlink()
    part = path.with_name(name + ".part")
    url = f"https://huggingface.co/{spec['repo']}/resolve/{spec['rev']}/{name}"
    gb = spec["size"] / 1e9
    for attempt in range(retries):
        have = part.stat().st_size if part.exists() else 0
        if have > spec["size"]:
            part.unlink(); have = 0
        h = _sha256(part) if have else hashlib.sha256()                # resume: hash what is already there
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "bms-studio", **({"Range": f"bytes={have}-"} if have else {})})
            with urllib.request.urlopen(req, timeout=60) as r:
                if have and r.status != 206:                           # server ignored the range: start over
                    have, h = 0, hashlib.sha256()
                with open(part, "ab" if have else "wb") as f:
                    t_last = 0.
                    while b := r.read(CHUNK):
                        f.write(b)
                        h.update(b)
                        have += len(b)
                        if progress and time.time() - t_last > .25:
                            t_last = time.time()
                            progress(have / spec["size"], f"Downloading the {spec['label']} ({have / 1e9:.1f} of {gb:.1f} GB)")
        except OSError:
            if attempt == retries - 1:
                raise
            time.sleep(2 * (attempt + 1))
            continue
        if have != spec["size"]:
            continue
        if h.hexdigest() != spec["sha256"]:
            part.unlink()
            raise RuntimeError(f"{name}: checksum mismatch after download")
        part.replace(path)
        _stamp(path, spec)
        if progress:
            progress(1., f"Downloaded the {spec['label']}")
        return path
    raise RuntimeError(f"{name}: download incomplete")


if __name__ == "__main__":   # python hub.py  -> fetch every model
    for n in MODELS:
        print(model_path(n, lambda f, t: print(f"\r{t} {f:5.1%}", end="", flush=True)))
