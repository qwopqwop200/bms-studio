"""Keysound step of a BMS folder: generated events -> ks/ks_folder.py (source separation + clustering, in a subprocess)
-> per-note #WAV ids, keysound-consistent lane remap (ks/ks_remap.py, window 0.09 s), BGM with the keysounds removed.
The BMS itself is written by the caller (with BGA / STAGEFILE)."""
import json
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
KS = HERE / "ks"


def events_to_notes(events):
    notes, idx, open_ = [], [None] * len(events), {}
    for i, (f, lane, kind) in sorted(enumerate(events), key=lambda x: (x[1][0], x[1][2] != 2)):
        if kind == 2:
            j = open_.pop(lane, None)
            if j is not None:
                notes[j][3] = (f - notes[j][0] * 100) / 100.
                idx[i] = j
            continue
        notes.append([f / 100., lane % 8, lane // 8, 0.])
        idx[i] = len(notes) - 1
        if kind == 1:
            open_[lane] = len(notes) - 1
    return notes, idx


def run(song_wav, r, folder, prog, cancel, cluster_thr=.8, tta=.5, ks_remap=.09):
    from ks import ks_remap as KR
    from media import FFMPEG
    events = [tuple(e) for e in r["events"]]
    notes, idx = events_to_notes(events)
    nj = folder / "notes_in.json"
    nj.write_text(json.dumps({"mode": r["mode"], "notes": notes}))
    import hub
    import threading
    ckpt = hub.model_path("keysound.safetensors", lambda f, text: prog(.02 * f, text))
    cmd = [sys.executable, str(KS / "ks_folder.py"), "--ckpt", str(ckpt), "--audio", str(song_wav), "--notes", str(nj), "--out", str(folder),
           "--cluster-thr", str(cluster_thr), "--tta", str(tta)]   # no --cache: it wrote ~2 GB per chart and was deleted
    # ks_folder.py prints "@progress f" (separation windows done over all passes); everything else goes to our stderr
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=sys.stderr, text=True, bufsize=1)
    frac = [0.]

    def read():
        for line in p.stdout:
            if line.startswith("@progress "):
                try:
                    frac[0] = max(frac[0], float(line.split()[1]))
                except ValueError:
                    pass
            else:
                sys.stderr.write(line)
    th = threading.Thread(target=read, daemon=True)
    th.start()
    while p.poll() is None:
        if cancel.is_set():
            p.kill()
            p.wait()
            prog(0.)                              # raises Cancelled
        prog(.02 + .96 * frac[0])
        time.sleep(.25)
    th.join(timeout=5)
    if p.returncode != 0:
        raise RuntimeError(f"keysound separation failed (exit {p.returncode})")
    km = json.loads((folder / "ks_map.json").read_text())
    key = {(round(n[0], 4), n[1], n[2]): n[4] for n in km["notes"]}
    ids = [key.get((round(notes[j][0], 4), notes[j][1], notes[j][2]), "ZZ") if j is not None else "ZZ" for j in idx]
    rrep = None
    if ks_remap > 0:
        wn = [None] * len(notes)
        for i, j in enumerate(idx):
            if j is not None and ids[i] != "ZZ":
                wn[j] = ids[i]
        new, rrep = KR.remap(notes, wn, scope="any", W=ks_remap)
        rrep["consistency"] = [round(KR.consistency(notes, wn), 3), round(KR.consistency(new, wn), 3)]
        events = [(e[0], (new[idx[i]][2] * 8 + new[idx[i]][1]) if idx[i] is not None else e[1], e[2]) for i, e in enumerate(events)]
    # BGM (keysounds removed) -> ogg
    bgm_name = km.get("bgm", "bgm.wav")
    src = folder / bgm_name
    if src.suffix.lower() == ".wav" and src.exists():
        subprocess.run([FFMPEG, "-y", "-v", "error", "-i", str(src), "-c:a", "libvorbis", "-q:a", "6", str(folder / "bgm.ogg")],
                       check=True)
        src.unlink()
        bgm_name = "bgm.ogg"
    for f in ("sep_cache.npz", "notes_in.json"):
        (folder / f).unlink(missing_ok=True)
    prog(1.)
    rep = {"report": km.get("report"), "missing_ids": sum(i == "ZZ" for i in ids), "ks_remap": rrep}
    return events, ids, [tuple(x) for x in km["wav_defs"]], bgm_name, rep
