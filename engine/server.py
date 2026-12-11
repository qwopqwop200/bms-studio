"""BMS Studio engine: JSON-lines protocol on stdin / stdout for the SwiftUI app.

in : {"cmd": "inspect", "source": "<url | path>"}
     {"cmd": "generate", "job": {...}}            (see Job below)
     {"cmd": "cancel"}
out: {"event": "status", "state": "loading" | "ready", "tables": {...}}
     {"event": "inspected", "source", "title", "artist", "duration", "thumb", "video": bool}
     {"event": "progress", "stage", "detail", "stage_fraction", "fraction"}
     {"event": "log", "text"}
     {"event": "done", "folder", "bms", "summary"}
     {"event": "error", "message"}  /  {"event": "cancelled"}
Everything else the libraries print goes to stderr.
"""
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import traceback
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

_proto = os.fdopen(os.dup(1), "w", buffering=1)
os.dup2(2, 1)                      # library prints -> stderr
sys.stdout = sys.stderr
_lock = threading.Lock()


def emit(**kw):
    with _lock:
        _proto.write(json.dumps(kw, ensure_ascii=False, default=float) + "\n")
        _proto.flush()


class Cancelled(Exception):
    pass


def load_tables():
    """One level ladder per mode (data/level_scale_<mode>.json "ladder"): SP sr1-sr12, sl0-sl12, st0-st12, dy8-dy10, ★★8;
    DP ☆1-☆11, ★1-★15. The app shows these steps; the generator takes the step's continuous score."""
    out = {}
    for mode in ("SP", "DP"):
        lad = json.loads((HERE / "data" / f"level_scale_{mode}.json").read_text())["ladder"]
        out[mode] = [dict(id="ladder", name="Level", symbol="",
                          levels=[dict(level=r["level"], score=float(r["score"]), hint="") for r in lad])]
    return out


def safe_name(s, n=80):
    s = re.sub(r'[\\/:*?"<>|\x00-\x1f]', "_", s).strip().strip(".")
    return (s or "Untitled")[:n].strip()


def song_folder(root, title, source):
    """One folder per source: a different song with the same title gets "Title (2)" instead of overwriting its BGM /
    artwork; the same source reuses its folder (new levels are added next to the old ones)."""
    base = safe_name(title, 64)
    for i in range(1, 1000):
        folder = root / (base if i == 1 else f"{base} ({i})")
        mark = folder / ".bmsstudio_source"
        if not folder.exists():
            folder.mkdir(parents=True)
            mark.write_text(source)
            return folder
        if mark.exists() and mark.read_text() == source:
            return folder
    raise RuntimeError("too many folders named " + base)


class Engine:
    def __init__(self):
        self.gen = None
        self.cancel = threading.Event()
        self.busy = False
        self.song_cache = {}         # source key -> (ingest dict, encoded song)
        self.prefetched = {}         # source key -> {event, result, error, bga}
        self.pf_lock = threading.Lock()
        self.tables = load_tables()
        self.work_root = Path.home() / "Library/Caches/BMS Studio"
        self.work_root.mkdir(parents=True, exist_ok=True)

    def load(self):
        emit(event="status", state="loading", tables=self.tables)
        import generator
        self.gen = generator.Generator(log=lambda s: emit(event="log", text=s),
                                       progress=lambda f, text: emit(event="status", state="loading", fraction=f,
                                                                     detail=text, tables=self.tables))
        emit(event="status", state="ready", tables=self.tables)

    # -------------------------------------------------------------- inspect
    def inspect(self, source, item=None):
        import media
        key = hashlib.sha1(source.encode()).hexdigest()[:16]
        work = self.work_root / key
        work.mkdir(parents=True, exist_ok=True)
        if media.is_url(source):
            info = media.youtube_info(source)
            thumb = None
            for url in info.get("thumbnails") or []:   # the preview picture is optional: a missing one never blocks the song
                try:
                    raw = work / "yt_thumb"
                    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
                    raw.write_bytes(urllib.request.urlopen(req, timeout=20).read())
                    thumb = work / "preview.jpg"
                    media._image(raw, thumb, 480, 270)
                    break
                except Exception:  # noqa: BLE001
                    thumb = None
            emit(event="inspected", item=item, source=source, title=info["title"], artist=info["artist"],
                 duration=info["duration"], thumb=str(thumb) if thumb else None, video=True)
            return
        p = Path(source).expanduser()
        pr = media.probe(p)
        if not pr["has_audio"]:
            raise RuntimeError("No audio track in this file.")
        thumb = None
        try:
            if pr["has_cover"]:
                cov = work / "cover.png"
                media.run([media.FFMPEG, "-y", "-v", "error", "-i", str(p), "-an", "-map", "0:v", "-map", "-0:V",
                           "-frames:v", "1", str(cov)])
                thumb = work / "preview.jpg"
                media._image(cov, thumb, 480, 270)
            elif pr["has_video"]:
                thumb = work / "preview.jpg"
                media._image(p, thumb, 480, 270, seek=pr["duration"] * .3)
        except Exception:  # noqa: BLE001
            thumb = None
        emit(event="inspected", item=item, source=source, title=pr["title"] or p.stem, artist=pr["artist"],
             duration=pr["duration"], thumb=str(thumb) if thumb else None, video=pr["has_video"])

    # -------------------------------------------------------------- media (prefetch overlaps the GPU work)
    def _key(self, source):
        return hashlib.sha1(source.encode()).hexdigest()[:16]

    def prefetch(self, source, bga=True):
        """Download / convert the NEXT queue item on a CPU thread while the current one decodes on the GPU."""
        import media
        key = self._key(source)
        with self.pf_lock:
            if key in self.prefetched or (key in self.song_cache):
                return
            ev = threading.Event()
            self.prefetched[key] = {"event": ev, "result": None, "error": None, "bga": bga}

        def run():
            try:
                self.prefetched[key]["result"] = media.ingest(source, self.work_root / key, want_bga=bga)
            except Exception as e:  # noqa: BLE001
                self.prefetched[key]["error"] = e
            ev.set()
        threading.Thread(target=run, daemon=True).start()

    def _ingest(self, source, want_bga, prog):
        import media
        key = self._key(source)
        pf = self.prefetched.get(key)
        if pf is not None and (pf["bga"] or not want_bga):
            while not pf["event"].wait(.25):
                prog("download" if media.is_url(source) else "media", .5, "Downloading in the background")
            self.prefetched.pop(key, None)
            if pf["error"] is None:
                return pf["result"]
        return media.ingest(source, self.work_root / key, want_bga=want_bga,
                            progress=lambda s_, f: prog("download" if s_ == "download" else "media", f))

    # -------------------------------------------------------------- generate one queue item (one song, 1+ charts)
    def generate(self, job):
        """job: item, source, title?, artist?, genre?, out_dir?, charts [{mode, table, level}], keysounds, bga,
        tags {chord, scratch, charge, peak}: random / lo / mid / hi, soflan off/auto/lo/mid/hi, soflan_strength, stops, seed, max_seconds."""
        import media
        t0 = time.time()
        self.cancel.clear()
        item = job.get("item")
        charts = job.get("charts") or [dict(mode=job.get("mode", "SP"), table=job["table"], level=job["level"])]
        specs = []
        for c in charts:
            table = next(t for t in self.tables[c["mode"]] if t["id"] == c["table"])
            lv = next(r for r in table["levels"] if r["level"] == str(c["level"]))
            specs.append((c["mode"], table, lv))
        keysounds = bool(job.get("keysounds"))
        is_url = media.is_url(job["source"])
        nch = len(specs)
        W = dict(download=.08 if is_url else 0., media=.04, encode=.04, decode=.58, scoring=.06,
                 keysounds=.18 if keysounds else 0., write=.02)
        tot = sum(W.values())
        W = {k: v / tot for k, v in W.items()}
        order = list(W)

        def prog(stage, f, detail=""):
            if self.cancel.is_set():
                raise Cancelled()
            f = max(0., min(1., f))
            base = sum(W[s_] for s_ in order[:order.index(stage)])
            emit(event="progress", item=item, stage=stage, detail=detail, stage_fraction=f, fraction=base + W[stage] * f)

        key = self._key(job["source"])
        want_bga = bool(job.get("bga", True))
        cached = self.song_cache.get(key)
        if cached and (not want_bga or cached[0].get("bga") or not cached[0].get("has_video")):
            ing, song = cached
        else:
            ing = self._ingest(job["source"], want_bga, prog)
            prog("encode", 0.)
            song = self.gen.encode(ing["audio"], max_seconds=float(job.get("max_seconds", 300)))
            self.song_cache = {key: (ing, song)}           # keep one song (memory)
        prog("encode", 1.)
        title = job.get("title") or ing.get("title") or "Untitled"
        artist = job.get("artist") or ing.get("artist") or ""
        tags = job.get("tags") or {}
        npass = {"n": 0}

        def dprog(label, f):
            if label == "scoring":
                prog("scoring", f, f"Measuring {nch * 16} candidates" if nch > 1 else "Measuring 16 candidates")
            else:
                second = "2nd" in label
                prog("decode", (.75 + .25 * f) if second else .75 * f,
                     "Second pass" if second else (f"{nch} charts at once" if nch > 1 else ""))

        reqs = []
        import random as _random
        for mode, table, lv in specs:
            playlevel = re.sub(r"[^0-9]", "", lv["level"]) or lv["level"]   # #PLAYLEVEL: the step number ("sl3" -> 3)
            reqs.append(dict(mode=mode, difficulty=lv["score"], chord=tags.get("chord"), scratch=tags.get("scratch"),
                             charge=tags.get("charge"), peak=tags.get("peak"), cn="on" if tags.get("charge") not in (None, "", "random") else "auto",
                             tag_seed=_random.getrandbits(32),   # a fresh draw for "random" tags every generation
                             soflan=job.get("soflan", "off"), soflan_strength=float(job.get("soflan_strength", .75)),
                             stops=bool(job.get("stops")), seed=int(job.get("seed", 0)), playlevel=playlevel))
        results = self.gen.charts(song, reqs, progress=dprog)
        prog("scoring", 1.)
        # ---- folder (one per song; charts share BGA / artwork, keysounds get a per-chart prefix)
        out_root = Path(job.get("out_dir") or (Path.home() / "Music/BMS Studio")).expanduser()
        folder = song_folder(out_root, title, job["source"])
        mfiles = {}
        for k, fn in (("bga", "bga.mp4"), ("stage", "stage.png"), ("banner", "banner.png")):
            if ing.get(k) and (k != "bga" or want_bga):
                if not (folder / fn).exists() or (folder / fn).stat().st_size != Path(ing[k]).stat().st_size:
                    shutil.copy2(ing[k], folder / fn)
                mfiles[k] = fn
        if not keysounds:
            shutil.copy2(ing["bgm"], folder / "bgm.ogg")
        import chart_io as BW
        out = []
        for ci, ((mode, table, lv), r) in enumerate(zip(specs, results)):
            sym = table["symbol"]
            diff_label = f"{sym}{lv['level']}"
            tagname = safe_name(f"{mode}{lv['level']}".replace("☆", "n").replace("★", "i"), 24)
            media_hdr = dict(bga=mfiles.get("bga"), stagefile=mfiles.get("stage"), banner=mfiles.get("banner"),
                             subtitle=f"[{mode} {diff_label}]")
            note_ids, wav_defs, audio_name, ks_rep = None, (), "bgm.ogg", None
            events = r["events"]
            if keysounds:
                sub = folder / f".ks_{tagname}"
                if sub.exists():
                    shutil.rmtree(sub)
                sub.mkdir()
                kp = lambda f, detail=None, ci_=ci: prog("keysounds", (ci_ + f) / nch,
                                                         detail or (f"Chart {ci_ + 1} of {nch}" if nch > 1 else ""))
                events, note_ids, wav_defs, audio_name, ks_rep = self.keysounds(ing, r, sub, kp)
                ren = {}
                for wid, fn in wav_defs:
                    new = f"{tagname}_{fn}"
                    shutil.move(str(sub / fn), str(folder / new))
                    ren[wid] = new
                bgm_new = f"bgm_{tagname}.ogg"
                shutil.move(str(sub / audio_name), str(folder / bgm_new))
                (sub / "ks_map.json").replace(folder / f"{tagname}.ks_map.json")
                shutil.rmtree(sub, ignore_errors=True)
                wav_defs = [(wid, ren[wid]) for wid, _ in wav_defs]
                audio_name = bgm_new
            prog("write", ci / nch, "Saving BMS")
            name = safe_name(f"{safe_name(title, 64)} [{mode} {diff_label}]", 120) + ".bms"  # suffix never cut off
            comment = [f"generated by BMS Studio, {mode} {table['name']} {lv['level']} (score {lv['score']:.2f})",
                       f"picked level {r['report']['picked'].get('level')}, tags {json.dumps({k: v for k, v in tags.items() if v})}"
                       f", soflan {job.get('soflan', 'off')}, STOP {bool(job.get('stops'))}"]
            wrep = None
            for gsz in (192, 384, 768):
                wrep, _ = BW.write_bms(folder / name, [tuple(e) for e in events], mode, r["bpm"], r["offset_s"], audio_name,
                                       title=title, artist=artist, lnmode=1, grid=gsz, playlevel=r["playlevel"],
                                       genre=job.get("genre", ""), comment=comment, changes=r["changes"], stops=r["stops"],
                                       music_changes=r["music_changes"], note_ids=note_ids, wav_defs=wav_defs, media=media_hdr)
                if wrep["collision_shifts"] == 0:
                    break
            rep = dict(r["report"], bms=wrep, keysounds=ks_rep)
            (folder / (Path(name).stem + ".report.json")).write_text(json.dumps(rep, indent=1, ensure_ascii=False, default=str))
            pk = r["report"]["picked"]
            ml = pk.get("level")
            near = self.gen.TB.band_label(ml, mode) if ml is not None else None
            out.append(dict(bms=str(folder / name), mode=mode, table=table["name"], level=lv["level"], symbol=sym,
                            notes=wrep["notes_total"], bpm=r["bpm"], bpm_changes=len(r["music_changes"]),
                            gimmicks=len(r["changes"]) - len(r["music_changes"]), stops=len(r["stops"]),
                            measured_level=ml, measured_label=near, target_score=lv["score"], measured_u=pk.get("u"),
                            total=wrep.get("total"), sounds=len(wav_defs) if keysounds else 0,
                            candidates=len(r["report"]["candidates"])))
        prog("write", 1.)
        summary = dict(title=title, artist=artist, seconds=round(time.time() - t0, 1), duration=song["T"] / 100., charts=out)
        emit(event="done", item=item, folder=str(folder), summary=summary)

    def keysounds(self, ing, r, folder, prog):
        """Keysounds for the generated chart (ks/ks_folder.py: source separation + clustering); returns remapped events + ids."""
        import make_folder_lite as MF
        return MF.run(ing["audio"], r, folder, prog, self.cancel)


def main():
    eng = Engine()
    jobs = []
    cv = threading.Condition()

    def worker():   # MLX streams are per thread: load and run the models on this one thread
        _guard(eng.load)
        while True:
            with cv:
                while not jobs:
                    cv.wait()
                cmd = jobs.pop(0)
            eng.busy = True
            try:
                if cmd["cmd"] == "generate":
                    if eng.gen is None:
                        raise RuntimeError("models failed to load")
                    eng.generate(cmd["job"])
            except Cancelled:
                emit(event="cancelled", item=cmd.get("job", {}).get("item"))
            except Exception as e:  # noqa: BLE001
                traceback.print_exc()
                emit(event="error", message=str(e) or type(e).__name__, cmd=cmd["cmd"], item=cmd.get("job", {}).get("item"))
            finally:
                eng.busy = False
    threading.Thread(target=worker, daemon=True).start()
    insp_pool = []
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            cmd = json.loads(line)
        except json.JSONDecodeError:
            emit(event="error", message="bad json")
            continue
        if cmd.get("cmd") == "cancel":
            eng.cancel.set()
        elif cmd.get("cmd") == "inspect":
            t = threading.Thread(target=lambda c=cmd: _guard(lambda: eng.inspect(c["source"], c.get("item")), "inspect",
                                                             c.get("item")), daemon=True)
            t.start()
            insp_pool.append(t)
        elif cmd.get("cmd") == "prefetch":
            _guard(lambda c=cmd: eng.prefetch(c["source"], bool(c.get("bga", True))), "prefetch", cmd.get("item"))
        elif cmd.get("cmd") == "quit":
            break
        else:
            with cv:
                jobs.append(cmd)
                cv.notify()
    os._exit(0)


def _guard(fn, what="load", item=None):
    try:
        fn()
    except Exception as e:  # noqa: BLE001
        traceback.print_exc()
        emit(event="error", message=str(e) or type(e).__name__, cmd=what, item=item)


if __name__ == "__main__":
    main()
