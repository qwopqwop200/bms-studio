"""Keysound-consistent lane remap: real charts tend to put the same sound on the same key. Each key note whose sound has
a 'home' slot (its most frequent key slot, used >= 2 times) is moved there when the home slot is free within +-W s of the
note (incl. LN span); scratch is never touched.
notes: [[t_s, lane 0..7 (7 = scratch), side, ln_s], ...]; wids: sound id per note (None = unknown)."""
import collections


def remap(notes, wids, scope="any", W=.06):
    slot = lambda n: n[2] * 8 + n[1]
    cnt = collections.defaultdict(collections.Counter)
    for n, w in zip(notes, wids):
        if w is not None and n[1] != 7: cnt[w][slot(n)] += 1
    occ = collections.defaultdict(list)
    for j, n in enumerate(notes): occ[slot(n)].append((n[0], n[0] + max(n[3], 0.), j))
    out = [list(n) for n in notes]; moved = 0
    for j in sorted(range(len(notes)), key=lambda j: notes[j][0]):
        n, w = notes[j], wids[j]
        if w is None or n[1] == 7 or not cnt[w]: continue
        s = slot(n); h, c = cnt[w].most_common(1)[0]
        if c < 2 or h == s or (scope == "side" and h // 8 != s // 8): continue
        t0, t1 = n[0], n[0] + max(n[3], 0.)
        if any(a - W < t1 and t0 - W < e for a, e, _ in occ[h]): continue
        occ[s] = [x for x in occ[s] if x[2] != j]; occ[h].append((t0, t1, j))
        out[j][1], out[j][2] = h % 8, h // 8; moved += 1
    return out, {"moved": moved, "notes": len(notes)}


def consistency(notes, wids):
    last, same, tot = {}, 0, 0
    for j in sorted(range(len(notes)), key=lambda j: notes[j][0]):
        n, w = notes[j], wids[j]
        if w is None or n[1] == 7: continue
        s = n[2] * 8 + n[1]
        if w in last: tot += 1; same += last[w] == s
        last[w] = s
    return same / max(tot, 1)
