# Vibration trend classification and onset estimation.
# Reads one JSON line per case from the input dir, writes {label, onset_time}.
import heapq
import json
import math
import os
from pathlib import Path

IN_DIR = Path(os.environ.get("MAKEFUN_INPUT_DIR", "/input"))
OUT_DIR = Path(os.environ.get("MAKEFUN_OUTPUT_DIR", "/output"))


def median(xs):
    s = sorted(xs)
    n = len(s)
    return s[n // 2] if n % 2 else 0.5 * (s[n // 2 - 1] + s[n // 2])


def split_active(t, v):
    """Separate low inactive (floor) readings from active readings.

    Two candidate cuts (a small multiple of the minimum, and the Otsu
    threshold of the log values) are tried; a cut is accepted when the low
    side is a tight cluster far below the high side's level.
    """
    n = len(v)
    if n < 8:
        return list(range(n))

    def accept(cut):
        floor = [x for x in v if x <= cut]
        active = [x for x in v if x > cut]
        if not floor or not active or len(floor) > 0.65 * n:
            return False
        fm, am = median(floor), median(active)
        p90 = sorted(floor)[int(0.9 * (len(floor) - 1))]
        return am > 3 * fm and p90 <= 2.2 * fm

    if accept(min(v) * 5):
        cut = min(v) * 5
        return [i for i in range(n) if v[i] > cut]
    lv = sorted(math.log(x) for x in v)
    prefix = [0.0]
    for x in lv:
        prefix.append(prefix[-1] + x)
    best, cut_i = -1.0, None
    for i in range(1, n):
        mlo = prefix[i] / i
        mhi = (prefix[n] - prefix[i]) / (n - i)
        between = i * (n - i) * (mhi - mlo) ** 2
        if between > best:
            best, cut_i = between, i
    if cut_i is not None:
        cut = math.exp(0.5 * (lv[cut_i - 1] + lv[cut_i]))
        if accept(cut):
            return [i for i in range(n) if v[i] > cut]
    return list(range(n))


def smooth(vals, w=2):
    """Centred median filter, half-width w: suppresses glitches and cycles."""
    return [median(vals[max(0, i - w): i + w + 1]) for i in range(len(vals))]


def classify(t, v):
    idx = split_active(t, v)
    at = [t[i] for i in idx]
    av = [v[i] for i in idx]
    n = len(av)
    # Rules A and B: too few active readings, or too short an active span.
    if n < 15 or at[-1] - at[0] < 14:
        return "insufficient_data", None
    # Point noise from successive differences (robust to slow cycles).
    diffs = [abs(av[i + 1] - av[i]) for i in range(n - 1)]
    noise = max(1.4826 * median(diffs) / math.sqrt(2), 1e-9)
    sm = smooth(av)
    # Running medians of av[:i] for the global pre-onset guard.
    premed = [0.0] * (n + 1)
    lo, hi = [], []
    for i, x in enumerate(av):
        heapq.heappush(lo, -x)
        heapq.heappush(hi, -heapq.heappop(lo))
        if len(hi) > len(lo):
            heapq.heappush(lo, -heapq.heappop(hi))
        premed[i + 1] = -lo[0] if len(lo) > len(hi) else 0.5 * (-lo[0] + hi[0])
    # Onset: the first place a forward window jumps clear of both the window
    # behind it and the whole pre-onset level, confirmed on smoothed values.
    w = min(8, max(4, n // 10))
    onset_i = None
    for i in range(w, n - 2):
        prev = median(av[i - w:i])
        nxt = median(av[i:i + w])
        jump = max(0.12 * prev, 3.5 * noise)
        if nxt > prev + jump and nxt > premed[i] + jump:
            confirm = sum(1 for x in sm[i:i + 5] if x > prev + 0.7 * jump)
            if confirm >= 3:
                onset_i = i
                break
    if onset_i is None:
        return "no_change", None
    pre_t, post_t = at[:onset_i], at[onset_i:]
    post = sm[onset_i:]
    base = median(av[:onset_i])
    # Rule C: a clear departure only at the very end, 2..5 elevated readings.
    if len(post_t) <= 5:
        mid = 0.5 * (pre_t[-1] + post_t[0])
        if at[-1] - mid < 7:
            return "insufficient_data", None
    # Confirmation gates for a real change.
    if len(pre_t) < 6 or pre_t[-1] - pre_t[0] < 10:
        return "insufficient_data", None
    if len(post_t) < 7 or post_t[-1] - post_t[0] < 14:
        return "insufficient_data", None
    onset_time = 0.5 * (pre_t[-1] + post_t[0])
    # Shape: a spike rises, then the tail settles back near the baseline.
    peak = max(post)
    tail = median(sm[-max(5, n // 6):])
    if tail < base + 0.55 * (peak - base):
        return "spike_recovery", onset_time
    # What remains must be a genuine persistent elevation, not drift.
    third = max(1, len(post) // 3)
    early = median(post[:third])
    mid = median(post[third:2 * third]) if len(post) >= 3 else early
    late = median(post[-third:])
    if late < base + max(0.12 * base, 4 * noise):
        return "no_change", None
    # Refine the onset: the first crossing of a low band over the baseline
    # after which the smoothed series never falls back into the band.
    thr_hi = base + max(3.5 * noise, 0.07 * (late - base))
    thr_lo = base + max(1.5 * noise, 0.03 * (late - base))
    smin = [float("inf")] * (onset_i + 2)
    for i in range(onset_i, -1, -1):
        smin[i] = min(sm[i], smin[i + 1])
    for i in range(3, onset_i + 1):
        if sm[i] > thr_hi and smin[i] > thr_lo:
            onset_time = 0.5 * (at[i - 1] + at[i])
            break
    # A rise keeps climbing through the post segment; a step levels off.
    if late - early > 0.35 * (late - base) or late - mid > 0.2 * (late - base):
        return "sustained_rise", onset_time
    return "step_stable", onset_time


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for path in sorted(IN_DIR.glob("*.in")):
        d = json.loads(path.read_text(encoding="utf-8"))
        t = [float(x) for x in d["timestamps"]]
        v = [float(x) for x in d["values"]]
        label, onset = classify(t, v)
        out = {"label": label, "onset_time": onset}
        (OUT_DIR / (path.stem + ".out")).write_text(
            json.dumps(out) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
