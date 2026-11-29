"""Vibration trend classification and onset estimation. Pure stdlib.

Log10 amplitude space. Pipeline:
  * floor readings: lowest tight cluster separated by a log gap from the
    operating level, when interleaved in time with operating readings;
  * isolated glitches removed from level fitting (still counted as
    active readings for the insufficient-data rules);
  * spike check first: a rolling-median excursion above baseline that
    later returns toward baseline (a step/rise never returns);
  * otherwise a global change search: piecewise flat vs flat+linear
    least squares (prefix sums, O(n)) for existence and rough split;
  * onset refined as the first sustained crossing of a band set at
    twice the pre-change rolling-median excursion above baseline;
  * post-onset shape (time to reach the end level) decides step/rise;
    unconfirmed departures become insufficient_data, brief returns
    no_change.
"""
import json
import math
import os

DBG = os.environ.get("VIB_DEBUG") == "1"


def dbg(*a):
    if DBG:
        print(*a, file=__import__("sys").stderr)


def median(a):
    s = sorted(a)
    n = len(s)
    if n == 0:
        return 0.0
    m = n // 2
    if n % 2:
        return s[m]
    return 0.5 * (s[m - 1] + s[m])


def mad_sigma(a):
    if not a:
        return 0.05
    med = median(a)
    dev = sorted(abs(x - med) for x in a)
    n = len(dev)
    m = dev[n // 2] if n % 2 else 0.5 * (dev[n // 2 - 1] + dev[n // 2])
    return 1.4826 * m


def pct(a, q):
    s = sorted(a)
    if not s:
        return 0.0
    i = q * (len(s) - 1)
    lo = int(i)
    hi = min(lo + 1, len(s) - 1)
    f = i - lo
    return s[lo] * (1 - f) + s[hi] * f


def rolling_median(y, w=5):
    n = len(y)
    out = [0.0] * n
    half = w // 2
    for i in range(n):
        lo = max(0, i - half)
        hi = min(n, i + half + 1)
        out[i] = median(y[lo:hi])
    return out


def detect_floor(t, y):
    n = len(y)
    if n < 8:
        return set()
    order = sorted(range(n), key=lambda i: y[i])
    ys = [y[i] for i in order]
    med_all = pct([10.0 ** v for v in y], 0.90)
    cands = []
    for k in range(1, n):
        if k < 2 or k > int(0.95 * n):
            continue
        gap = ys[k] - ys[k - 1]
        if gap < 0.18:
            continue
        if 10.0 ** ys[k - 1] > 0.5 * med_all:
            continue
        if ys[k - 1] - ys[0] > 0.45:
            continue
        cands.append(k)
    cands.sort(reverse=True)
    for chosen in cands:
        floor_idx = set(order[:chosen])
        upper_times = [t[i] for i in range(n) if i not in floor_idx]
        lower_times = [t[i] for i in floor_idx]
        if not upper_times or not lower_times:
            continue
        after = sum(1 for tt in lower_times if tt > upper_times[0])
        if after < 2:
            continue
        return floor_idx
    return set()


def detect_glitches(y):
    n = len(y)
    bad = set()
    if n < 7:
        return bad
    for i in range(n):
        neigh = [y[j] for j in (i - 3, i - 2, i - 1, i + 1, i + 2, i + 3)
                 if 0 <= j < n]
        if len(neigh) < 4:
            continue
        med = median(neigh)
        spread = mad_sigma(neigh)
        if abs(y[i] - med) > 0.35 and spread < 0.12:
            bad.add(i)
    out = set()
    for i in bad:
        if (i - 1) in bad or (i + 1) in bad:
            continue
        out.add(i)
    return out


def prefix_sums(y, tt):
    n = len(y)
    sy = [0.0] * (n + 1)
    syy = [0.0] * (n + 1)
    st = [0.0] * (n + 1)
    stt = [0.0] * (n + 1)
    sty = [0.0] * (n + 1)
    for i in range(n):
        sy[i + 1] = sy[i] + y[i]
        syy[i + 1] = syy[i] + y[i] * y[i]
        st[i + 1] = st[i] + tt[i]
        stt[i + 1] = stt[i] + tt[i] * tt[i]
        sty[i + 1] = sty[i] + tt[i] * y[i]
    return sy, syy, st, stt, sty


def sse_mean(sy, syy, a, b):
    n = b - a
    if n <= 0:
        return 0.0
    s = sy[b] - sy[a]
    ss = syy[b] - syy[a]
    v = ss - s * s / n
    return v if v > 0 else 0.0


def sse_linear(sy, syy, st, stt, sty, a, b):
    n = b - a
    if n < 3:
        return sse_mean(sy, syy, a, b)
    s = sy[b] - sy[a]
    ss = syy[b] - syy[a]
    tx = st[b] - st[a]
    txx = stt[b] - stt[a]
    txy = sty[b] - sty[a]
    den = n * txx - tx * tx
    if den <= 1e-12:
        return sse_mean(sy, syy, a, b)
    v = ss - s * s / n - (n * txy - tx * s) ** 2 / (n * den)
    return v if v > 0 else 0.0


def lin_slope(sy, st, stt, sty, a, b):
    n = b - a
    if n < 3:
        return 0.0
    s = sy[b] - sy[a]
    tx = st[b] - st[a]
    txx = stt[b] - stt[a]
    txy = sty[b] - sty[a]
    den = n * txx - tx * tx
    if den <= 1e-12:
        return 0.0
    return (n * txy - tx * s) / den


def best_splits(yc, tc):
    n = len(yc)
    sy, syy, st, stt, sty = prefix_sums(yc, tc)
    sse_flat = sse_mean(sy, syy, 0, n)
    best1 = (1e18, -1)
    best2 = (1e18, -1)
    for j in range(6, n - 6):
        c1 = sse_mean(sy, syy, 0, j) + sse_mean(sy, syy, j, n)
        if c1 < best1[0]:
            best1 = (c1, j)
        c2 = sse_mean(sy, syy, 0, j) + sse_linear(sy, syy, st, stt, sty, j, n)
        if c2 < best2[0]:
            best2 = (c2, j)
    return best1[1], best1[0], best2[1], best2[0], sse_flat, (sy, syy, st, stt, sty)


def find_bump(rm, l0, gate):
    """First rolling-median run above l0+gate that later returns below
    l0+gate/2. Returns start index or None."""
    n = len(rm)
    hi = l0 + gate
    lo = l0 + gate * 0.5
    i = 6  # a confirmed spike needs >=6 readings before its onset
    while i < n - 4:
        if rm[i] > hi and rm[i + 1] > hi and rm[i + 2] > hi:
            j = i
            while j < n and rm[j] > hi:
                j += 1
            rec = False
            k = j
            while k < n:
                if rm[k] < lo:
                    rec = True
                    break
                k += 1
            if j - i >= 3 and rec:
                return i
            i = j if j > i else i + 1
        else:
            i += 1
    return None


def onset_from_band(tc, yc, rm, l0, band, start):
    """First sustained band crossing at/after `start` (index), else None."""
    nc = len(tc)
    for i in range(max(1, start), nc - 2):
        if rm[i] > band and rm[i + 1] > band and rm[i + 2] > band:
            nxt = yc[i:i + 8]
            if nxt and median(nxt) > band:
                return i
    return None


def confirm(ta, t_on):
    pre_act = [x for x in ta if x < t_on]
    post_act = [x for x in ta if x >= t_on]
    pre_ok = len(pre_act) >= 6 and (len(pre_act) > 1 and pre_act[-1] - pre_act[0] >= 10.0)
    post_ok = len(post_act) >= 7 and (len(post_act) > 1 and post_act[-1] - post_act[0] >= 14.0)
    return pre_ok, post_ok, pre_act, post_act


def classify(t, v):
    n = len(t)
    if n == 0:
        return "insufficient_data", None
    y = [math.log10(max(x, 1e-12)) for x in v]
    floor = detect_floor(t, y)
    ta = [t[i] for i in range(n) if i not in floor]
    ya = [y[i] for i in range(n) if i not in floor]
    na = len(ta)
    dbg("floor", len(floor), "active", na)
    if na < 15:
        return "insufficient_data", None
    if ta[-1] - ta[0] < 14.0:
        return "insufficient_data", None
    gl = detect_glitches(ya)
    tc = [ta[i] for i in range(na) if i not in gl]
    yc = [ya[i] for i in range(na) if i not in gl]
    nc = len(tc)
    dbg("glitch", len(gl), "clean", nc)
    if nc < 15:
        return "insufficient_data", None
    rm = rolling_median(yc, 5)
    # early baseline (first ~12 readings) for the bump search
    k0 = max(6, min(12, nc // 4))
    l0e = median(yc[:k0])
    sig_e = mad_sigma(yc[:k0])
    gate_e = min(0.15, max(0.07, 2.0 * sig_e))
    bump = find_bump(rm, l0e, gate_e)
    dbg("bump", bump, "l0e", round(10 ** l0e, 3), "gate_e", round(gate_e, 3))
    if bump is not None:
        # refine onset near the bump with a band from the pre-bump data
        pre_rm = rm[:bump] if bump > 5 else rm[: max(1, bump)]
        band_log = l0e + 0.06
        if pre_rm:
            band_log = max(band_log, 2.0 * pct(pre_rm, 0.90) - l0e)
        oi = onset_from_band(tc, yc, rm, l0e, band_log, max(1, bump - 5))
        if oi is None:
            oi = bump
        t_on = tc[oi]
        pre_ok, post_ok, _, _ = confirm(ta, t_on)
        post = yc[oi:]
        m = len(post)
        third = max(3, m // 3)
        l_last = median(post[-third:])
        l_peak = pct(rolling_median(post, 5), 0.9)
        peak_excess = l_peak - l0e
        end_excess = l_last - l0e
        dbg("bump onset", oi, t_on, "peak", round(peak_excess, 3),
            "end", round(end_excess, 3), "pre_ok", pre_ok, "post_ok", post_ok)
        if (pre_ok and post_ok and peak_excess > max(0.15, 2.0 * sig_e)
                and end_excess < 0.5 * peak_excess):
            t_prev = tc[oi - 1] if oi > 0 else tc[0]
            onset = 0.5 * (t_prev + t_on)
            return "spike_recovery", round(min(max(onset, t[0]), t[-1]), 6)
        # otherwise fall through to the global search: the bump may be a
        # restart transient sitting before a real step, or an unconfirmed
        # excursion the global path will judge on its own merits.
    # ---- global change search ----
    med_y = median(yc)
    yc2 = [min(max(vv, med_y - 1.5), med_y + 1.5) for vv in yc]
    j1, sse1, j2, sse2, sse0, ps = best_splits(yc2, tc)
    sy, syy, st, stt, sty = ps

    def gate_for(j):
        sig = mad_sigma(yc[:j]) if j > 3 else 0.05
        if sig < 0.005:
            sig = 0.005
        return min(0.15, max(0.07, 2.0 * sig)), sig

    rise_ok = False
    if sse2 < 0.85 * sse1:
        d2 = median(yc[j2:]) - median(yc[:j2])
        sl = lin_slope(sy, st, stt, sty, j2, nc)
        if d2 > gate_for(j2)[0] and sl > 0:
            rise_ok = True
    j = j2 if rise_ok else j1
    sse_best = sse2 if rise_ok else sse1
    gate, sig_pre = gate_for(j)
    l0 = median(yc[:j])
    lpost = median(yc[j:])
    peak_all = pct(rm, 0.95) - l0
    dbg("j1", j1, tc[j1], "j2", j2, tc[j2], "rise", rise_ok,
        "sse", round(sse_best, 3), round(sse0, 3), "l0", round(10 ** l0, 3),
        "lpost", round(10 ** lpost, 3), "gate", round(gate, 3),
        "peak_all", round(peak_all, 3))
    if sse0 <= 0 or sse_best > 0.75 * sse0 or max(lpost - l0, peak_all) < gate:
        return tail_or_none(ta, tc, yc, sig_pre)
    # inactive->operating boundary: huge jump from a very tight pre
    # segment, with a further strong change inside the post segment
    for _ in range(2):
        pre_sig = mad_sigma(yc[:j])
        jump = 0.0
        if j >= 5 and j + 5 <= nc:
            jump = median(yc[j:j + 5]) - median(yc[j - 5:j])
        if pre_sig < 0.025 and jump > 0.4 and j + 12 < nc:
            pj1, psse1, pj2, psse2, psse0, _ = best_splits(
                yc2[j:], [x - tc[j] for x in tc[j:]])
            if psse0 > 0 and min(psse1, psse2) < 0.7 * psse0:
                off = j
                tc = tc[off:]
                yc = yc[off:]
                yc2 = yc2[off:]
                nc = len(tc)
                rm = rolling_median(yc, 5)
                j1, sse1, j2, sse2, sse0, ps = best_splits(yc2, tc)
                sy, syy, st, stt, sty = ps
                rise_ok = False
                if sse2 < 0.85 * sse1:
                    d2 = median(yc[j2:]) - median(yc[:j2])
                    sl = lin_slope(sy, st, stt, sty, j2, nc)
                    if d2 > gate_for(j2)[0] and sl > 0:
                        rise_ok = True
                j = j2 if rise_ok else j1
                sse_best = sse2 if rise_ok else sse1
                gate, sig_pre = gate_for(j)
                l0 = median(yc[:j])
                lpost = median(yc[j:])
                peak_all = pct(rm, 0.95) - l0
                if sse0 <= 0 or sse_best > 0.75 * sse0 or max(lpost - l0, peak_all) < gate:
                    return tail_or_none(ta, tc, yc, sig_pre)
                continue
        break
    # huge jump from a very tight pre segment, no further change inside:
    # an inactive prefix, not a step
    if True:
        pre_sig = mad_sigma(yc[:j])
        jump = 0.0
        if j >= 5 and j + 5 <= nc:
            jump = median(yc[j:j + 5]) - median(yc[j - 5:j])
        post_act_j = [x for x in ta if x >= tc[j]]
        post_span_j = (post_act_j[-1] - post_act_j[0]) if len(post_act_j) > 1 else 0.0
        if pre_sig < 0.02 and jump > 0.8 and len(post_act_j) >= 7 and post_span_j >= 14.0:
            dbg("tight huge jump -> inactive prefix")
            return "no_change", None
    # onset: first sustained band crossing
    pre_rm = rm[:j] if j > 5 else rm[: max(1, j)]
    band_log = l0 + 0.06
    if pre_rm:
        band_log = max(band_log, 2.0 * pct(pre_rm, 0.90) - l0)
    onset_idx = onset_from_band(tc, yc, rm, l0, band_log, 1)
    if onset_idx is None:
        onset_idx = j
    dbg("band", round(10 ** band_log, 3), "onset_idx", onset_idx, tc[onset_idx])
    t_on = tc[onset_idx]
    pre_ok, post_ok, _, _ = confirm(ta, t_on)
    if not (pre_ok and post_ok):
        post = yc[onset_idx:]
        if post:
            lend = median(post[-max(3, len(post) // 3):])
            if abs(lend - l0) < max(0.10, 3.0 * sig_pre):
                return "no_change", None
        return "insufficient_data", None
    post = yc[onset_idx:]
    m = len(post)
    third = max(3, m // 3)
    l_first = median(post[:third])
    l_last = median(post[-third:])
    l_peak = pct(rolling_median(post, 5), 0.9)
    peak_excess = l_peak - l0
    end_excess = l_last - l0
    dbg("shape l_first", round(10 ** l_first, 3), "l_last", round(10 ** l_last, 3),
        "l_peak", round(10 ** l_peak, 3), "l0", round(10 ** l0, 3))
    if peak_excess > max(0.18, 2.0 * sig_pre) and end_excess < 0.4 * peak_excess:
        label = "spike_recovery"
    elif (l_last - l0) > gate:
        post_rm = rolling_median(post, 5)
        thresh = l_last - max(0.03, 0.1 * max(0.0, l_last - l0))
        trans = None
        for i in range(len(post)):
            if post_rm[i] >= thresh and (i + 2 >= len(post) or post_rm[i + 1] >= thresh):
                trans = i
                break
        span_post = tc[-1] - t_on
        frac = 1.0
        if trans is not None and span_post > 0:
            frac = (tc[onset_idx + trans] - t_on) / span_post
        if frac >= 0.5 or (l_last - l_first) > max(0.15, 3.0 * sig_pre):
            label = "sustained_rise"
        else:
            label = "step_stable"
    else:
        return "no_change", None
    t_prev = tc[onset_idx - 1] if onset_idx > 0 else tc[0]
    onset = 0.5 * (t_prev + t_on)
    if label == "sustained_rise":
        # band crossing lags a gradual rise; fit the early rise in log
        # space and extrapolate back to just above baseline.
        w = yc[onset_idx:onset_idx + 20]
        tw = tc[onset_idx:onset_idx + 20]
        if len(w) >= 5:
            mw = len(w)
            mt = sum(tw) / mw
            my = sum(w) / mw
            den = sum((x - mt) ** 2 for x in tw)
            if den > 0:
                sl = sum((x - mt) * (yy - my) for x, yy in zip(tw, w)) / den
                if 0.002 < sl < 0.010:
                    # only for slow rises, where the band crossing lags
                    # badly; fast rises are already located by the band
                    cross = mt + (l0 + 0.02 - my) / sl
                    if t[0] <= cross <= t_on and 3.0 <= t_on - cross <= 25.0:
                        onset = cross
    onset = min(max(onset, t[0]), t[-1])
    return label, round(onset, 6)


def tail_or_none(ta, tc, yc, sig_pre):
    if len(yc) < 6:
        return "no_change", None
    base = median(yc[: max(6, len(yc) // 2)])
    band = base + max(0.07, 2.5 * sig_pre)
    tail = yc[-5:]
    elev = [i for i, vv in enumerate(tail) if vv > band]
    dbg("tail base", round(10 ** base, 3), "band", round(10 ** band, 3),
        "tail", [round(10 ** x, 3) for x in tail], "elev", len(elev),
        "sig", round(sig_pre, 3))
    if len(elev) >= 2:
        if tail[-1] < max(tail) - max(0.10, 2.0 * sig_pre):
            return "no_change", None
        # return to an earlier high regime: a *sustained* earlier run
        # (>=4 readings) at the elevated level, not a stray outlier
        elev_med = median([tail[i] for i in elev])
        early = yc[: max(6, len(yc) - 5)]
        run = []
        for vv in early:
            if vv > base + 0.07:
                run.append(vv)
            else:
                if len(run) >= 4 and abs(median(run) - elev_med) < 0.08:
                    return "no_change", None
                run = []
        if len(run) >= 4 and abs(median(run) - elev_med) < 0.08:
            return "no_change", None
        return "insufficient_data", None
    return "no_change", None


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    for name in sorted(os.listdir(in_dir)):
        if not name.endswith(".in"):
            continue
        with open(os.path.join(in_dir, name), "r", encoding="utf-8") as f:
            data = json.load(f)
        t = [float(x) for x in data["timestamps"]]
        v = [float(x) for x in data["values"]]
        label, onset = classify(t, v)
        out = {"label": label, "onset_time": onset}
        stem = name[:-3]
        with open(os.path.join(out_dir, stem + ".out"), "w", encoding="utf-8") as f:
            f.write(json.dumps(out) + "\n")


if __name__ == "__main__":
    main()
