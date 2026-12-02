"""Vibration trend classification and onset estimation.

Reads one JSON line {"timestamps": [...], "values": [...]} from the file in
MAKEFUN_INPUT_DIR and writes one JSON line {"label": ..., "onset_time": ...}
to the matching file in MAKEFUN_OUTPUT_DIR.

Method (all deterministic, standard library only):
  1. Drop low "floor" readings logged while the sensor is inactive: in log
     space the floor cluster sits far below the active levels, and the
     split that best separates the two clusters (Otsu) marks its edge.
     A large low cluster that is one contiguous block in time, stable,
     and before its plateau is kept: that is a pre-step baseline, not a
     floor (a floor's readings are scattered through the series).
  2. Rules A/B on the active readings (count < 15, or span < 14 days)
     -> insufficient_data.
  3. Median-5 smoothing kills isolated glitches and damps daily/weekly
     cycles. Baseline and end levels are medians of the first/last
     readings, so a few stray values cannot move them.
  4. A spike is a multi-reading, multi-day elevation that recovers most
     of the way toward the baseline; a restart transient is shorter and
     fewer readings, so it does not qualify.
  5. A persistent end change is split into sustained_rise vs step_stable
     by how wide the transition itself is: a step traverses the 40%-80%
     band between baseline and end level within a day or two, a rise
     takes days to cross it.
  6. Onset is found by walking back from the change to where the smoothed
     series last sat at baseline, and reported as the midpoint of the two
     readings bracketing that departure. A large step refines its onset
     with the midpoint between baseline and end level (a cycle peak
     before the step cannot reach it); a spike's onset is the
     half-height boundary of its elevated region.
  7. Rule C: a clear departure confined to the last 2-5 elevated active
     readings, less than 7 days from the midpoint bracketing it,
     -> insufficient_data (unless it is a return to an earlier high regime
     or a decaying restart transient).
"""

import json
import math
import os
import statistics
import sys

LABELS = ("sustained_rise", "step_stable", "spike_recovery", "no_change",
          "insufficient_data")

# log-space gaps / margins (values are positive amplitudes, changes are
# multiplicative, so everything below works in log space).
FLOOR_GAP = math.log(1.25)     # floor cluster sits >= 1.25x below active level
CHANGE_MIN = 0.16              # log ratio that counts as a persistent change
SPIKE_MIN = 0.35               # log ratio that counts as a spike peak
TAIL_ELEV = 0.25               # smoothed level that counts as "elevated" tail
TAIL_CLEAR = 0.30              # tail median must clear baseline by this much
C_MAX_DAYS = 7.0               # rule C time limit
RISE_DAYS = 4.0                # transition longer than this is a rise


def median(xs):
    return statistics.median(xs)


def mad(xs, centre):
    return statistics.median([abs(x - centre) for x in xs])


def median_filter(y, half=2):
    """Centred median filter; edges use the available window."""
    n = len(y)
    out = []
    for i in range(n):
        lo = i - half
        if lo < 0:
            lo = 0
        hi = i + half + 1
        if hi > n:
            hi = n
        out.append(median(y[lo:hi]))
    return out


def first_gap_cut(vals):
    """Split index separating the low floor cluster from active readings.

    Among the log-gaps at least FLOOR_GAP wide, pick the split maximising
    Otsu's between-class variance (w0*w1*(mean1-mean0)^2), requiring the
    two cluster means to differ by at least 0.8 in log space and the
    upper side to hold at least 3 readings. Otsu's weighting keeps a lone
    glitch far above the baseline from winning: its upper side is tiny.
    A single first gap is not enough: the floor readings themselves can
    span a 1.5x range, so a small gap inside the floor must not be
    mistaken for its edge. Returns (order, cut).
    """
    order = sorted(range(len(vals)), key=lambda i: vals[i])
    logs = [math.log(vals[i]) for i in order]
    n = len(logs)
    if n < 2:
        return order, 0
    prefix = [0.0]
    for x in logs:
        prefix.append(prefix[-1] + x)
    best_cut = 0
    best_score = 0.0
    for c in range(1, n):
        if n - c < 3:
            continue
        if logs[c] - logs[c - 1] < FLOOR_GAP:
            continue
        m0 = prefix[c] / c
        m1 = (prefix[n] - prefix[c]) / (n - c)
        if m1 - m0 < 0.8:
            continue
        score = (c / n) * ((n - c) / n) * (m1 - m0) ** 2
        if score > best_score:
            best_score = score
            best_cut = c
    return order, best_cut


def classify(ts, vs):
    n = len(ts)
    if n == 0:
        return "insufficient_data", None
    pairs = sorted(zip(ts, vs))
    t = [p[0] for p in pairs]
    v = [p[1] for p in pairs]
    # Values are positive amplitudes; guard against a non-positive value.
    v = [x if x > 0 else 1e-12 for x in v]
    y = [math.log(x) for x in v]

    # ---- 1. floor readings -------------------------------------------
    order, cut = first_gap_cut(v)
    floor = set()
    if cut:
        low_idx = order[:cut]
        high_idx = order[cut:]
        keep_as_baseline = False
        if len(low_idx) >= 10 and len(high_idx) >= 7:
            lt = [t[i] for i in low_idx]
            ht = [t[i] for i in high_idx]
            low_span = max(lt) - min(lt)
            high_span = max(ht) - min(ht)
            # A pre-step baseline sits far below its plateau for a big
            # step (up to ~50x), so the ratio alone cannot tell it from a
            # floor: what distinguishes them is time. A baseline is one
            # contiguous block before the plateau, with (almost) no
            # plateau readings mixed into its span; floor readings are
            # interleaved with the active level through the series
            # (inactive runs and singletons), including after the step.
            # A few floor readings after the step may sit in the low
            # cluster, so that direction is allowed a larger share.
            lt_s = sorted(lt)
            ht_s = sorted(ht)
            p80_low = lt_s[int(0.8 * (len(lt_s) - 1))]
            p20_high = ht_s[int(0.2 * (len(ht_s) - 1))]
            frac_high_before = sum(1 for x in ht if x < p80_low) / len(ht)
            frac_low_after = sum(1 for x in lt if x > p20_high) / len(lt)
            ratio = median([y[i] for i in high_idx]) \
                - median([y[i] for i in low_idx])
            if (low_span >= 10 and high_span >= 14
                    and frac_high_before < 0.10 and frac_low_after < 0.30
                    and ratio < math.log(50)):
                # Cleanly separated in time, both regimes long-lived:
                # the low cluster is a pre-step baseline, not a floor.
                # Both clusters must also be stable regimes on their own.
                by_time = sorted(low_idx, key=lambda i: t[i])
                half = len(by_time) // 2
                m1 = median([y[i] for i in by_time[:half]])
                m2 = median([y[i] for i in by_time[half:]])
                by_time_h = sorted(high_idx, key=lambda i: t[i])
                half_h = len(by_time_h) // 2
                h1 = median([y[i] for i in by_time_h[:half_h]])
                h2 = median([y[i] for i in by_time_h[half_h:]])
                if abs(m1 - m2) < 0.15 and abs(h1 - h2) < 0.5:
                    keep_as_baseline = True
        if not keep_as_baseline:
            floor = set(low_idx)

    at = [t[i] for i in range(n) if i not in floor]
    ay = [y[i] for i in range(n) if i not in floor]
    na = len(at)
    # ---- 2. rules A and B --------------------------------------------
    if na < 15:
        return "insufficient_data", None
    if at[-1] - at[0] < 14:
        return "insufficient_data", None

    s = median_filter(ay, 2)

    # Baseline: first readings inside 10 days, clamped to [6, 12]. A
    # longer window was tried and reverted: it pulls in the restart
    # transient's decay and cycle peaks and biases the baseline up.
    m = 6
    while m < 12 and m < na and at[m] - at[0] <= 10:
        m += 1
    b0 = median(ay[:m])
    # Noise from the baseline window with its top quartile dropped: a
    # restart transient or a lone glitch sitting in the window must not
    # inflate the noise estimate, while the cycle spread survives.
    base_sorted = sorted(ay[:m])
    keep = base_sorted[:max(1, (3 * len(base_sorted)) // 4)]
    s0 = 1.4826 * mad(keep, median(keep))
    if s0 < 0.03:
        s0 = 0.03
    if s0 > 0.25:
        s0 = 0.25
    # End level: last readings spanning at least 14 days (up to 25).
    # The last few readings are often a burst at one timestamp, a single
    # cycle phase; a window that short would read a cycle trough or peak
    # as the end level and hide a small step.
    m2 = 6
    while m2 < 25 and m2 < na and at[-1] - at[-1 - m2] <= 14:
        m2 += 1
    end_level = median(ay[-m2:])
    thr = b0 + max(0.12, 2.0 * s0)

    def onset_from(anchor):
        """Midpoint bracketing the departure, walking back from anchor.

        Walks back to where the smoothed series last sat at baseline (two
        consecutive readings at or below thr).
        """
        j = None
        for k in range(anchor, -1, -1):
            if s[k] <= thr and (k == 0 or s[k - 1] <= thr):
                j = k
                break
        if j is None:
            return at[anchor], anchor
        # First index after j whose smoothed value is above thr.
        j2 = None
        for k in range(j + 1, anchor + 1):
            if s[k] > thr and (k + 1 >= na or s[k + 1] > thr):
                j2 = k
                break
        if j2 is None:
            return at[anchor], anchor
        if j2 == 0:
            return at[0], 0
        return (at[j2 - 1] + at[j2]) / 2.0, j2

    def best_split(upto):
        """Split maximising the level shift, with the brief's confirmed
        change requirements: >= 6 readings spanning >= 10 days before,
        >= 7 readings spanning >= 14 days after. Returns (k, l1, l2)."""
        best = None
        best_diff = 0.0
        for k in range(6, upto - 6):
            if at[k - 1] - at[0] < 10:
                continue
            if upto - k < 7 or at[upto - 1] - at[k] < 14:
                continue
            l1 = median(ay[max(0, k - 12):k])
            l2 = median(ay[k:min(upto, k + 12)])
            if abs(l2 - l1) > abs(best_diff):
                best_diff = l2 - l1
                best = (k, l1, l2)
        return best, best_diff

    # ---- 3. spike ------------------------------------------------------
    # The spike check uses a median-3 series, not the median-5 used
    # elsewhere: after a bimodal cut the active readings can be sparse
    # (one per few days), and a median-5 window spanning ~2 weeks washes
    # a genuine spike out, while a median-3 still kills isolated
    # glitches (they are never adjacent) and damps the cycle enough.
    s3 = median_filter(ay, 1)
    peak = max(s3)
    ip = s3.index(peak)
    if peak - b0 >= SPIKE_MIN:
        half = b0 + 0.5 * (peak - b0)
        lo = ip
        while lo > 0 and s3[lo - 1] > half:
            lo -= 1
        hi = ip
        while hi < na - 1 and s3[hi + 1] > half:
            hi += 1
        count = hi - lo + 1
        span = at[hi] - at[lo]
        # An elevation right after a restart (long gap / floor run) needs
        # more evidence before it counts as a spike rather than a transient.
        after_restart = lo > 0 and at[lo] - at[lo - 1] >= 7
        need_count = 8 if after_restart else 4
        need_span = 4.0 if after_restart else 2.5
        recovered = [k for k in range(hi + 1, na) if s3[k] < half]
        # A spike needs several elevated readings, but with sparse
        # sampling a genuine spike can show only 3: allow 3 if they span
        # a week and the peak is large. A restart transient is only ~1.5x
        # (0.4 log), so the 0.5 peak requirement keeps it out.
        enough = (count >= need_count and span >= need_span) or \
            (count >= 3 and span >= 7.0 and peak - b0 >= 0.5)
        if (enough
                and end_level - b0 < 0.5 * (peak - b0)
                and peak - end_level >= SPIKE_MIN
                and len(recovered) >= 3):
            # Onset is the half-height boundary: a spike rises abruptly,
            # so the series crosses half-height at the onset, while a
            # cycle peak before it stays below half-height and cannot
            # pull the onset early the way a baseline walk-back can.
            onset = (at[lo - 1] + at[lo]) / 2.0 if lo > 0 else at[0]
            return "spike_recovery", onset

    # ---- 4. rule C: departure only in the last few readings -----------
    # Checked before a persistent change: a tail-only departure inflates
    # the end level, so the change search below would mistake it for one.
    a = na
    while a > 0 and s[a - 1] > b0 + TAIL_ELEV:
        a -= 1
    if a < na:
        tail_idx = [i for i in range(a, na)
                    if ay[i] > b0 + TAIL_ELEV
                    and not (0 < i < na - 1
                             and ay[i] - max(ay[i - 1], ay[i + 1]) > 0.4)]
        if 2 <= len(tail_idx) <= 5:
            tail_med = median([ay[i] for i in tail_idx])
            earlier_max = max(s[:a]) if a > 0 else b0
            decaying = s[-1] < s[a] - 0.15
            if tail_med - b0 > TAIL_CLEAR and not decaying \
                    and tail_med > earlier_max + 0.10:
                t_last = at[-1]
                t_first_tail = at[tail_idx[0]]
                t_last_pre = at[a - 1] if a > 0 else at[0]
                mid = (t_last_pre + t_first_tail) / 2.0
                if t_last - mid < C_MAX_DAYS:
                    return "insufficient_data", None
                return "step_stable", mid

    # ---- 5. persistent change: best split ------------------------------
    (best, best_diff) = best_split(na)
    if best is not None and abs(best_diff) >= 0.16 \
            and max(best[2], end_level) - b0 >= CHANGE_MIN:
        best_k, l1, l2 = best
        # The elevation must persist to the end: a spike that the spike
        # check missed still recovers, so its end level falls short.
        if end_level - l1 >= 0.5 * (l2 - l1):
            onset, j_on = onset_from(best_k)
            # Rise vs step: how wide the transition itself is. A step
            # jumps from near-baseline to near-plateau within a reading
            # or two (abrupt, or a short ramp); a rise traverses the
            # 40%-90% band over days. The lower band edge is 40%, not
            # 20%: a cycle peak before the change can cross the 20%
            # level and make a step look wide. Measuring the band width,
            # not the delay from the onset, keeps a walk-back that
            # stopped a few days early (cycle peak) from turning a step
            # into a rise.
            def first_cross(level):
                for k in range(j_on, na - 1):
                    if s[k] > level and s[k + 1] > level:
                        return at[k]
                for k in range(j_on, na):
                    if s[k] > level:
                        return at[k]
                return None
            t40 = first_cross(b0 + 0.4 * (end_level - b0))
            t80 = first_cross(b0 + 0.8 * (end_level - b0))
            # The width that counts as a rise scales with the change:
            # for a small change the 40-80% band is narrow, so a weekly
            # cycle alone can delay the 80% crossing by up to a week and
            # fake a wide transition. A small change needs a clearly
            # longer transition to count as a rise.
            rise_width = RISE_DAYS if end_level - b0 >= 0.5 else 10.0
            if t40 is not None and t80 is not None \
                    and t80 - t40 > rise_width:
                return "sustained_rise", onset
            # A step: refine the onset with the midpoint between the
            # baseline and the end level. The step jumps straight past
            # it, while a cycle peak before the step does not reach it,
            # so the walk-back cannot stop early on a cycle. Only for
            # large changes: for a small step the midpoint sits inside
            # the baseline noise and the walk-back would stop anywhere
            # in the pre-step region.
            if end_level - b0 >= 0.5:
                mid = b0 + 0.5 * (end_level - b0)
                # Anchor at the end of the series (on the plateau), not
                # at the split: the split itself can sit on a cycle peak
                # before the step, and a walk-back from there cannot
                # reach the step at all.
                j = None
                for k in range(na - 1, -1, -1):
                    if s[k] <= mid and (k == 0 or s[k - 1] <= mid):
                        j = k
                        break
                if j is not None:
                    j2 = None
                    for k in range(j + 1, na):
                        if s[k] > mid and (k + 1 >= na or s[k + 1] > mid):
                            j2 = k
                            break
                    if j2 is not None and j2 > 0:
                        onset = (at[j2 - 1] + at[j2]) / 2.0
            return "step_stable", onset
    return "no_change", None


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    names = [f for f in os.listdir(in_dir) if f.endswith(".in")]
    for name in sorted(names):
        stem = name[:-3]
        with open(os.path.join(in_dir, name), "r", encoding="utf-8") as fh:
            data = json.load(fh)
        label, onset = classify(data["timestamps"], data["values"])
        out = {"label": label,
               "onset_time": None if onset is None else round(onset, 4)}
        os.makedirs(out_dir, exist_ok=True)
        with open(os.path.join(out_dir, stem + ".out"), "w",
                  encoding="utf-8") as fh:
            fh.write(json.dumps(out) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
