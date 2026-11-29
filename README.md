# Vibration Trend Classification and Onset Estimation

Pure-stdlib Python 3 program (`main.py`, no third-party imports) that reads
one JSON line per `.in` file from `MAKEFUN_INPUT_DIR` (default `/input`) and
writes one JSON line `{"label": ..., "onset_time": ...}` per `.out` file to
`MAKEFUN_OUTPUT_DIR` (default `/output`), same stem.

## Approach (all in log10 amplitude space)

1. **Inactive floor readings** — the lowest tight cluster separated by a
   log gap (≥0.18 dex) from the operating level, accepted only when the
   floor readings are interleaved in time with operating readings (so a
   genuine low pre-change baseline is never mistaken for floor). A lone
   low prefix that is never interleaved is handled downstream instead.
2. **Glitches** — isolated single readings far from agreeing neighbours
   are excluded from level fitting, but still count as active readings
   for the insufficient-data rules.
3. **Rules A/B** — fewer than 15 active readings, or active span < 14
   days, is `insufficient_data`.
4. **Spike first** — a rolling-median excursion above the early baseline
   that later returns toward it (a step or rise never returns). A
   confirmed spike (≥6 pre readings spanning ≥10 d, ≥7 post readings
   spanning ≥14 d, clear peak, mostly recovered end) is
   `spike_recovery`.
5. **Global change search** — piecewise flat vs flat+linear least squares
   over the cleaned series (prefix sums, O(n)) decides whether any
   change exists and gives a rough split. A huge jump from a very tight
   pre segment with a further change inside the post segment is treated
   as an inactive→operating boundary, not the change; a huge jump from
   a very tight pre segment with a long, flat post segment is an
   inactive prefix, not a step.
6. **Onset** — first sustained crossing (3 consecutive rolling medians)
   of a band set at twice the pre-change rolling-median excursion above
   the baseline, guarded by the following readings staying high.
   Onset is the midpoint of the bracketing active readings (the
   generator places the true onset at the midpoint of the two readings
   straddling it). For slow sustained rises the early-rise line is
   extrapolated back to baseline (bounded correction).
7. **Shape** — from the post-onset segment: recovered end ⇒ spike;
   time to reach 95% of the end level short vs the post span ⇒ step,
   otherwise the level keeps climbing ⇒ sustained rise.
8. **Rule C / unconfirmed** — a departure with only 2–5 elevated tail
   readings (not a decay, not a return to an earlier sustained high
   regime) is `insufficient_data`; a departure that returns to
   baseline, or no departure at all, is `no_change`.

Deterministic (same input → identical output bytes), no randomness, no
network, no writes outside the output dir. Runtime ~0.4 s for
n = 30000 readings (cap 1.2 s).

## Local results

- Dev examples: 8/8 pass with the provided checker
  (dev-1 rise onset 41.27 vs 42.09; dev-4 step 74.088 exact;
  dev-6 step 50.385 vs 50.99; dev-7 spike 38.708 vs 38.99).
- Synthetic stress tests (own generator: irregular sampling, gaps,
  floor stretches, glitches, restart transients, recurring levels,
  cycles, heavy-tail/correlated noise, all 5 labels incl. rules
  A/B/C): ~63–71/100 across seeds; onset error median 0.0 d when the
  label is right. Weakest on very slow/accelerating rises over long
  spans, where the early departure sits below the noise floor.
