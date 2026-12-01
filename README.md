# Vibration Trend Classification

Classifies an irregularly sampled vibration series into one of
sustained_rise, step_stable, spike_recovery, no_change or
insufficient_data, and estimates the onset time of a change.

Approach: separate low inactive (floor) readings from active ones
(minimum-multiple and Otsu candidate cuts with purity checks), estimate
point noise from successive differences, locate the onset with a
windowed jump scan guarded by the whole pre-onset level, apply the
brief's confirmation gates (rules A/B/C and the ambiguous zone), then
split spike vs persistent shapes by how far the tail settles back, and
refine the onset with a hysteresis first-crossing walk.
