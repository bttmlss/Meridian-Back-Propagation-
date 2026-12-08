# Correcting Back-Prop

Dec 7, 2026. Adrian's idea, in his words: correct the backprop
itself — calculate the error of the last backprop pass. Backprop
hands you a residual for each weight, the difference between the
nudge it gave and the nudge that would have been perfect. Stack
each weight's error into a list and treat that list as a new target.

## What worked

Increasing the step size 10x. At the normal step size each
weight moved only about 0.00000007 per pass — too small to
catch, and the model only got 74% right on fresh questions.
At 10x the step size each weight moved about 0.00000047 per
pass, enough to catch, and the model was able to learn:
100% on the trained questions, 97% on fresh ones. The
correction itself still did nothing at 10x — all three
versions landed the same. What worked was the bigger step,
not the correction.

Plain results, in short:

- The error list shrinks on the one question in front of it, but
  it does not make the model answer fresh questions better.
  In the toy, one weight's error even gets worse while the others
  improve. On fresh questions the line-search model folds.
- Damping the error list by half helps in the toy — what's left
  halves every round — but in Qwen a full second pass helps more
  than a half one, at the same cost.
- Averaging all the nudges into one number does nothing in Qwen.
  The average over 18.4M weights is basically zero, far below
  what the model can even store. Subtracting the average is
  worse than adding it, in the toy.
- Step size matters more than the correction. In Qwen, fresh
  questions: normal step 74%, 5x 95%, 10x 97%, 100x 15% — the
  big step wrecks the training. In the toy, 5x works, 10x blows up.

## Files

Toy first (true weights known, so the perfect nudge is known):

- `toy_correct_backprop.py` — the error list, per weight.
- `toy_damped.py` — shrink the list by 0.5, add it back.
- `toy_line_search.py` — try scaled nudges, keep the best loss.
- `toy_line_search_holdout.py` — test it on fresh questions.
- `toy_mean_nudge.py` — average all nudges into one number, add it.
- `toy_mean_nudge_subtract.py` — subtract that average instead.

Qwen3.5-0.8B (last layer + norm only, 18.4M weights, CPU):

- `qwen35_multi_pass.py` — the original multi-pass run, for context.
- `qwen35_error_correction.py` — leftover gradient as the error
  signal, damped 0.5, vs a full second pass.
- `qwen35_mean_nudge.py` — the average-nudge correction, 1x step.
- `qwen35_mean_nudge_lr5x.py` — same, 5x step.
- `qwen35_mean_nudge_lr10x.py` — same, 10x step.
- `qwen35_mean_nudge_lr100x.py` — same, 100x step.
- `error_correction_shape.png` — how the error falls, pass by pass.

The Qwen scripts need the model at `~/workspace/models/qwen3.5-0.8b`
and the `llm` venv (`~/workspace/venvs/llm/bin/python`). They print
only and write no files.
