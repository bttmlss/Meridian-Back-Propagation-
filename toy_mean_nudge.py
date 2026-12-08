#!/usr/bin/env python3
"""Toy: mean-nudge correction, Adrian's 5 steps - Dec 7, 2026.
Adrian:
  1. run backprop on the question the model got wrong.
  2. subtract each weights old value from the new value to get
     each weights nudge.
  3. average all those nudges into one number, mean or other averages.
  4. run a forward pass prop using that average as the correction
     for the previous backprop.
  5. benchmark the model more using the same question or different
     questions.

TOY, same as before: answer = w1*x1 + w2*x2 + b,
true [2.0, -1.0, 0.5], start [0,0,0], lr 0.1.
Wrong question: x=[1, -0.5], target 3.0, model answers 0.

STEP 4, made explicit (two readings, both tested):
  A. uniform: add the mean nudge, the same number, to EVERY weight.
     w = w + mean_nudge
  B. signed: add the mean size, in each weight's OWN direction.
     w = w + mean_abs_nudge * sign(nudge per weight)
  Both use the average as the correction. A is the literal
  "one number as the correction", B is the same number used
  per-weight in its own direction.

USAGE: python3 toy_mean_nudge.py
Prints only. Writes no files.
"""
import numpy as np

TRUE = np.array([2.0, -1.0, 0.5])
LR = 0.1


def loss(w, x, y_star):
    return 0.5 * (float(w @ x) - y_star) ** 2


def main():
    print("--- toy: mean-nudge correction, Adrian's 5 steps ---")
    print("  true [2.0, -1.0, 0.5], start [0, 0, 0], wrong question x=[1, -0.5], target 3.0")
    print()
    print("=== steps 1-3, one backprop pass on the wrong question ===")
    w_old = np.zeros(3)
    x = np.array([1.0, -0.5, 1.0])
    y_star = float(TRUE @ x)
    r = float(w_old @ x) - y_star
    grad = r * x
    nudge = -LR * grad
    w_new = w_old + nudge
    mean_nudge = float(np.mean(nudge))
    median_nudge = float(np.median(nudge))
    mean_abs = float(np.mean(np.abs(nudge)))
    print(f"  step 1: answer {float(w_old @ x):.1f}, target {y_star:.1f} - wrong, loss {loss(w_old, x, y_star):.3f}")
    print(f"  step 2: nudge per weight = new - old = {np.round(nudge,3)}")
    print(f"  step 3: mean {mean_nudge:.3f}, median {median_nudge:.3f}, mean |nudge| {mean_abs:.3f}")
    print()
    print("=== step 4, apply the average as the correction ===")
    w_a = w_new + mean_nudge
    w_b = w_new + mean_abs * np.sign(nudge)
    w_none = w_new.copy()
    for name, w in [("no correction", w_none), ("A uniform mean", w_a), ("B signed mean size", w_b)]:
        print(f"  {name}: weights {np.round(w,3)}  loss on same question {loss(w, x, y_star):.3f}"
              f"  distance to true {np.linalg.norm(w-TRUE):.3f}")
    print()
    print("=== step 5, benchmark on different questions (20 fresh, seed 99) ===")
    rng = np.random.default_rng(99)
    for name, w in [("no correction", w_none), ("A uniform mean", w_a), ("B signed mean size", w_b)]:
        errs = []
        for _ in range(20):
            xr = rng.normal(0, 1, size=2)
            xx = np.array([xr[0], xr[1], 1.0])
            errs.append(abs(float(w @ xx) - float(TRUE @ xx)))
        # reset rng per model so all see the same 20 questions
        rng = np.random.default_rng(99)
        print(f"  {name}: mean |answer error| on fresh {np.mean(errs):.3f},"
              f" worst {np.max(errs):.3f}, off by >0.5: {sum(v > 0.5 for v in errs)}/20")
    print()
    print("=== step 5, 200 examples, correction every example ===")
    rng = np.random.default_rng(7)
    draws = []
    for _ in range(200):
        xr = rng.normal(0, 1, size=2)
        xx = np.array([xr[0], xr[1], 1.0])
        draws.append((xx, float(TRUE @ xx)))
    for name, mode in [("no correction", "none"), ("A uniform mean", "A"), ("B signed mean size", "B")]:
        w = np.zeros(3)
        for xx, ys in draws:
            w_old = w.copy()
            r = float(w @ xx) - ys
            w = w - LR * r * xx
            nudge = w - w_old
            if mode == "A":
                w = w + float(np.mean(nudge))
            elif mode == "B":
                w = w + float(np.mean(np.abs(nudge))) * np.sign(nudge)
        print(f"  {name}: distance to true after 200 {np.linalg.norm(w-TRUE):.4f}, weights {np.round(w,3)}")


if __name__ == "__main__":
    main()
