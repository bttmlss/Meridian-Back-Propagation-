#!/usr/bin/env python3
"""Toy: SUBTRACT the average nudge - Dec 7, 2026.
Adrian: "try subtracting the average in the toy"

Same toy as toy_mean_nudge.py: answer = w1*x1 + w2*x2 + b,
true [2.0, -1.0, 0.5], start [0,0,0], lr 0.1.
Wrong question: x=[1, -0.5], target 3.0.
One backprop pass gives nudges [0.3, -0.15, 0.3],
mean 0.15, mean |nudge| 0.25.

Now SUBTRACT instead of add, both readings:
  A. uniform: w = w_new - mean nudge (same number off every weight)
  B. signed: w = w_new - mean |nudge| * sign(nudge per weight)
     (each weight moves by the mean size, opposite its own direction)
Compared against adding, from toy_mean_nudge.py:
  add A: loss 2.205, distance 1.845
  add B: loss 1.445, distance 1.570
  none:  loss 2.703, distance 1.911

USAGE: python3 toy_mean_nudge_subtract.py
Prints only. Writes no files.
"""
import numpy as np

TRUE = np.array([2.0, -1.0, 0.5])
LR = 0.1


def loss(w, x, y_star):
    return 0.5 * (float(w @ x) - y_star) ** 2


def main():
    print("--- toy: subtract the average nudge ---")
    w_old = np.zeros(3)
    x = np.array([1.0, -0.5, 1.0])
    y_star = float(TRUE @ x)
    r = float(w_old @ x) - y_star
    nudge = -LR * r * x
    w_new = w_old + nudge
    mean_nudge = float(np.mean(nudge))
    mean_abs = float(np.mean(np.abs(nudge)))
    print(f"  nudges {np.round(nudge,3)}, mean {mean_nudge:.3f}, mean |nudge| {mean_abs:.3f}")
    print()
    models = {
        "add A (uniform mean)": w_new + mean_nudge,
        "subtract A (uniform mean)": w_new - mean_nudge,
        "add B (signed mean size)": w_new + mean_abs * np.sign(nudge),
        "subtract B (signed mean size)": w_new - mean_abs * np.sign(nudge),
        "no correction": w_new.copy(),
    }
    print("=== same question, x=[1, -0.5], target 3.0 ===")
    for name, w in models.items():
        print(f"  {name}: weights {np.round(w,3)}  loss {loss(w, x, y_star):.3f}"
              f"  distance to true {np.linalg.norm(w-TRUE):.3f}")
    print()
    print("=== different questions, 20 fresh, seed 99 ===")
    for name, w in models.items():
        rng = np.random.default_rng(99)
        errs = []
        for _ in range(20):
            xr = rng.normal(0, 1, size=2)
            xx = np.array([xr[0], xr[1], 1.0])
            errs.append(abs(float(w @ xx) - float(TRUE @ xx)))
        print(f"  {name}: mean |answer error| {np.mean(errs):.3f},"
              f" worst {np.max(errs):.3f}, off by >0.5: {sum(v > 0.5 for v in errs)}/20")
    print()
    print("=== 200 examples, subtract every example ===")
    rng = np.random.default_rng(7)
    draws = []
    for _ in range(200):
        xr = rng.normal(0, 1, size=2)
        xx = np.array([xr[0], xr[1], 1.0])
        draws.append((xx, float(TRUE @ xx)))
    for name, mode in [("subtract A", "A"), ("subtract B", "B")]:
        w = np.zeros(3)
        for xx, ys in draws:
            w_old = w.copy()
            r = float(w @ xx) - ys
            w = w - LR * r * xx
            nudge = w - w_old
            if mode == "A":
                w = w - float(np.mean(nudge))
            else:
                w = w - float(np.mean(np.abs(nudge))) * np.sign(nudge)
        print(f"  {name}: distance to true after 200 {np.linalg.norm(w-TRUE):.2e}, weights {np.round(w,3)}")


if __name__ == "__main__":
    main()
