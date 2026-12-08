#!/usr/bin/env python3
"""Toy: dampen the backprop error list, then backprop it - Dec 7, 2026.
Adrian: "shrink the residual by some factor like 0.5 to dampen
it, then backprop that damped list against that same question"

TOY, same as toy_correct_backprop.py:
  answer = w1*x1 + w2*x2 + b, true [2.0, -1.0, 0.5], start [0,0,0]
  One normal backprop pass gives a nudge per weight.
  Error list e = perfect nudge - nudge it gave, per weight.
  Dampen it: e_damped = 0.5 * e
  Then backprop that damped list against the SAME question:
  apply e_damped as a second nudge on top of the first one,
  on that same example. Total nudge = nudge + 0.5*e.
  Tally the error list before the correction, and again after
  it, so you can see what the damped pass did to the list.

  Honest note, in the code: in this toy the perfect nudge is
  known because the true weights are known. That is the point
  of the toy - to see the shape. In a real model the perfect
  nudge is NOT known, so the next step would be estimating it.

USAGE: python3 toy_damped.py
Prints only. Writes no files.
"""
import numpy as np

TRUE = np.array([2.0, -1.0, 0.5])
LR = 0.1
DAMP = 0.5


def backprop_nudge(w, x, y_star):
    y = float(w @ x)
    r = y - y_star
    return -LR * r * x, r


def main():
    print("--- toy: dampen the error list by 0.5, then backprop it ---")
    print("  true [2.0, -1.0, 0.5], start [0, 0, 0], damp factor 0.5")
    print()
    print("=== one example x=[1, -0.5], target 3.0, 10 rounds ===")
    print("  each round = normal pass, then damped error list as a second nudge")
    w = np.zeros(3)
    x = np.array([1.0, -0.5, 1.0])
    y_star = float(TRUE @ x)
    for k in range(10):
        nudge, r = backprop_nudge(w, x, y_star)
        perfect = TRUE - w
        error = perfect - nudge
        damped = DAMP * error
        w_after_first = w + nudge
        w = w + nudge + damped
        error_after = TRUE - w  # what is left after the damped pass
        print(f"  round {k+1}: nudge {np.round(nudge,3)}  error list {np.round(error,3)}"
              f"  damped {np.round(damped,3)}  weights after {np.round(w,3)}"
              f"  error left {np.round(error_after,3)} mean|left| {np.mean(np.abs(error_after)):.3f}")
    print(f"  after 10 rounds weights {np.round(w,3)} vs true {TRUE}, distance {np.linalg.norm(w-TRUE):.4f}")
    print()
    print("=== 200 examples, damp factor 0 vs 0.5 vs 1.0 ===")
    rng = np.random.default_rng(7)
    draws = []
    for _ in range(200):
        xr = rng.normal(0, 1, size=2)
        xx = np.array([xr[0], xr[1], 1.0])
        draws.append((xx, float(TRUE @ xx)))
    for damp in (0.0, 0.5, 1.0):
        w = np.zeros(3)
        errs = []
        for x, y_star in draws:
            nudge, r = backprop_nudge(w, x, y_star)
            perfect = TRUE - w
            error = perfect - nudge
            errs.append(np.mean(np.abs(error)))
            w = w + nudge + damp * error
        print(f"  damp {damp}: distance to true {np.linalg.norm(w-TRUE):.2e}, "
              f"mean|error list| before correction {np.mean(errs):.3f}, final weights {np.round(w,3)}")
    print()
    print("read it: the damped list is half the miss. Adding it moves")
    print("the weights halfway to perfect on that example, so what is")
    print("left after the pass is the other half of the list.")


if __name__ == "__main__":
    main()
