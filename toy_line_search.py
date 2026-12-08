#!/usr/bin/env python3
"""Toy: line search - try a few scaled models under the nudge - Dec 7, 2026.
Adrian: "use a line search, try a few scaled models under the nudge."

TOY, same as before:
  answer = w1*x1 + w2*x2 + b, true [2.0, -1.0, 0.5], start [0,0,0]
  One normal backprop pass gives a nudge per weight.
  LINE SEARCH: try a few scaled versions of that nudge -
  weights = w + s * nudge, for s in [0, 0.5, 1, 2, 4, 8] -
  run each scaled model on the SAME question, keep the one
  with the lowest loss on that question. No true weights are
  used to pick s - only the loss you can see on the question.
  (The true weights are used only afterwards, to report how
  far the picked model actually is from true.)

  Second check, same script: line search over the damped
  error list instead (total nudge = nudge + alpha * error,
  alpha in [0, 0.25, 0.5, 0.75, 1.0, 1.5]) - picked by loss
  on the same question, same as above.

USAGE: python3 toy_line_search.py
Prints only. Writes no files.
"""
import numpy as np

TRUE = np.array([2.0, -1.0, 0.5])
LR = 0.1
SCALES = [0.0, 0.5, 1.0, 2.0, 4.0, 8.0]
ALPHAS = [0.0, 0.25, 0.5, 0.75, 1.0, 1.5]


def loss(w, x, y_star):
    return 0.5 * (float(w @ x) - y_star) ** 2


def nudge(w, x, y_star):
    r = float(w @ x) - y_star
    return -LR * r * x


def main():
    print("--- toy: line search, try a few scaled models under the nudge ---")
    print("  true [2.0, -1.0, 0.5], start [0, 0, 0], scales [0, 0.5, 1, 2, 4, 8]")
    print()
    print("=== A. line search on the normal nudge, one example x=[1, -0.5], target 3.0 ===")
    w = np.zeros(3)
    x = np.array([1.0, -0.5, 1.0])
    y_star = float(TRUE @ x)
    for k in range(10):
        d = nudge(w, x, y_star)
        best = None
        for s in SCALES:
            cand = w + s * d
            l = loss(cand, x, y_star)
            if best is None or l < best[1] - 1e-12:
                best = (s, l, cand)
        s, l, w = best
        print(f"  round {k+1}: nudge {np.round(d,3)}  picked scale {s}  loss after {l:.4f}"
              f"  weights {np.round(w,3)}  distance to true {np.linalg.norm(w-TRUE):.3f}")
    print(f"  after 10 rounds weights {np.round(w,3)} vs true {TRUE}")
    print()
    print("=== B. line search on the damped error list, same example ===")
    print("  total nudge = nudge + alpha * error, alpha in [0, 0.25, 0.5, 0.75, 1, 1.5]")
    w = np.zeros(3)
    for k in range(10):
        d = nudge(w, x, y_star)
        perfect = TRUE - w
        error = perfect - d
        best = None
        for a in ALPHAS:
            cand = w + d + a * error
            l = loss(cand, x, y_star)
            if best is None or l < best[1] - 1e-12:
                best = (a, l, cand)
        a, l, w = best
        print(f"  round {k+1}: error list {np.round(error,3)}  picked alpha {a}  loss after {l:.4f}"
              f"  weights {np.round(w,3)}  distance to true {np.linalg.norm(w-TRUE):.3f}")
    print(f"  after 10 rounds weights {np.round(w,3)} vs true {TRUE}")
    print()
    print("=== C. 200 examples, fixed scale 1 vs line search (normal nudge) ===")
    rng = np.random.default_rng(7)
    draws = []
    for _ in range(200):
        xr = rng.normal(0, 1, size=2)
        xx = np.array([xr[0], xr[1], 1.0])
        draws.append((xx, float(TRUE @ xx)))
    for mode in ("fixed s=1", "line search"):
        w = np.zeros(3)
        picks = []
        for x, y_star in draws:
            d = nudge(w, x, y_star)
            if mode == "fixed s=1":
                w = w + d
            else:
                best = None
                for s in SCALES:
                    cand = w + s * d
                    l = loss(cand, x, y_star)
                    if best is None or l < best[1] - 1e-12:
                        best = (s, l, cand)
                picks.append(best[0])
                w = best[2]
        print(f"  {mode}: distance to true {np.linalg.norm(w-TRUE):.2e}, "
              f"final weights {np.round(w,3)}" +
              (f", scales picked: { {s: picks.count(s) for s in SCALES} }" if picks else ""))


if __name__ == "__main__":
    main()
