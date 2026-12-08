#!/usr/bin/env python3
"""Toy: test the line-search model on different questions, see if it folds.
Dec 7, 2026. Adrian: "test it on different questions to see if it folds"

SETUP, same toy as before:
  answer = w1*x1 + w2*x2 + b, true [2.0, -1.0, 0.5]
  Train each model ONLY on one question, x=[1, -0.5], target 3.0,
  10 rounds, then test them all on fresh questions they never saw.
  Models:
    A. plain backprop, 10 passes, no correction
    B. line search on the nudge, scales [0, 0.5, 1, 2, 4, 8], lowest
       loss on the trained question wins each round
    C. damped error list, 0.5, 10 rounds (oracle - knows true weights)
  Fresh questions: 20 random, seed 99, plus 4 hand-picked ones.
  Score: mean |answer - true answer| on fresh questions, and the
  answer on each hand-picked question vs the true answer.

USAGE: python3 toy_line_search_holdout.py
Prints only. Writes no files.
"""
import numpy as np

TRUE = np.array([2.0, -1.0, 0.5])
LR = 0.1
SCALES = [0.0, 0.5, 1.0, 2.0, 4.0, 8.0]


def loss(w, x, y_star):
    return 0.5 * (float(w @ x) - y_star) ** 2


def nudge(w, x, y_star):
    r = float(w @ x) - y_star
    return -LR * r * x


def train_plain(x, y_star, rounds=10):
    w = np.zeros(3)
    for _ in range(rounds):
        w = w + nudge(w, x, y_star)
    return w


def train_line_search(x, y_star, rounds=10):
    w = np.zeros(3)
    for _ in range(rounds):
        d = nudge(w, x, y_star)
        best = None
        for s in SCALES:
            cand = w + s * d
            l = loss(cand, x, y_star)
            if best is None or l < best[1] - 1e-12:
                best = (s, l, cand)
        w = best[2]
    return w


def train_damped(x, y_star, rounds=10):
    w = np.zeros(3)
    for _ in range(rounds):
        d = nudge(w, x, y_star)
        error = (TRUE - w) - d
        w = w + d + 0.5 * error
    return w


def main():
    x_train = np.array([1.0, -0.5, 1.0])
    y_train = float(TRUE @ x_train)
    models = {
        "A plain": train_plain(x_train, y_train),
        "B line search": train_line_search(x_train, y_train),
        "C damped (oracle)": train_damped(x_train, y_train),
    }
    print("--- test it on different questions, see if it folds ---")
    print(f"  trained only on x=[1, -0.5], target {y_train:.1f}")
    for name, w in models.items():
        print(f"  {name}: weights {np.round(w,3)}, distance to true {np.linalg.norm(w-TRUE):.3f},"
              f" loss on trained question {loss(w, x_train, y_train):.4f}")
    print()
    print("=== hand-picked fresh questions ===")
    for xr in ([1.0, 1.0], [0.0, 1.0], [2.0, 0.0], [-1.0, 1.0]):
        x = np.array([xr[0], xr[1], 1.0])
        y_true = float(TRUE @ x)
        outs = "  ".join(f"{n.split()[0]} {float(w @ x):.2f}" for n, w in models.items())
        print(f"  x={xr} true answer {y_true:.2f}  |  {outs}")
    print()
    print("=== 20 fresh random questions, seed 99 ===")
    rng = np.random.default_rng(99)
    errs = {n: [] for n in models}
    for _ in range(20):
        xr = rng.normal(0, 1, size=2)
        x = np.array([xr[0], xr[1], 1.0])
        y_true = float(TRUE @ x)
        for n, w in models.items():
            errs[n].append(abs(float(w @ x) - y_true))
    for n, e in errs.items():
        print(f"  {n}: mean |answer error| on fresh questions {np.mean(e):.3f},"
              f" worst {np.max(e):.3f}, questions off by more than 0.5: {sum(v > 0.5 for v in e)}/20")
    print()
    print("read it: if the model only learned the one question, it folds")
    print("on fresh ones - its answers are off even though the trained")
    print("question is perfect. If it learned the true weights, it holds.")


if __name__ == "__main__":
    main()
