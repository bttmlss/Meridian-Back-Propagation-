#!/usr/bin/env python3
"""Toy first: correct the backprop itself - Dec 7, 2026.
Adrian's correction (his words): "we were trying to correct
the backprop itself. as in; calculate the error of the last
backprop pass" and "backprop hands you a residual for each
weight, the residual is just the difference between the nudge
it gave and the nudge that wouldve been perfect. stack each
weights error into a list and treat that list as a new target."

TOY, plain, true weights KNOWN so the perfect nudge is known:
  answer = w1*x1 + w2*x2 + b
  true weights: w1=2.0, w2=-1.0, b=0.5   (known to the experiment,
  NOT to the model - the model starts at 0,0,0)
  x is two random numbers, target is the true answer.
  loss = (answer - target)^2 / 2

ONE BACKPROP PASS, plain:
  residual r = answer - target
  nudge it gave, per weight:
    w1: -lr * r * x1,  w2: -lr * r * x2,  b: -lr * r
  perfect nudge, per weight (what would land exactly on true):
    w1: 2.0 - w1,  w2: -1.0 - w2,  b: 0.5 - b
  error of that pass, per weight:
    e = perfect nudge - nudge it gave
  Stack e into a list [e_w1, e_w2, e_b] - that list IS the
  new target for the next pass: the next pass's perfect nudge
  is exactly that list (current weights + e = true weights).

  Each pass: tally e BEFORE the nudge is applied, then apply
  the nudge it gave (not the perfect one - the model never
  sees the perfect one), and go again on the SAME example.

USAGE: python3 toy_correct_backprop.py
Prints only. Writes no files.
"""
import numpy as np

TRUE = np.array([2.0, -1.0, 0.5])
LR = 0.1
SEED = 7


def one_example(w, x, y_star):
    """One backprop pass on one example. Returns nudge, perfect, error list."""
    # x here is [x1, x2, 1] so b is the third weight
    y = float(w @ x)
    r = y - y_star
    grad = r * x
    nudge = -LR * grad
    perfect = TRUE - w
    error = perfect - nudge
    return nudge, perfect, error, r


def main():
    rng = np.random.default_rng(SEED)
    print("--- toy: correct the backprop itself ---")
    print("  true weights [2.0, -1.0, 0.5], model starts [0, 0, 0], lr 0.1")
    print("  error list = perfect nudge - nudge backprop gave, per weight")
    print()
    print("=== one example, 10 passes, same target ===")
    w = np.zeros(3)
    # hand-picked trace example so every weight gets a signal
    # (the first random draw had x1 ~ 0.00, so w1 never moved)
    x_raw = np.array([1.0, -0.5])
    x = np.array([x_raw[0], x_raw[1], 1.0])
    y_star = float(TRUE @ x)
    print(f"  x = [{x_raw[0]:.2f}, {x_raw[1]:.2f}], target = {y_star:.3f}")
    for k in range(10):
        nudge, perfect, error, r = one_example(w, x, y_star)
        print(f"  pass {k+1}: weights {np.round(w,3)}  nudge {np.round(nudge,3)}"
              f"  perfect {np.round(perfect,3)}  ERROR LIST {np.round(error,3)}"
              f"  mean|error| {np.mean(np.abs(error)):.3f}")
        w = w + nudge
    print(f"  after 10 passes weights {np.round(w,3)} vs true {TRUE}")
    print()
    print("=== 200 examples, K=1,3,5,10 passes each, same draws ===")
    draws = []
    for _ in range(200):
        xr = rng.normal(0, 1, size=2)
        draws.append((np.array([xr[0], xr[1], 1.0]), float(TRUE @ np.array([xr[0], xr[1], 1.0]))))
    for K in (1, 3, 5, 10):
        w = np.zeros(3)
        err_by_pass = [[] for _ in range(K)]
        dist_start = np.linalg.norm(w - TRUE)
        for x, y_star in draws:
            for k in range(K):
                nudge, perfect, error, r = one_example(w, x, y_star)
                err_by_pass[k].append(np.mean(np.abs(error)))
                w = w + nudge
        dist_end = np.linalg.norm(w - TRUE)
        print(f"  K={K}: distance to true weights {dist_start:.2f} -> {dist_end:.4f}, "
              f"mean|error list| by pass: " +
              " ".join(f"p{k+1}={sum(v)/len(v):.3f}" for k, v in enumerate(err_by_pass)))
    print()
    print("read it: the error list is what that pass missed by, per weight.")
    print("Pass 1's list is the new target for pass 2 - pass 2's perfect")
    print("nudge IS pass 1's error list. If the list shrinks, the backprop")
    print("itself is getting closer to perfect, pass by pass.")


if __name__ == "__main__":
    main()
