#!/usr/bin/env python3
"""Qwen3.5-0.8B with the backprop error-correction signal + damping - Dec 7, 2026.
Adrian: "run qwen 3.5 again but wire up our backprop error correction
signal and the damping."

TOY -> QWEN, what changes and what stays the same:
  Toy: perfect nudge is known (true weights known), so the error
  list is perfect - nudge, damp 0.5, add it back.
  Qwen: perfect is NOT known, so we cannot build that list.
  What we CAN measure, per weight, is what the first pass missed:
  after pass 1, run forward again and backprop again WITHOUT
  stepping yet. That leftover gradient IS the error signal of
  pass 1 - if pass 1 had been perfect it would be zero.
  Stack that leftover gradient per weight = the error list.
  Dampen it by 0.5 and backprop it: apply half the step that
  second backprop would give, on the same sentence.
  That is the Qwen version of the toy. No true weights are used
  anywhere in the training - only loss/gradient you can see.

SCOPE, same as qwen35_multi_pass.py, stated plainly:
  Last transformer layer + final norm only, 18.4M params,
  SGD lr 1e-4, bf16 CPU. Same 16 sentences, same 6 unseen,
  same 32 draws seed 7, fresh load per condition.

CONDITIONS, same method, equal backprop count for the two
  two-pass conditions:
    damp 0.0 = one full pass per sentence (K=1, reference)
    damp 0.5 = pass 1 full, then half a step on the leftover
               gradient (the error-correction signal, damped)
    damp 1.0 = pass 1 full, then a full second pass (K=2 normal)
  Damp 0.5 vs 1.0 cost the same number of backprops; only the
  size of the second step differs.

USAGE: python3 qwen35_error_correction.py
Prints only. Writes no files. Takes ~6-8 min on this CPU.
"""
import os
import random
import time

import torch

MODEL = os.path.expanduser("~/workspace/models/qwen3.5-0.8b")
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

LR = 1e-4
ROUNDS = 32
DAMPS = (0.0, 0.5, 1.0)
SEED = 7

QA_TRAIN = [
    ("What color is grass?", "the color of grass is green"),
    ("What is two plus two?", "two plus two is four"),
    ("What color is sky?", "the color of sky is blue"),
    ("What color is sun?", "the color of sun is yellow"),
    ("What color is snow?", "the color of snow is white"),
    ("What color is night?", "the color of night is black"),
    ("What color is fire?", "the color of fire is red"),
    ("What is one plus one?", "one plus one is two"),
    ("What is three plus three?", "three plus three is six"),
    ("What is five plus five?", "five plus five is ten"),
    ("What is two plus three?", "two plus three is five"),
    ("What is ten minus two?", "ten minus two is eight"),
    ("What color is leaf?", "the color of leaf is green"),
    ("What color is blood?", "the color of blood is red"),
    ("What color is banana?", "the color of banana is yellow"),
    ("What is four plus four?", "four plus four is eight"),
]
QA_HELDOUT = [
    ("What color is rose?", "the color of rose is red"),
    ("What color is cloud?", "the color of cloud is white"),
    ("What is six plus three?", "six plus three is nine"),
    ("What is one plus two?", "one plus two is three"),
    ("What is seven minus one?", "seven minus one is six"),
    ("What color is ocean?", "the color of ocean is blue"),
]


def build_example(tok, q, target):
    msgs = [{"role": "user", "content": q}]
    prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    p_ids = tok(prompt, return_tensors="pt").input_ids
    a_ids = tok(target, add_special_tokens=False, return_tensors="pt").input_ids
    end_id = tok.convert_tokens_to_ids("<|im_end|>")
    a_ids = torch.cat([a_ids, torch.tensor([[end_id]])], dim=1)
    input_ids = torch.cat([p_ids, a_ids], dim=1)
    labels = input_ids.clone()
    labels[:, : p_ids.shape[1]] = -100
    return input_ids, labels, int(p_ids.shape[1])


def forward_stats(model, input_ids, labels, n_prompt):
    """One forward, no update. Returns (loss, mean 1-p(correct),
    per-token correct, n_answer_tokens)."""
    with torch.no_grad():
        out = model(input_ids=input_ids, labels=labels)
    logits = out.logits[0]
    correct = 0
    res_sum = 0.0
    n = 0
    for i in range(n_prompt, input_ids.shape[1]):
        tgt = int(input_ids[0, i])
        lg = logits[i - 1].float()
        p = torch.softmax(lg, dim=-1)[tgt].item()
        res_sum += 1.0 - p
        correct += int(int(torch.argmax(lg)) == tgt)
        n += 1
    return float(out.loss), res_sum / n, correct, n


def trainable_last_layer(model):
    for p in model.parameters():
        p.requires_grad_(False)
    trainable = []
    for p in model.model.layers[-1].parameters():
        p.requires_grad_(True)
        trainable.append(p)
    for p in model.model.norm.parameters():
        p.requires_grad_(True)
        trainable.append(p)
    return trainable


def load_model(tok):
    from transformers import AutoModelForCausalLM
    return AutoModelForCausalLM.from_pretrained(
        MODEL, dtype=torch.bfloat16, local_files_only=True)


def sgd_step(trainable, lr):
    with torch.no_grad():
        for p in trainable:
            if p.grad is not None:
                p.add_(p.grad, alpha=-lr)
    for p in trainable:
        p.grad = None


def main():
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    print("--- Qwen3.5-0.8B: backprop error-correction signal + damping ---", flush=True)
    print("  bf16 CPU, last layer + norm only (18.4M), SGD lr 1e-4", flush=True)
    print("  error signal = leftover gradient after pass 1 (no true weights used)", flush=True)
    print("  damp 0.0 / 0.5 / 1.0 on that leftover step, 32 rounds, seed 7", flush=True)
    print(flush=True)

    rng = random.Random(SEED)
    draws = [QA_TRAIN[rng.randrange(len(QA_TRAIN))] for _ in range(ROUNDS)]

    # Trace: grass, fresh model, damp 0.5, 5 rounds.
    print("=== trace: grass, fresh model, damp 0.5, 5 rounds ===", flush=True)
    model = load_model(tok)
    trainable = trainable_last_layer(model)
    model.train()
    input_ids, labels, n_prompt = build_example(tok, *QA_TRAIN[0])
    for k in range(5):
        out = model(input_ids=input_ids, labels=labels)
        l0 = float(out.loss.detach())
        out.loss.backward()
        sgd_step(trainable, LR)
        out2 = model(input_ids=input_ids, labels=labels)
        l1 = float(out2.loss.detach())
        out2.loss.backward()
        # leftover gradient norm = size of the error signal
        gnorm = float(sum(float(p.grad.float().norm()) for p in trainable if p.grad is not None))
        sgd_step(trainable, LR * 0.5)
        l2, _, _, _ = forward_stats(model, input_ids, labels, n_prompt)
        print(f"  round {k+1}: loss before pass1 {l0:.3f}  after pass1 {l1:.3f}"
              f"  after damped correction {l2:.3f}  leftover grad norm {gnorm:.4f}", flush=True)
    del model
    print(flush=True)

    for damp in DAMPS:
        t_start = time.time()
        model = load_model(tok)
        trainable = trainable_last_layer(model)
        model.train()
        l0s, l1s, l2s = [], [], []
        first_ok, first_n = 0, 0
        for q, target in draws:
            input_ids, labels, n_prompt = build_example(tok, q, target)
            # pass 1: forward, tally, backprop, full step
            out = model(input_ids=input_ids, labels=labels)
            l0 = float(out.loss.detach())
            with torch.no_grad():
                logits = out.logits[0]
                ok, n = 0, 0
                for i in range(n_prompt, input_ids.shape[1]):
                    tgt = int(input_ids[0, i])
                    ok += int(int(torch.argmax(logits[i - 1].float())) == tgt)
                    n += 1
            first_ok += ok
            first_n += n
            out.loss.backward()
            sgd_step(trainable, LR)
            l0s.append(l0)
            if damp == 0.0:
                continue
            # error signal: forward + backprop again, no step yet
            out2 = model(input_ids=input_ids, labels=labels)
            l1s.append(float(out2.loss.detach()))
            out2.loss.backward()
            sgd_step(trainable, LR * damp)
            l2, _, _, _ = forward_stats(model, input_ids, labels, n_prompt)
            l2s.append(l2)
        model.eval()
        tr_loss, tr_res, tr_ok, tr_n = [], [], 0, 0
        for q, target in QA_TRAIN:
            input_ids, labels, n_prompt = build_example(tok, q, target)
            l, r, ok, n = forward_stats(model, input_ids, labels, n_prompt)
            tr_loss.append(l); tr_res.append(r); tr_ok += ok; tr_n += n
        un_loss, un_res, un_ok, un_n = [], [], 0, 0
        for q, target in QA_HELDOUT:
            input_ids, labels, n_prompt = build_example(tok, q, target)
            l, r, ok, n = forward_stats(model, input_ids, labels, n_prompt)
            un_loss.append(l); un_res.append(r); un_ok += ok; un_n += n
        demos = []
        for q, target in QA_TRAIN[:2]:
            msgs = [{"role": "user", "content": q}]
            prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            p_ids = tok(prompt, return_tensors="pt").input_ids
            with torch.no_grad():
                gen = model.generate(p_ids, max_new_tokens=10, do_sample=False,
                                     pad_token_id=tok.eos_token_id)
            demos.append(tok.decode(gen[0][p_ids.shape[1]:], skip_special_tokens=True).strip())
        print(f"  damp={damp}: first-pass train loss {sum(l0s)/len(l0s):.2f} "
              f"token-acc {first_ok}/{first_n} = {100.0*first_ok/first_n:.1f}%", flush=True)
        if l1s:
            print(f"       after pass1 loss {sum(l1s)/len(l1s):.2f}  after damped correction {sum(l2s)/len(l2s):.2f}", flush=True)
        print(f"       frozen trained loss {sum(tr_loss)/len(tr_loss):.2f} residual {sum(tr_res)/len(tr_res):.3f} "
              f"token-acc {tr_ok}/{tr_n} = {100.0*tr_ok/tr_n:.1f}%", flush=True)
        print(f"       frozen UNSEEN loss {sum(un_loss)/len(un_loss):.2f} residual {sum(un_res)/len(un_res):.3f} "
              f"token-acc {un_ok}/{un_n} = {100.0*un_ok/un_n:.1f}%", flush=True)
        print(f"       greedy grass -> {demos[0]!r}   two+two -> {demos[1]!r}   ({time.time()-t_start:.0f}s)", flush=True)
        del model
    print(flush=True)
    print("read it: damp 0.5 vs 1.0 cost the same backprops. If 0.5 wins on")
    print("unseen, the damping helped. If 1.0 wins, the full second pass did.")


if __name__ == "__main__":
    main()
