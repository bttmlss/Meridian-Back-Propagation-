#!/usr/bin/env python3
"""Qwen3.5-0.8B: mean-nudge correction, Adrian's 5 steps - Dec 7, 2026.
Adrian:
  1. run backprop on the question the model got wrong.
  2. subtract each weights old value from the new value to get
     each weights nudge.
  3. average all those nudges into one number, mean or other averages.
  4. run a forward pass prop using that average as the correction
     for the previous backprop.
  5. benchmark the model more using the same question or different
     questions.

QWEN version, same scope as qwen35_multi_pass.py:
  Last layer + norm only, 18.4M params, SGD lr 1e-4, bf16 CPU.
  Same 16 sentences, same 6 unseen, same 32 draws seed 7.
  Per sentence: snapshot old weights, one backprop pass, step,
  nudge = new - old per weight (18.4M numbers), average them.
  Step 4, two readings, both tested:
    A. uniform: add the mean nudge, same number, to every weight.
    B. signed: add mean |nudge|, in each weight's own direction
       (mean size * sign of that weight's nudge).
  No correction is the reference (damp 0.0, K=1).
  Note, in the toy the mean was 0.15 because there are only 3
  weights. Here the mean is over 18.4M weights, so it may be
  near zero - that is part of what this run measures.

USAGE: python3 qwen35_mean_nudge.py
Prints only. Writes no files. Takes ~4-5 min on this CPU.
"""
import os
import random
import time

import torch

MODEL = os.path.expanduser("~/workspace/models/qwen3.5-0.8b")
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

LR = 1e-2  # 100x the old 1e-4, Adrian: bump up the stepsize by 100 times
ROUNDS = 32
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


def main():
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    print("--- Qwen3.5-0.8B: mean-nudge correction, Adrian's 5 steps ---", flush=True)
    print("  bf16 CPU, last layer + norm only (18.4M), SGD lr 1e-4", flush=True)
    print("  nudge = new - old per weight, averaged into one number", flush=True)
    print("  A uniform mean, B signed mean size, no correction ref, 32 rounds, seed 7", flush=True)
    print(flush=True)

    rng = random.Random(SEED)
    draws = [QA_TRAIN[rng.randrange(len(QA_TRAIN))] for _ in range(ROUNDS)]

    for mode in ("none", "A", "B"):
        t_start = time.time()
        model = load_model(tok)
        trainable = trainable_last_layer(model)
        model.train()
        opt = torch.optim.SGD(trainable, lr=LR)
        l0s, l1s = [], []
        mean_nudges, mean_abs_nudges = [], []
        first_ok, first_n = 0, 0
        for q, target in draws:
            input_ids, labels, n_prompt = build_example(tok, q, target)
            old = [p.detach().clone() for p in trainable]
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
            opt.step()
            opt.zero_grad(set_to_none=True)
            l0s.append(l0)
            if mode == "none":
                continue
            # step 2-3: nudge per weight, averaged into one number
            with torch.no_grad():
                nudges = [(p.detach() - o) for p, o in zip(trainable, old)]
                flat_mean = float(sum(float(n.float().mean()) * n.numel() for n in nudges) / sum(n.numel() for n in nudges))
                flat_abs = float(sum(float(n.float().abs().mean()) * n.numel() for n in nudges) / sum(n.numel() for n in nudges))
                mean_nudges.append(flat_mean)
                mean_abs_nudges.append(flat_abs)
                if mode == "A":
                    for p in trainable:
                        p.add_(flat_mean)
                else:  # B
                    for p, n in zip(trainable, nudges):
                        p.add_(torch.sign(n.float()).to(p.dtype) * flat_abs)
            l1, _, _, _ = forward_stats(model, input_ids, labels, n_prompt)
            l1s.append(l1)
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
        print(f"  mode={mode}: first-pass train loss {sum(l0s)/len(l0s):.2f} "
              f"token-acc {first_ok}/{first_n} = {100.0*first_ok/first_n:.1f}%", flush=True)
        if mean_nudges:
            print(f"       mean nudge {sum(mean_nudges)/len(mean_nudges):.3e}  mean |nudge| {sum(mean_abs_nudges)/len(mean_abs_nudges):.3e}"
                  f"  loss after correction {sum(l1s)/len(l1s):.2f}", flush=True)
        print(f"       frozen trained loss {sum(tr_loss)/len(tr_loss):.2f} residual {sum(tr_res)/len(tr_res):.3f} "
              f"token-acc {tr_ok}/{tr_n} = {100.0*tr_ok/tr_n:.1f}%", flush=True)
        print(f"       frozen UNSEEN loss {sum(un_loss)/len(un_loss):.2f} residual {sum(un_res)/len(un_res):.3f} "
              f"token-acc {un_ok}/{un_n} = {100.0*un_ok/un_n:.1f}%", flush=True)
        print(f"       greedy grass -> {demos[0]!r}   two+two -> {demos[1]!r}   ({time.time()-t_start:.0f}s)", flush=True)
        del model, opt
    print(flush=True)
    print("read it: if the mean is near zero, the uniform version does")
    print("almost nothing - that is a finding, not a bug in the run.")


if __name__ == "__main__":
    main()
