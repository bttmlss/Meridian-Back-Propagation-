#!/usr/bin/env python3
"""Multi-pass backprop on a REAL LLM: Qwen3.5-0.8B - Dec 7, 2026.
Adrian: "no bro use an LLM like qwen 3.5"

MODEL: Qwen/Qwen3.5-0.8B, downloaded to ~/workspace/models/qwen3.5-0.8b
  (1.7GB, Apache 2.0, 0.75B params loaded as CausalLM, bf16, CPU).
  24 layers, hidden 1024, vocab 248320, hybrid linear + full
  attention. Transformers 5.18, torch 2.14 CPU, no GPU here.

WHAT IS TRAINED, stated plainly:
  The whole body is FROZEN except the LAST transformer layer
  (+ final norm), 18.4M params. Forward still runs through the
  real 0.8B LLM, loss is real cross-entropy on the correct
  answer tokens, backprop is real autograd (torch .backward()),
  it just stops at the last layer. A full-model backward was
  timed first: 65s per step on this CPU (DeltaNet kernels fall
  back to reference PyTorch) - a full run would take over an
  hour, so last-layer is the honest local scope. SGD lr 1e-4:
  at 1e-3 the loss collapsed 7.7 -> 0.01 in ONE pass, at 1e-4
  it falls gradually 7.7 -> 5.5 -> 4.3 -> 3.3 -> 2.6, which is
  the curve this experiment needs to see.
  A GPU run could train the whole model - that needs Adrian's
  go + a cost limit, per the GPU launch rules.

TASK: the same 16 training sentences as v10, as chat turns:
  user "What color is grass?" -> assistant "the color of grass is green"
  Loss is masked to the assistant tokens only (+ <|im_end|>).
  Held-out: the same 6 unseen v10 questions.

MULTI-PASS: for ONE sentence, do K passes, all against the SAME
  target tokens. Each pass: forward -> tally loss and residual
  BEFORE the update -> .backward() -> SGD step -> forward again.
  Residual per answer token = 1 - p(correct token), tallied
  before each pass. Loss = -log p(correct), mean over answer tokens.

CONDITIONS, same method every time:
  K = 1, 3, 5, 10. Same starting weights (fresh load per K),
  same 32 draws (seed 7, random order over the 16 sentences),
  same lr, same frozen scope. First-pass train loss/accuracy
  is the comparable score; frozen teacher-forced loss/accuracy
  on train + unseen is the generalisation check.

USAGE: python3 qwen35_multi_pass.py
Prints only. Writes no files. Takes ~10 min on this CPU.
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
KS = (1, 3, 5, 10)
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


def token_stats(model, input_ids, labels, n_prompt):
    """One forward, no update. Returns (loss, mean 1-p(correct),
    per-token correct, n_answer_tokens)."""
    with torch.no_grad():
        out = model(input_ids=input_ids, labels=labels)
    logits = out.logits[0]  # [seq, vocab]
    # token at position i is predicted by logits at i-1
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
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, dtype=torch.bfloat16, local_files_only=True)
    return model


def main():
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    print("--- multi-pass backprop, REAL LLM: Qwen3.5-0.8B ---", flush=True)
    print("  bf16 CPU, last transformer layer + norm only (18.4M trainable), SGD lr 1e-4", flush=True)
    print("  full-model backward timed at 65s/step - last-layer is the local scope", flush=True)
    print("  chat turns, loss on assistant tokens only, 32 rounds, seed 7", flush=True)
    print(flush=True)

    # Trace: one sentence, fresh model, K=10.
    print("=== trace: grass, fresh model, 10 passes, same target ===", flush=True)
    model = load_model(tok)
    trainable = trainable_last_layer(model)
    model.train()
    opt = torch.optim.SGD(trainable, lr=LR)
    input_ids, labels, n_prompt = build_example(tok, *QA_TRAIN[0])
    for k in range(10):
        out = model(input_ids=input_ids, labels=labels)
        loss = float(out.loss.detach())
        # residual from the same forward's logits
        with torch.no_grad():
            logits = out.logits[0]
            res = []
            for i in range(n_prompt, input_ids.shape[1]):
                tgt = int(input_ids[0, i])
                p = torch.softmax(logits[i - 1].float(), dim=-1)[tgt].item()
                res.append(1.0 - p)
        print(f"  pass {k+1}: loss={loss:.3f} mean residual={sum(res)/len(res):.3f}", flush=True)
        out.loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
    del model, opt
    print(flush=True)

    rng = random.Random(SEED)
    draws = [QA_TRAIN[rng.randrange(len(QA_TRAIN))] for _ in range(ROUNDS)]

    print(f"=== K = 1, 3, 5, 10 passes per sentence, {ROUNDS} rounds ===", flush=True)
    for K in KS:
        t_start = time.time()
        model = load_model(tok)
        trainable = trainable_last_layer(model)
        model.train()
        opt = torch.optim.SGD(trainable, lr=LR)
        loss_by_pass = [[] for _ in range(K)]
        res_by_pass = [[] for _ in range(K)]
        first_loss, first_res, first_ok, first_n = [], [], 0, 0
        for q, target in draws:
            input_ids, labels, n_prompt = build_example(tok, q, target)
            for k in range(K):
                out = model(input_ids=input_ids, labels=labels)
                loss = float(out.loss.detach())
                with torch.no_grad():
                    logits = out.logits[0]
                    res, ok, n = [], 0, 0
                    for i in range(n_prompt, input_ids.shape[1]):
                        tgt = int(input_ids[0, i])
                        lg = logits[i - 1].float()
                        p = torch.softmax(lg, dim=-1)[tgt].item()
                        res.append(1.0 - p)
                        ok += int(int(torch.argmax(lg)) == tgt)
                        n += 1
                loss_by_pass[k].append(loss)
                res_by_pass[k].append(sum(res) / len(res))
                if k == 0:
                    first_loss.append(loss)
                    first_res.append(sum(res) / len(res))
                    first_ok += ok
                    first_n += n
                out.loss.backward()
                opt.step()
                opt.zero_grad(set_to_none=True)
        # frozen eval
        model.eval()
        tr_loss, tr_res, tr_ok, tr_n = [], [], 0, 0
        for q, target in QA_TRAIN:
            input_ids, labels, n_prompt = build_example(tok, q, target)
            l, r, ok, n = token_stats(model, input_ids, labels, n_prompt)
            tr_loss.append(l); tr_res.append(r); tr_ok += ok; tr_n += n
        un_loss, un_res, un_ok, un_n = [], [], 0, 0
        for q, target in QA_HELDOUT:
            input_ids, labels, n_prompt = build_example(tok, q, target)
            l, r, ok, n = token_stats(model, input_ids, labels, n_prompt)
            un_loss.append(l); un_res.append(r); un_ok += ok; un_n += n
        # greedy demos, grass + two+two
        demos = []
        for q, target in QA_TRAIN[:2]:
            msgs = [{"role": "user", "content": q}]
            prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            p_ids = tok(prompt, return_tensors="pt").input_ids
            with torch.no_grad():
                gen = model.generate(p_ids, max_new_tokens=10, do_sample=False,
                                     pad_token_id=tok.eos_token_id)
            demos.append(tok.decode(gen[0][p_ids.shape[1]:], skip_special_tokens=True).strip())
        print(f"  K={K}: first-pass train loss {sum(first_loss)/len(first_loss):.2f} "
              f"residual {sum(first_res)/len(first_res):.3f} token-acc {first_ok}/{first_n} = {100.0*first_ok/first_n:.1f}%", flush=True)
        print(f"       frozen trained loss {sum(tr_loss)/len(tr_loss):.2f} residual {sum(tr_res)/len(tr_res):.3f} "
              f"token-acc {tr_ok}/{tr_n} = {100.0*tr_ok/tr_n:.1f}%", flush=True)
        print(f"       frozen UNSEEN loss {sum(un_loss)/len(un_loss):.2f} residual {sum(un_res)/len(un_res):.3f} "
              f"token-acc {un_ok}/{un_n} = {100.0*un_ok/un_n:.1f}%", flush=True)
        print("       mean loss by pass: " +
              " ".join(f"p{k+1}={sum(v)/len(v):.2f}" for k, v in enumerate(loss_by_pass)), flush=True)
        print("       mean residual by pass: " +
              " ".join(f"p{k+1}={sum(v)/len(v):.3f}" for k, v in enumerate(res_by_pass)), flush=True)
        print(f"       greedy grass -> {demos[0]!r}   two+two -> {demos[1]!r}   ({time.time()-t_start:.0f}s)", flush=True)
        del model, opt
    print(flush=True)
    print("read it: p1 is before any learning on that sentence, p2..pK after 1..K-1 updates on it.")
    print("If pK << p1, the signal gets through on one sentence. Whether frozen unseen moves")
    print("tells you if it generalises or just memorises that sentence.")


if __name__ == "__main__":
    main()
