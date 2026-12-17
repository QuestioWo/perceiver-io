"""Hyperparameter search for the Perceiver U-Net with nevergrad (NGOpt, as the 2023 automated_mapper.py), run as a
pausable queue job.

Each trial is a short proxy training run (--trial-iterations, a fifth of the main budget by default) on the
training set minus --holdout training cases, scored by the Dice on those held-out cases at the end of the run, so
the official validation split stays untouched for the final comparison. Trial 0 is the current default
configuration. Proxy runs favour settings that learn fast (a larger LR above all): the winner is retrained at full
length (job pu_tuned) and compared on the validation split like every other model.

    python scripts/amos/hpo_nevergrad.py --data-dir /mnt/c/datasets/amos22_prep_1.5mm \\
        --run-dir /mnt/d/ml_runs/perceiver-amos/pu_hpo [--budget 24] [-- extra train_perceiver_unet arguments]

Pausable: SIGTERM is passed to the running trial (which checkpoints) and the driver exits 3. Running it again
rebuilds the optimiser by replaying the finished trials (trials.jsonl) and resumes the interrupted trial. A trial
that crashes three times in a row is scored 0 and the search moves on.

Outputs in --run-dir: trial_NN/ (training run dirs; checkpoints removed once scored unless --keep-checkpoints), trials.jsonl (one line per finished trial),
best_args.json (the best trial's arguments, for train_perceiver_unet --hparams-json), metrics.jsonl (progress
for the queue: "it" = iterations trained over all trials).
"""

import argparse
import json
import os
import signal
import subprocess
import sys

import nevergrad as ng
import numpy as np

state = {"child": None, "stopping": False}


def on_term(signum, frame):
    state["stopping"] = True
    child = state["child"]
    if child and child.poll() is None:
        child.send_signal(signal.SIGTERM)


def space(seed=0):
    """Search space; each init is the current default (trial 0)."""
    p = ng.p.Dict(
        lr=ng.p.Log(init=5e-4, lower=1e-4, upper=2e-3),
        weight_decay=ng.p.Log(init=0.05, lower=1e-3, upper=0.2),
        oversample_fg=ng.p.Scalar(init=0.33, lower=0.1, upper=0.7),
        dice_weight=ng.p.Log(init=1.0, lower=0.25, upper=4.0),  # CE weight stays 1
        drop_path=ng.p.Scalar(init=0.1, lower=0.0, upper=0.3),
        p_rotate=ng.p.Scalar(init=0.2, lower=0.0, upper=0.5),
        num_latents=ng.p.Choice([128, 256, 512]),
    )
    p.random_state = np.random.RandomState(seed)
    return p


DEFAULTS = dict(lr=5e-4, weight_decay=0.05, oversample_fg=0.33, dice_weight=1.0, drop_path=0.1, p_rotate=0.2,
                num_latents=256)


def to_args(params, base_model, base_aug):
    """Trial parameters -> train_perceiver_unet argument values (argparse names, as --hparams-json takes them)."""
    return {
        "lr": float(params["lr"]),
        "weight_decay": float(params["weight_decay"]),
        "oversample_fg": float(params["oversample_fg"]),
        "loss_json": json.dumps({"dice_weight": float(params["dice_weight"])}),
        "model_json": json.dumps({**base_model, "drop_path": float(params["drop_path"]),
                                  "num_latents": int(params["num_latents"])}),
        "aug_json": json.dumps({**base_aug, "p_rotate": float(params["p_rotate"])}),
    }


def cli(values):
    out = []
    for k, v in values.items():
        out += ["--" + k.replace("_", "-"), str(v)]
    return out


def plain(cand):
    return {k: (v.item() if hasattr(v, "item") else v) for k, v in cand.value.items()}


def same(a, b):
    return a.keys() == b.keys() and all(np.isclose(a[k], b[k], rtol=1e-9, atol=0.0) for k in a)


def read_jsonl(path):
    if not os.path.exists(path):
        return []
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def trial_score(trial_dir, iterations):
    """Held-out Dice at the end of the trial (None if the trial has not finished)."""
    for rec in reversed(read_jsonl(os.path.join(trial_dir, "metrics.jsonl"))):
        if "val_dice" in rec and rec["it"] >= iterations:
            return rec["val_dice"]
    return None


def trained_iterations(run_dir):
    total = 0
    for name in sorted(os.listdir(run_dir)):
        if name.startswith("trial_"):
            its = [r["it"] for r in read_jsonl(os.path.join(run_dir, name, "metrics.jsonl")) if "it" in r]
            total += max(its, default=0)
    return total


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir", required=True)
    p.add_argument("--run-dir", required=True)
    p.add_argument("--budget", type=int, default=24, help="number of trials")
    p.add_argument("--trial-iterations", type=int, default=20_000)
    p.add_argument("--holdout", type=int, default=30, help="training cases held out to score the trials")
    p.add_argument("--base-model-json", default="{}", help="PerceiverUNetConfig overrides shared by all trials")
    p.add_argument("--base-aug-json", default="{}", help="AugmentConfig overrides shared by all trials")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--trainer-module", default="perceiver.scripts.segmentation.train_perceiver_unet",
                   help="module run for each trial (tests use a stand-in)")
    p.add_argument("--keep-checkpoints", action="store_true", help="keep each finished trial's last.pt and best.pt")
    p.add_argument("train_args", nargs="*", help="after --: extra train_perceiver_unet arguments for every trial")
    a = p.parse_args()
    signal.signal(signal.SIGTERM, on_term)
    signal.signal(signal.SIGINT, on_term)
    os.makedirs(a.run_dir, exist_ok=True)
    base_model, base_aug = json.loads(a.base_model_json), json.loads(a.base_aug_json)
    trials_path = os.path.join(a.run_dir, "trials.jsonl")
    pending_path = os.path.join(a.run_dir, "pending.json")
    progress_path = os.path.join(a.run_dir, "metrics.jsonl")

    def progress():
        with open(progress_path, "a") as f:
            f.write(json.dumps({"it": trained_iterations(a.run_dir)}) + "\n")

    opt = ng.optimizers.NGOpt(parametrization=space(a.seed), budget=a.budget, num_workers=1)

    def next_candidate(index, expected=None):
        """Ask as the original run did: trial 0 is the defaults, later trials the optimiser's own choice. Replaying
        a recorded trial (`expected`), the seeded optimiser proposes the same point again, which keeps its random
        sequence where it was (suggest() alone would not advance it, and the next trial would repeat a point); if
        it proposes another point, the recorded one is suggested instead."""
        if index == 0:
            opt.suggest(DEFAULTS)
        cand = opt.ask()
        if expected is not None:
            if not same(plain(cand), expected):
                opt.suggest(expected)
                cand = opt.ask()
            return cand
        for _ in range(5):  # never spend a trial on a point already scored
            dup = next((t for t in trials if same(plain(cand), t["params"])), None)
            if dup is None:
                break
            opt.tell(cand, -dup["score"])
            cand = opt.ask()
        return cand

    trials = []
    for t in read_jsonl(trials_path):  # replay
        opt.tell(next_candidate(t["index"], t["params"]), -t["score"])
        trials.append(t)
    print(f"nevergrad {ng.__version__} NGOpt: {len(trials)}/{a.budget} trials done", flush=True)

    cand = None
    while len(trials) < a.budget and not state["stopping"]:
        index = len(trials)
        if cand is None:  # else: retrying the same trial in this process
            if os.path.exists(pending_path):
                with open(pending_path) as f:
                    pending = json.load(f)
                assert pending["index"] == index, (pending, index)
                cand = next_candidate(index, pending["params"])
            else:
                cand = next_candidate(index)
                pending = {"index": index, "params": plain(cand), "attempts": 0}
        params = pending["params"]
        pending["attempts"] += 1
        with open(pending_path, "w") as f:
            json.dump(pending, f)

        trial_dir = os.path.join(a.run_dir, f"trial_{index:02d}")
        args = to_args(params, base_model, base_aug)
        cmd = [sys.executable, "-W", "ignore", "-m", a.trainer_module,
               "--data-dir", a.data_dir, "--run-dir", trial_dir, "--iterations", str(a.trial_iterations),
               "--holdout", str(a.holdout), "--val-every", str(max(1, a.trial_iterations // 4)),
               *cli(args), *a.train_args]
        print(f"trial {index} (attempt {pending['attempts']}): " + json.dumps(params), flush=True)
        state["child"] = subprocess.Popen(cmd)
        rc = state["child"].wait()
        state["child"] = None
        progress()
        if state["stopping"]:
            print(f"stopped during trial {index}; run again to resume it", flush=True)
            return 3
        score = trial_score(trial_dir, a.trial_iterations) if rc == 0 else None
        if score is None:
            if pending["attempts"] < 3:
                print(f"trial {index} exited {rc}; retrying (it resumes from its checkpoint)", flush=True)
                continue
            score = 0.0  # crashed three times (e.g. out of memory): worst score
            print(f"trial {index} failed three times: scored 0", flush=True)
        opt.tell(cand, -score)
        cand = None
        rec = {"index": index, "params": params, "score": score, "args": args, "exit": rc}
        with open(trials_path, "a") as f:
            f.write(json.dumps(rec) + "\n")
        os.remove(pending_path)
        if not a.keep_checkpoints:  # ~0.7 GB per trial; the logs (metrics.jsonl, tb, config.json) stay
            for name in ("last.pt", "best.pt"):
                if os.path.exists(os.path.join(trial_dir, name)):
                    os.remove(os.path.join(trial_dir, name))
        trials.append(rec)
        best = max(trials, key=lambda t: t["score"])
        with open(os.path.join(a.run_dir, "best_args.json"), "w") as f:
            json.dump(best["args"], f, indent=1)
        print(f"trial {index}: held-out Dice {score:.4f} (best: trial {best['index']} {best['score']:.4f})", flush=True)

    if state["stopping"]:
        return 3
    best = max(trials, key=lambda t: t["score"])
    print(f"search done: best trial {best['index']} held-out Dice {best['score']:.4f} " + json.dumps(best["params"]),
          flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
