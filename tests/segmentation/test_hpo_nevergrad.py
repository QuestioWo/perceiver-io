import json
import os
import subprocess
import sys

REPO = os.path.join(os.path.dirname(__file__), "..", "..")
DRIVER = os.path.join(REPO, "scripts", "amos", "hpo_nevergrad.py")

FAKE_TRAINER = '''
import argparse, json, math, os, signal, sys
p = argparse.ArgumentParser()
p.add_argument("--run-dir"); p.add_argument("--iterations", type=int); p.add_argument("--lr", type=float)
p.add_argument("--weight-decay", type=float)
a, _ = p.parse_known_args()
os.makedirs(a.run_dir, exist_ok=True)
for name in ("stop", "crash"):  # one-shot behaviours for the trial named in the file
    f = os.path.join(os.environ["FAKE_CTRL"], name)
    if os.path.exists(f) and open(f).read() == os.path.basename(a.run_dir):
        os.remove(f)
        if name == "stop":  # as if the queue stopped the driver (amosctl pause) during this trial
            os.kill(os.getppid(), signal.SIGTERM)
            sys.exit(3)
        sys.exit(1)
score = 1.0 - abs(math.log10(a.lr) - math.log10(8e-4)) - 0.1 * abs(math.log10(a.weight_decay) + 2)
with open(os.path.join(a.run_dir, "metrics.jsonl"), "a") as f:
    f.write(json.dumps({"it": a.iterations, "val_dice": score}) + "\\n")
'''


def _run(run_dir, ctrl, budget=5):
    env = dict(os.environ, PYTHONPATH=str(ctrl) + os.pathsep + os.environ.get("PYTHONPATH", ""), FAKE_CTRL=str(ctrl))
    cmd = [sys.executable, DRIVER, "--data-dir", "unused", "--run-dir", str(run_dir), "--budget", str(budget),
           "--trial-iterations", "10", "--trainer-module", "fake_trainer"]
    return subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=300)


def _trials(run_dir):
    with open(os.path.join(run_dir, "trials.jsonl")) as f:
        return [json.loads(line) for line in f]


def test_interrupted_search_matches_uninterrupted(tmp_path):
    ctrl = tmp_path / "ctrl"
    ctrl.mkdir()
    (ctrl / "fake_trainer.py").write_text(FAKE_TRAINER)

    r = _run(tmp_path / "straight", ctrl)
    assert r.returncode == 0, r.stdout + r.stderr
    straight = _trials(tmp_path / "straight")

    (ctrl / "stop").write_text("trial_02")  # paused during trial 2
    (ctrl / "crash").write_text("trial_03")  # trial 3 crashes once and is retried
    r = _run(tmp_path / "paused", ctrl)
    assert r.returncode == 3, r.stdout + r.stderr
    assert len(_trials(tmp_path / "paused")) == 2
    assert json.load(open(tmp_path / "paused" / "pending.json"))["index"] == 2
    r = _run(tmp_path / "paused", ctrl)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "trial 3 exited 1; retrying" in r.stdout
    resumed = _trials(tmp_path / "paused")

    assert [t["params"] for t in resumed] == [t["params"] for t in straight]
    assert len({json.dumps(t["params"], sort_keys=True) for t in resumed}) == len(resumed)  # no repeats
    assert resumed[0]["params"]["num_latents"] == 256 and abs(resumed[0]["params"]["lr"] - 5e-4) < 1e-12
    best = max(resumed, key=lambda t: t["score"])
    assert json.load(open(tmp_path / "paused" / "best_args.json")) == best["args"]
