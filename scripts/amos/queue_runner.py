"""Run the AMOS experiment queue: train, then evaluate, each job in jobs.json in order.

Designed to be stopped and started at any time (run it as the amos-queue systemd user service, see amosctl):

* jobs.json is re-read before every job, so jobs can be added, reordered or disabled while the queue runs;
* a job whose run dir holds DONE is skipped, one holding FAILED too; anything else resumes (training resumes from
  last.pt, evaluation reuses its per-case cache);
* SIGTERM is passed on to the running step (training then saves a checkpoint) and the queue exits;
* a crashed step is retried after a pause, and marked FAILED after 3 attempts that made no progress;
* while the PAUSED file exists in the runs dir the queue does not start (amosctl pause / resume).
"""

import argparse
import datetime
import json
import os
import signal
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))

state = {"child": None, "stopping": False}


def log(msg):
    print(f"=== {datetime.datetime.now().isoformat(timespec='seconds')} {msg}", flush=True)


def on_term(signum, frame):
    state["stopping"] = True
    child = state["child"]
    log(f"signal {signum}: stopping" + (f" (passing it to pid {child.pid})" if child else ""))
    if child and child.poll() is None:
        child.send_signal(signal.SIGTERM)


def load_jobs(path):
    with open(path) as f:
        spec = json.load(f)
    return spec.get("settings", {}), [j for j in spec["jobs"] if j.get("enabled", True)]


def expand(args, values):
    """Substitute {py} {data} {raw} {runs} {run_dir} (plain replacement: JSON arguments keep their braces)."""
    out = []
    for a in args:
        for k, v in values.items():
            a = a.replace("{" + k + "}", v)
        out.append(a)
    return out


def progress(run_dir):
    """Last logged training iteration (or -1), to tell a crash that made progress from one that did not."""
    path = os.path.join(run_dir, "metrics.jsonl")
    last = -1
    if os.path.exists(path):
        with open(path) as f:
            for line in f:
                try:
                    last = max(last, int(json.loads(line).get("it", -1)))
                except (ValueError, json.JSONDecodeError):
                    pass
    return last


def run(cmd, env):
    log("run: " + " ".join(cmd))
    child = subprocess.Popen(cmd, cwd=REPO, env=env)
    state["child"] = child
    try:
        while True:
            try:
                return child.wait()
            except InterruptedError:
                continue
    finally:
        state["child"] = None


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--jobs", default=os.path.join(HERE, "jobs.json"))
    args = p.parse_args()
    signal.signal(signal.SIGTERM, on_term)
    signal.signal(signal.SIGINT, on_term)

    env = dict(os.environ, PYTHONUNBUFFERED="1")
    failures = {}  # (job, step) -> (attempts without progress, last progress)
    log(f"queue started (pid {os.getpid()})")
    while not state["stopping"]:
        settings, jobs = load_jobs(args.jobs)
        runs = settings["runs"]
        if os.path.exists(os.path.join(runs, "PAUSED")):
            log("PAUSED file present: not starting (amosctl resume)")
            return 0
        values = {"py": sys.executable, "data": settings["data"], "raw": settings["raw"], "runs": runs}
        pending = [j for j in jobs if not any(os.path.exists(os.path.join(runs, j["name"], m)) for m in ("DONE", "FAILED"))]
        if not pending:
            log("queue empty: all jobs DONE or FAILED")
            return 0
        job = pending[0]
        run_dir = os.path.join(runs, job["name"])
        os.makedirs(run_dir, exist_ok=True)
        values["run_dir"] = run_dir
        train_done = os.path.exists(os.path.join(run_dir, "TRAINED"))
        step = "eval" if train_done else "train"
        cmd = expand(job[step] if step == "train" else job.get("eval", settings["default_eval"]), values)
        log(f"job {job['name']}: {step}" + (f" ({job['note']})" if job.get("note") else ""))
        before = progress(run_dir)
        rc = run(cmd, env)
        if state["stopping"]:
            log(f"job {job['name']}: {step} stopped (exit {rc}); resume continues it")
            break
        if rc == 0:
            failures.pop((job["name"], step), None)
            marker = "TRAINED" if step == "train" else "DONE"
            with open(os.path.join(run_dir, marker), "w") as f:
                f.write(datetime.datetime.now().isoformat() + "\n")
            log(f"job {job['name']}: {step} finished")
            continue
        after = progress(run_dir)
        n, _ = failures.get((job["name"], step), (0, before))
        n = 1 if after > before else n + 1
        failures[(job["name"], step)] = (n, after)
        if n >= 3:
            with open(os.path.join(run_dir, "FAILED"), "w") as f:
                f.write(f"{step} exited {rc} three times without progress ({datetime.datetime.now().isoformat()})\n")
            log(f"job {job['name']}: {step} FAILED (exit {rc}, no progress in 3 attempts); moving on")
            continue
        log(f"job {job['name']}: {step} exited {rc} (progress {before} -> {after}); retrying shortly")
        for _ in range(int(os.environ.get("AMOS_RETRY_SECONDS", "60"))):
            if state["stopping"]:
                break
            time.sleep(1)
    log("queue stopped")
    return 0


if __name__ == "__main__":
    sys.exit(main())
