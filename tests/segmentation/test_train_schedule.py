import json
import os
import sys

import pytest

from perceiver.scripts.segmentation.train_perceiver_unet import holdout_split, lr_factor, lr_lambda, parse_args

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "scripts", "amos"))


def _old_lr_lambda(warmup, total):  # the schedule before extension cycles existed
    def f(it):
        if it < warmup:
            return 0.01 + 0.99 * it / warmup
        return max(0.0, 1.0 - (it - warmup) / max(1, total - warmup)) ** 0.9

    return f


def test_main_cycle_matches_previous_schedule():
    new, old = lr_lambda(2000, 100_000), _old_lr_lambda(2000, 100_000)
    for it in [0, 1, 1999, 2000, 2001, 50_000, 99_999, 100_000]:
        assert new(it) == pytest.approx(old(it))


def test_extension_cycle_warm_restarts():
    cycles = [dict(start=0, end=100, warmup=10, peak=1.0)]
    f = lr_factor(cycles)
    assert f(100) == 0.0
    cycles.append(dict(start=100, end=150, warmup=5, peak=0.5))  # appended in place while training
    assert f(99) > 0.0
    assert f(100) == pytest.approx(0.5 * 0.01)
    assert f(105) == pytest.approx(0.5)
    assert 0.0 < f(140) < 0.5
    assert f(150) == 0.0


class _Case:
    def __init__(self, i):
        self.case_id, self.modality = f"amos_{i:04d}", "mri" if i >= 500 else "ct"


def test_holdout_split_keeps_modality_mix():
    cases = [_Case(i) for i in range(200)] + [_Case(500 + i) for i in range(40)]
    train, held = holdout_split(cases, 30)
    assert len(train) == 210 and len(held) == 30
    assert not {c.case_id for c in train} & {c.case_id for c in held}
    assert 3 <= sum(c.modality == "mri" for c in held) <= 7
    assert holdout_split(cases, 0) == (cases, [])


def test_hparams_json_overrides(tmp_path):
    p = tmp_path / "best_args.json"
    p.write_text(json.dumps({"lr": 1e-3, "aug_json": '{"p_rotate": 0.3}'}))
    args = parse_args(["--data-dir", "d", "--run-dir", "r", "--lr", "5e-4", "--hparams-json", str(p)])
    assert args.lr == 1e-3 and json.loads(args.aug_json) == {"p_rotate": 0.3}
    p.write_text(json.dumps({"not_an_arg": 1}))
    with pytest.raises(SystemExit):
        parse_args(["--data-dir", "d", "--run-dir", "r", "--hparams-json", str(p)])


def test_hpo_trial_args_round_trip_through_hparams_json(tmp_path):
    import hpo_nevergrad as h

    values = h.to_args(h.DEFAULTS, {"write_query": "position"}, {"p_mirror": [0, 0, 0.5]})
    p = tmp_path / "best_args.json"
    p.write_text(json.dumps(values))
    args = parse_args(["--data-dir", "d", "--run-dir", "r", "--hparams-json", str(p)])
    assert args.lr == pytest.approx(5e-4)
    assert json.loads(args.model_json) == {"write_query": "position", "drop_path": 0.1, "num_latents": 256}
    assert json.loads(args.loss_json) == {"dice_weight": 1.0}
    # the same values as command-line flags parse to the same arguments
    args2 = parse_args(["--data-dir", "d", "--run-dir", "r", *h.cli(values)])
    assert vars(args2)["model_json"] == args.model_json and args2.lr == args.lr


def test_reference_cycles(tmp_path):
    import torch

    from perceiver.scripts.segmentation.train_perceiver_unet import reference_cycles

    cycles = [dict(start=0, end=100, warmup=10, peak=1.0), dict(start=100, end=150, warmup=5, peak=0.5)]
    torch.save({"iteration": 150, "cycles": cycles, "args": {"warmup": 10}}, tmp_path / "last.pt")
    with pytest.raises(SystemExit):  # not finished
        reference_cycles(str(tmp_path))
    (tmp_path / "TRAINED").write_text("")
    assert reference_cycles(str(tmp_path)) == cycles
    torch.save({"iteration": 100, "args": {"warmup": 10}}, tmp_path / "last.pt")  # run without extensions
    assert reference_cycles(str(tmp_path)) == [dict(start=0, end=100, warmup=10, peak=1.0)]
    torch.save({"iteration": 120, "cycles": cycles, "args": {"warmup": 10}}, tmp_path / "last.pt")
    with pytest.raises(SystemExit):  # stopped inside a cycle
        reference_cycles(str(tmp_path))


def test_train_splits_argument():
    args = parse_args(["--data-dir", "d", "--run-dir", "r"])
    assert args.train_splits == ["train"]
    args = parse_args(["--data-dir", "d", "--run-dir", "r", "--train-splits", "train", "val"])
    assert args.train_splits == ["train", "val"]
