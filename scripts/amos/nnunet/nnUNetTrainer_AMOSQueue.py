"""nnU-Net default trainer made pausable for the AMOS experiment queue.

* checkpoint_latest.pth every 5 epochs (default 50);
* SIGTERM/SIGINT during training: checkpoint at once and exit with code 3; the interrupted epoch is redone on
  resume (nnUNetv2_train ... --c);
* SIGTERM during the final validation: exit at once (it is rerun on resume).

Installed by symlinking this file into nnunetv2/training/nnUNetTrainer/variants/ (see scripts/amos/nnunet_train.sh).
"""

import signal
import sys
from os.path import join

import torch

from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer


class nnUNetTrainer_AMOSQueue(nnUNetTrainer):
    def __init__(self, plans: dict, configuration: str, fold: int, dataset_json: dict,
                 device: torch.device = torch.device("cuda")):
        super().__init__(plans, configuration, fold, dataset_json, device)
        self.save_every = 5
        self._stop_requested = False
        self._training_active = False
        signal.signal(signal.SIGTERM, self._on_signal)
        signal.signal(signal.SIGINT, self._on_signal)

    def _on_signal(self, signum, frame):
        if self._training_active:
            self.print_to_log_file(f"signal {signum}: checkpointing and stopping")
            self._stop_requested = True
        else:
            print(f"signal {signum} outside training: exiting", flush=True)
            sys.exit(3)

    def _stop_now(self):
        # save as if the current epoch had not started, so that resuming redoes it
        self.current_epoch -= 1
        self.save_checkpoint(join(self.output_folder, "checkpoint_latest.pth"))
        self.print_to_log_file("stopped; resume with nnUNetv2_train ... --c")
        sys.exit(3)

    def on_train_start(self):
        super().on_train_start()
        self._training_active = True

    def on_train_end(self):
        self._training_active = False
        super().on_train_end()

    def train_step(self, batch: dict) -> dict:
        if self._stop_requested:
            self._stop_now()
        return super().train_step(batch)

    def validation_step(self, batch: dict) -> dict:
        if self._stop_requested:
            self._stop_now()
        return super().validation_step(batch)
