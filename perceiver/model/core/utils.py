import os

import torch
import torch.nn as nn
import torch.utils.checkpoint


class Sequential(nn.Sequential):
    def forward(self, *x, **kwargs):
        for i, module in enumerate(self):
            if type(x) == tuple:
                if i == 0:
                    x = module(*x, **kwargs)
                else:
                    x = module(*x)
            else:
                x = module(x)
        return x


class CheckpointWrapper(nn.Module):
    """Activation checkpointing for a module (replaces the unmaintained `fairscale.nn.checkpoint_wrapper`).

    Activations inside the wrapped module are recomputed during the backward pass. With `offload_to_cpu`, the
    tensors saved at the module boundary are additionally kept in pinned host memory.
    """

    def __init__(self, module: nn.Module, offload_to_cpu: bool = False):
        super().__init__()
        self.module = module
        self.offload_to_cpu = offload_to_cpu

    def forward(self, *args, **kwargs):
        if not torch.is_grad_enabled():
            return self.module(*args, **kwargs)
        if self.offload_to_cpu:
            with torch.autograd.graph.save_on_cpu(pin_memory=True):
                return torch.utils.checkpoint.checkpoint(self.module, *args, use_reentrant=False, **kwargs)
        return torch.utils.checkpoint.checkpoint(self.module, *args, use_reentrant=False, **kwargs)


def checkpoint_wrapper(module: nn.Module, offload_to_cpu: bool = False) -> nn.Module:
    return CheckpointWrapper(module, offload_to_cpu=offload_to_cpu)


class Residual(nn.Module):
    def __init__(self, module: nn.Module):
        super().__init__()
        self.module = module

    def forward(self, *args, **kwargs):
        return self.module(*args, **kwargs) + args[0]


def init_parameters(module, init_scale):
    for m in module.modules():
        if isinstance(m, nn.Linear):
            m.weight.data.normal_(mean=0.0, std=init_scale)
            if m.bias is not None:
                m.bias.data.zero_()
        elif isinstance(m, nn.Embedding):
            m.weight.data.normal_(mean=0.0, std=init_scale)


def freeze(module: nn.Module):
    for param in module.parameters():
        param.requires_grad = False


def is_checkpoint(path: str):
    # TODO: provide a more robust implementation
    return os.path.splitext(path)[1] == ".ckpt"
