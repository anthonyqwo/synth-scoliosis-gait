"""Optional activation recomputation for the training-only OpenGait ResNet9."""
from contextlib import contextmanager, nullcontext
from functools import wraps

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint


@contextmanager
def isolated_buffers(blocks):
    # Recomputing with the same per-batch statistics must not update running
    # means, variances or num_batches_tracked a second time.
    originals = []
    try:
        for block in blocks:
            for module in block.modules():
                if isinstance(module, nn.modules.batchnorm._BatchNorm) and module.track_running_stats:
                    for name in ('running_mean','running_var','num_batches_tracked'):
                        value = getattr(module,name)
                        originals.append((module,name,value))
                        setattr(module,name,value.clone())
        yield
    finally:
        for module,name,value in originals:
            setattr(module,name,value)


def segment(x,*blocks):
    def apply(tensor):
        for block in blocks:
            tensor = block(tensor)
        return tensor
    return checkpoint(apply,x,use_reentrant=False,
                      context_fn=lambda: (nullcontext(),isolated_buffers(blocks)))


def install(resnet):
    original = resnet.forward
    if getattr(original,'recompute',False):
        return

    @wraps(original)
    def forward(self,x):
        if not self.training or not torch.is_grad_enabled():
            return original(self,x)
        x = segment(x,self.conv1,self.bn1,self.relu)
        if self.maxpool_flag:
            x = self.maxpool(x)
        for block in (self.layer1,self.layer2,self.layer3,self.layer4):
            x = segment(x,block)
        return x

    forward.recompute = True
    resnet.forward = forward
