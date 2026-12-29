# Copyright 2026 The xLLM Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://github.com/xLLM-AI/xllm/blob/main/LICENSE
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Load the FLUX.2-dev DiT, with optional CPU offload for the last single-stream blocks."""

from __future__ import annotations

import math

import torch
from comfy.model_base import Flux2
from comfy.model_patcher import ModelPatcher

from ..integrated.checkpoint import open_shards
from .dit import Flux2DiT, bind_flux2


class Flux2DevDiT(Flux2DiT):
    def __init__(self, name: str, offload_blocks: int) -> None:
        super().__init__(name)
        if self.context_width != 15360 or not 0 <= offload_blocks <= self.single_layers:
            raise ValueError("Expected a FLUX.2-dev checkpoint and a valid number of offloaded blocks")
        self.offload_blocks = offload_blocks
        self.staging_size = 0
        if offload_blocks:
            # Count BF16 weights from the headers, before allocating the transformer.
            resident = 0
            with open_shards(self.files) as shards:
                for shard in shards:
                    for key in shard.keys():
                        size = math.prod(shard.get_slice(key).get_shape()) * self.dtype.itemsize
                        if (
                            key.startswith("single_transformer_blocks.")
                            and int(key.split(".")[1]) >= self.single_layers - offload_blocks
                        ):
                            self.staging_size = max(self.staging_size, size)
                        else:
                            resident += size
            self.weight_size = resident

    def load(self) -> None:
        from xllm_omni.python.dit.models.transformers.flux2 import load_transformer
        from xllm_omni.python.dit.parallel import TensorParallel

        tp = TensorParallel(rank=0, size=1, reduce=lambda x: x, gather=lambda x: x)
        # The BF16 transformer alone takes 60 GiB. Avoid staging it all on a 64 GB NPU.
        target = torch.device("cpu") if self.offload_blocks else self.device
        with open_shards(self.files) as shards:
            transformer = load_transformer(str(self.directory), shards, target, tp)
        if self.offload_blocks:
            from accelerate import cpu_offload

            for name, module in transformer.named_children():
                self.check_interrupt()
                if name != "single_transformer_blocks":
                    module.to(self.device)
                    continue
                for i, block in enumerate(module):
                    self.check_interrupt()
                    if i < len(module) - self.offload_blocks:
                        block.to(self.device)
                    else:
                        cpu_offload(block, execution_device=self.device)
        self._backend = (transformer.eval(),)


class Flux2DevModel(Flux2):
    def memory_required(self, input_shape: list[int], cond_shapes: dict | None = None) -> int:
        # Accelerate stages the offloaded projections one at a time.
        return super().memory_required(input_shape, cond_shapes=cond_shapes or {}) + self.diffusion_model.staging_size


def load_model(name: str, offload_blocks: int) -> ModelPatcher:
    return bind_flux2(Flux2DevDiT(name, offload_blocks), Flux2DevModel)
