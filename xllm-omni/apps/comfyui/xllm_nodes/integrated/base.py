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

"""Keep local xLLM weights alive across sampling calls until ComfyUI evicts the model."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import torch
from comfy.model_management import throw_exception_if_processing_interrupted
from comfy.model_patcher import ModelPatcher
from comfy.patcher_extension import CallbacksMP


class IntegratedDiT(torch.nn.Module, ABC):
    """A weightless ComfyUI diffusion module backed by one local xLLM model."""

    dtype: torch.dtype

    def __init__(self) -> None:
        super().__init__()
        self.loaded = False

    @abstractmethod
    def load(self) -> None:
        """Initialize the local backend on first use."""

    @abstractmethod
    def unload(self) -> None:
        """Drop backend resources, including any left by a failed load."""

    @abstractmethod
    def forward_step(self, x: Any, timestep: torch.Tensor, **conditions: Any) -> Any:
        """Predict one step in the sampler's latent layout."""

    @staticmethod
    def check_interrupt() -> None:
        throw_exception_if_processing_interrupted()

    @contextmanager
    def execution(self) -> Iterator[None]:
        try:
            self.check_interrupt()
            if not self.loaded:
                self.loaded = True
                self.load()
                self.check_interrupt()
            yield
            self.check_interrupt()
        except BaseException:
            self.close()
            raise

    def forward(self, x: Any, timestep: torch.Tensor, **conditions: Any) -> Any:
        with self.execution():
            return self.forward_step(x, timestep, **conditions)

    def close(self) -> None:
        if self.loaded:
            self.loaded = False
            self.unload()


class IntegratedModelPatcher(ModelPatcher):
    def loaded_size(self) -> int:
        # ComfyUI cannot count the fused weights via the empty module's state_dict.
        return self.model_size() if self.model.diffusion_model.loaded else 0


def bind_model(patcher: ModelPatcher, adapter: IntegratedDiT) -> ModelPatcher:
    def detach(model: ModelPatcher, unpatch_all: bool) -> None:
        # ComfyUI also detaches a patcher when handing the same model to a clone.
        if unpatch_all:
            adapter.close()

    patcher.model.diffusion_model = adapter.eval()
    patcher.add_callback(CallbacksMP.ON_DETACH, detach)
    return patcher
