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

"""Distilled FLUX.2 Klein transformer loading."""

from __future__ import annotations

import json

from comfy.model_patcher import ModelPatcher

from ..integrated.checkpoint import open_shards
from .dit import Flux2DiT, bind_flux2


class KleinDiT(Flux2DiT):
    def load(self) -> None:
        from xllm_omni.python.dit.models.transformers.flux2 import load_transformer
        from xllm_omni.python.dit.parallel import TensorParallel

        tp = TensorParallel(rank=0, size=1, reduce=lambda x: x, gather=lambda x: x)
        with open_shards(self.files) as shards:
            transformer = load_transformer(str(self.directory), shards, self.device, tp, is_klein=True)
        # Keep the fused projections outside ComfyUI's module traversal.
        self._backend = (transformer.eval(),)


def load_model(name: str) -> ModelPatcher:
    adapter = KleinDiT(name)
    index = adapter.directory.parent / "model_index.json"
    if not index.is_file() or json.loads(index.read_text(encoding="utf-8")).get("is_distilled") is not True:
        raise ValueError("Select the transformer directory of a distilled FLUX.2 Klein checkpoint")
    return bind_flux2(adapter)
