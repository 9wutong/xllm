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

"""Use xLLM's FLUX.1 transformer for ComfyUI sampler predictions."""

from __future__ import annotations

import json
from typing import Any

import torch
from comfy import model_management, supported_models
from comfy.ldm.common_dit import pad_to_patch_size
from comfy.model_patcher import ModelPatcher
from einops import rearrange

from ..integrated import IntegratedDiT, IntegratedModelPatcher, bind_model
from ..integrated.checkpoint import open_shards, transformer_path, weight_files


class FluxDiT(IntegratedDiT):
    dtype = torch.bfloat16
    patch_size = 2

    def __init__(self, name: str, device: torch.device, channels: int) -> None:
        super().__init__()
        self.directory = transformer_path(name)
        config = json.loads((self.directory / "config.json").read_text(encoding="utf-8"))
        if config.get("_class_name") != "FluxTransformer2DModel" or config.get("quantization_config"):
            raise ValueError("Expected an unquantized FLUX.1 transformer")
        if config.get("in_channels") != channels * 4:
            raise ValueError(f"Expected {channels * 4} packed input channels for this FLUX.1 loader")
        self.channels = channels
        self.files = weight_files(self.directory)
        self.device = device

    def load(self) -> None:
        from xllm_omni.python.dit.models.transformers.flux import load_transformer

        with open_shards(self.files) as shards:
            transformer = load_transformer(str(self.directory), shards, self.device, in_channels=self.channels * 4)
        # The patcher must not move or patch xLLM's fused weights as a ComfyUI submodule.
        self._backend = (transformer.eval(),)

    def unload(self) -> None:
        self._backend = ()

    def forward_step(self, x: torch.Tensor, timestep: torch.Tensor, **conditions: Any) -> torch.Tensor:
        if x.shape[:2] != (1, self.channels) or timestep.numel() != 1:
            raise ValueError("xLLM FLUX.1 requires one latent image per call. Use batch size 1 and CFG 1.")
        if any(
            conditions.get(key) is not None
            for key in ("control", "ref_latents", "attention_mask", "view_grid", "token_keep")
        ):
            raise ValueError("xLLM FLUX.1 does not support additional conditioning")
        options = conditions.get("transformer_options", {})
        if any(options.get(key) for key in ("rope_options", "patches", "patches_replace")):
            raise ValueError("xLLM FLUX.1 does not support RoPE overrides or transformer patches")
        context = conditions["context"].to(self.dtype)
        pooled = conditions["y"].to(self.dtype)
        guidance = conditions.get("guidance")
        if guidance is None:
            raise ValueError("Connect FluxGuidance to the positive conditioning")
        height, width = x.shape[-2:]
        padded = pad_to_patch_size(x)
        rows, cols = padded.shape[-2] // 2, padded.shape[-1] // 2
        latents = rearrange(padded, "b c (h p) (w q) -> b (h w) (c p q)", p=2, q=2)
        text_ids = torch.zeros((context.shape[1], 3), device=x.device)
        image_ids = torch.zeros((rows, cols, 3), device=x.device)
        image_ids[:, :, 1] = torch.arange(rows, device=x.device)[:, None]
        image_ids[:, :, 2] = torch.arange(cols, device=x.device)
        (transformer,) = self._backend
        condition = transformer.prepare_condition(context, text_ids, image_ids.flatten(0, 1))
        # ComfyUI passes normalized flow time. xLLM takes scheduler timesteps in [0, 1000].
        times = timestep.float().reshape(1) * 1000
        step = next(transformer.step_conditions(times, pooled, guidance.to(self.dtype).reshape(1)))
        prediction = transformer(latents.to(self.dtype), condition, step)
        velocity = rearrange(prediction, "b (h w) (c p q) -> b c (h p) (w q)", h=rows, w=cols, p=2, q=2)
        return velocity[:, :, :height, :width].to(x.dtype)


def load_model(name: str, *, channels: int = 16) -> ModelPatcher:
    device = model_management.get_torch_device()
    if device.type != "npu":
        raise ValueError("Integrated FLUX.1 requires an Ascend NPU. Use xLLM Server for remote generation.")
    adapter = FluxDiT(name, device, channels)
    config = supported_models.Flux({"disable_unet_model_creation": True, "in_channels": channels, "out_channels": 16})
    patcher = IntegratedModelPatcher(
        config.get_model({}, device=device),
        load_device=device,
        offload_device=model_management.unet_offload_device(),
        size=sum(path.stat().st_size for path in adapter.files),
    )
    return bind_model(patcher, adapter)
