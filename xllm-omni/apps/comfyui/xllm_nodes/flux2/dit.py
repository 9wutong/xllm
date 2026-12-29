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

"""Run one FLUX.2 diffusion step in the ComfyUI latent layout."""

from __future__ import annotations

import json
from typing import Any

import torch
from comfy import model_base, model_management, supported_models
from comfy.model_patcher import ModelPatcher

from ..integrated import IntegratedDiT, IntegratedModelPatcher, bind_model
from ..integrated.checkpoint import transformer_path, weight_files


class Flux2DiT(IntegratedDiT):
    dtype = torch.bfloat16
    patch_size = 1

    def __init__(self, name: str) -> None:
        super().__init__()
        self.directory = transformer_path(name)
        config = json.loads((self.directory / "config.json").read_text(encoding="utf-8"))
        if config.get("_class_name") != "Flux2Transformer2DModel" or config.get("quantization_config"):
            raise ValueError("Expected an unquantized FLUX.2 transformer")
        self.context_width = config["joint_attention_dim"]
        self.hidden_size = config["num_attention_heads"] * config["attention_head_dim"]
        self.files = weight_files(self.directory)
        self.single_layers = config["num_single_layers"]
        self.weight_size = sum(path.stat().st_size for path in self.files)
        self.device = model_management.get_torch_device()
        if self.device.type != "npu":
            raise ValueError("Integrated FLUX.2 requires an Ascend NPU")

    def unload(self) -> None:
        self._backend = ()

    def forward_step(self, x: torch.Tensor, timestep: torch.Tensor, **conditions: Any) -> torch.Tensor:
        if x.shape[:2] != (1, 128) or timestep.numel() != 1:
            raise ValueError("Use Empty Flux 2 Latent, batch size 1 and CFG 1")
        if any(conditions.get(key) is not None for key in ("control", "ref_latents", "attention_mask", "view_grid")):
            raise ValueError("xLLM FLUX.2 supports text-to-image sampling only")
        options = conditions.get("transformer_options", {})
        if any(options.get(key) for key in ("rope_options", "patches", "patches_replace")):
            raise ValueError("xLLM FLUX.2 does not support RoPE overrides or transformer patches")
        context = conditions["context"]
        if context.ndim != 3 or context.shape[0] != 1 or context.shape[2] != self.context_width:
            raise ValueError(f"Expected FLUX.2 conditioning of width {self.context_width}")

        # FLUX.2 VAE latents already contain the packed 2x2 patches.
        height, width = x.shape[-2:]
        text_ids = torch.zeros((1, context.shape[1], 4), device=x.device)
        text_ids[0, :, 3] = torch.arange(context.shape[1], device=x.device)
        image_ids = torch.zeros((1, height, width, 4), device=x.device)
        image_ids[0, :, :, 1] = torch.arange(height, device=x.device)[:, None]
        image_ids[0, :, :, 2] = torch.arange(width, device=x.device)
        (transformer,) = self._backend
        condition = transformer.prepare_condition(context.to(self.dtype), text_ids, image_ids.flatten(1, 2))
        guidance = conditions.get("guidance")
        if guidance is None:
            guidance = torch.ones(1, device=x.device, dtype=self.dtype)
        guidance = guidance.to(self.dtype).reshape(1)
        times = timestep.float().reshape(1) * 1000
        step = next(transformer.step_conditions(times, guidance))
        latents = x.flatten(2).transpose(1, 2).to(self.dtype).contiguous()
        prediction = transformer(latents, condition, step)
        return prediction.transpose(1, 2).reshape_as(x).to(x.dtype)


def bind_flux2(adapter: Flux2DiT, model_type: type[model_base.Flux2] = model_base.Flux2) -> ModelPatcher:
    device = adapter.device
    config = supported_models.Flux2(
        {
            "disable_unet_model_creation": True,
            "hidden_size": adapter.hidden_size,
            "in_channels": 128,
            "out_channels": 128,
        }
    )
    patcher = IntegratedModelPatcher(
        model_type(config, device=device),
        load_device=device,
        offload_device=model_management.unet_offload_device(),
        size=adapter.weight_size,
    )
    return bind_model(patcher, adapter)
