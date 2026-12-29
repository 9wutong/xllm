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

"""FLUX.2-dev sampling with Mistral conditioning."""

from __future__ import annotations

import base64
import math
from pathlib import Path

import folder_paths
import torch
from comfy_api.latest import io
from safetensors import safe_open

from ..client import XLLMServer
from ..execution import generate_image
from ..server import SERVER


def _validate_prompt(tensor: torch.Tensor) -> None:
    if (
        tensor.ndim != 2
        or not 1 <= tensor.shape[0] <= 512
        or tensor.shape[1] != 15360
        or not tensor.is_floating_point()
    ):
        raise ValueError("Expected FLUX.2-dev Mistral hidden states of shape [1..512, 15360]")


class XLLMFlux2ConditioningLoader(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        files = sorted(p.name for p in Path(folder_paths.get_input_directory()).glob("*.safetensors"))
        return io.Schema(
            node_id="XLLMFlux2ConditioningLoader",
            display_name="xLLM FLUX.2-dev Conditioning Loader",
            category="xLLM/FLUX",
            inputs=[io.Combo.Input("filename", options=files)],
            outputs=[io.Conditioning.Output()],
        )

    @classmethod
    def execute(cls, filename: str) -> io.NodeOutput:
        if Path(filename).name != filename or not filename.endswith(".safetensors"):
            raise ValueError("Select a safetensors file in the ComfyUI input directory")
        path = Path(folder_paths.get_input_directory()) / filename
        with safe_open(str(path), framework="pt", device="cpu") as source:
            prompt = source.get_tensor("prompt_embed")
        _validate_prompt(prompt)
        return io.NodeOutput([[prompt.unsqueeze(0), {}]])

    @classmethod
    def fingerprint_inputs(cls, filename: str) -> int:
        return (Path(folder_paths.get_input_directory()) / Path(filename).name).stat().st_mtime_ns


class XLLMFlux2Generate(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="XLLMFlux2Generate",
            display_name="xLLM FLUX.2-dev Generate",
            category="xLLM/FLUX",
            inputs=[
                SERVER.Input("server"),
                io.Conditioning.Input("conditioning"),
                io.Int.Input("width", default=1024, min=16, max=4096, step=16),
                io.Int.Input("height", default=1024, min=16, max=4096, step=16),
                io.Int.Input("steps", default=28, min=1, max=1000),
                io.Float.Input("guidance", default=2.5, min=0, max=100, step=0.1),
                io.Int.Input("seed", default=42, min=0, max=2**63 - 1, control_after_generate=True),
            ],
            outputs=[io.Image.Output(), io.String.Output(display_name="metadata")],
        )

    @classmethod
    def execute(
        cls, server: XLLMServer, conditioning: list, width: int, height: int, steps: int, guidance: float, seed: int
    ) -> io.NodeOutput:
        if width % 16 or height % 16 or not math.isfinite(guidance):
            raise ValueError("FLUX.2-dev requires dimensions divisible by 16 and finite guidance")
        if len(conditioning) != 1 or conditioning[0][0].shape[0] != 1:
            raise ValueError("Expected one FLUX.2-dev prompt")
        metadata = conditioning[0][1]
        if any(
            key in metadata for key in ("mask", "area", "start_percent", "end_percent", "control", "reference_latents")
        ):
            raise ValueError("FLUX.2-dev server mode requires one global text condition")
        prompt = conditioning[0][0][0]
        _validate_prompt(prompt)
        # ComfyUI concatenates layers 10, 20 and 30 in the last dimension.
        layers = prompt.reshape(-1, 3, 5120).transpose(0, 1).to(device="cpu", dtype=torch.bfloat16).contiguous()
        encoded = base64.b64encode(layers.view(torch.uint8).numpy()).decode("ascii")
        embedding = {"datatype": "BF16", "shape": list(layers.shape), "contents": {"bytes_contents": encoded}}
        return generate_image(
            server,
            inputs={"prompt_embed": embedding},
            parameters={
                "size": f"{width}*{height}",
                "num_inference_steps": steps,
                "guidance_scale": guidance,
                "seed": seed,
            },
        )


class XLLMFlux2Loader(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        from ..integrated.checkpoint import transformer_names

        return io.Schema(
            node_id="XLLMFlux2Loader",
            display_name="xLLM FLUX.2-dev DiT Loader",
            category="xLLM/FLUX",
            inputs=[
                io.Combo.Input("transformer", options=transformer_names()),
                io.Int.Input("offload_blocks", default=12, min=0, max=48),
            ],
            outputs=[io.Model.Output()],
        )

    @classmethod
    def execute(cls, transformer: str, offload_blocks: int) -> io.NodeOutput:
        from .dev_dit import load_model

        return io.NodeOutput(load_model(transformer, offload_blocks))
