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

"""FLUX.1 Canny with an xLLM server or a local transformer."""

from __future__ import annotations

import math

import torch
from comfy_api.latest import io

from ..client import XLLMServer
from ..execution import generate_image
from ..media import image_source
from ..server import SERVER


class XLLMFluxControlGenerate(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="XLLMFluxControlGenerate",
            display_name="xLLM FLUX.1 Canny Generate",
            category="xLLM/FLUX",
            inputs=[
                SERVER.Input("server"),
                io.String.Input("prompt", multiline=True),
                io.Image.Input("control_image"),
                io.Int.Input("steps", default=28, min=1, max=1000),
                io.Float.Input("guidance", default=10.0, min=0.0, max=100.0, step=0.1),
                io.Int.Input("seed", default=42, min=0, max=2**63 - 1, control_after_generate=True),
            ],
            outputs=[io.Image.Output(), io.String.Output(display_name="metadata")],
        )

    @classmethod
    def execute(
        cls,
        server: XLLMServer,
        prompt: str,
        control_image: torch.Tensor,
        steps: int,
        guidance: float,
        seed: int,
    ) -> io.NodeOutput:
        if not prompt.strip() or not math.isfinite(guidance):
            raise ValueError("FLUX.1 Canny requires a prompt and finite guidance")
        batch, height, width, channels = control_image.shape
        if batch != 1 or channels != 3 or min(height, width) < 16 or width % 16 or height % 16:
            raise ValueError("Expected one RGB image with width and height divisible by 16")
        sources = [image_source("control_image", control_image[0])]
        return generate_image(
            server,
            inputs={"prompt": prompt, "media_sources": sources},
            parameters={
                "size": f"{width}*{height}",
                "num_inference_steps": steps,
                "guidance_scale": guidance,
                "max_sequence_length": 512,
                "seed": seed,
            },
        )


class XLLMFluxControlLoader(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        from ..integrated.checkpoint import transformer_names

        return io.Schema(
            node_id="XLLMFluxControlLoader",
            display_name="xLLM FLUX.1 Canny DiT Loader",
            category="xLLM/FLUX",
            inputs=[io.Combo.Input("transformer", options=transformer_names())],
            outputs=[io.Model.Output()],
        )

    @classmethod
    def execute(cls, transformer: str) -> io.NodeOutput:
        from .dit import load_model

        return io.NodeOutput(load_model(transformer, channels=32))
