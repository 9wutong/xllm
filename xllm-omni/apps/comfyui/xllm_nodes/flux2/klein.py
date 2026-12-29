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

"""ComfyUI nodes for the distilled FLUX.2 Klein 4B and 9B checkpoints."""

from __future__ import annotations

from comfy_api.latest import io

from ..client import XLLMServer
from ..execution import generate_image
from ..server import SERVER


class XLLMFlux2KleinGenerate(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="XLLMFlux2KleinGenerate",
            display_name="xLLM FLUX.2 Klein Generate",
            category="xLLM/FLUX",
            inputs=[
                SERVER.Input("server"),
                io.String.Input("prompt", multiline=True),
                io.Int.Input("width", default=1024, min=16, max=4096, step=16),
                io.Int.Input("height", default=1024, min=16, max=4096, step=16),
                io.Int.Input("steps", default=4, min=1, max=1000),
                io.Int.Input("seed", default=42, min=0, max=2**63 - 1, control_after_generate=True),
            ],
            outputs=[io.Image.Output(), io.String.Output(display_name="metadata")],
        )

    @classmethod
    def execute(cls, server: XLLMServer, prompt: str, width: int, height: int, steps: int, seed: int) -> io.NodeOutput:
        if not prompt.strip() or width % 16 or height % 16:
            raise ValueError("Klein requires a prompt and dimensions divisible by 16")
        return generate_image(
            server,
            inputs={"prompt": prompt},
            parameters={
                "size": f"{width}*{height}",
                "num_inference_steps": steps,
                "guidance_scale": 1.0,
                "max_sequence_length": 512,
                "seed": seed,
            },
        )


class XLLMFlux2KleinLoader(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        from ..integrated.checkpoint import transformer_names

        return io.Schema(
            node_id="XLLMFlux2KleinLoader",
            display_name="xLLM FLUX.2 Klein DiT Loader",
            category="xLLM/FLUX",
            inputs=[io.Combo.Input("transformer", options=transformer_names())],
            outputs=[io.Model.Output()],
        )

    @classmethod
    def execute(cls, transformer: str) -> io.NodeOutput:
        from .klein_dit import load_model

        return io.NodeOutput(load_model(transformer))
