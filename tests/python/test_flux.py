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

import os
from pathlib import Path

import pytest
import torch
from diffusers import (
    AutoencoderKL,
    FlowMatchEulerDiscreteScheduler,
    FluxFillPipeline,
    FluxPipeline,
    FluxTransformer2DModel,
)
from PIL import Image
from safetensors import safe_open
from safetensors.torch import save_file
from transformers import CLIPTextConfig, CLIPTextModel

from xllm.python.dit.registry import get_pipeline_class


def _unexpected_collective(*args: object) -> torch.Tensor:
    raise AssertionError("Single-rank FLUX must not call collectives")


@torch.no_grad()
def test_flux_clip_position_ids(tmp_path: Path) -> None:
    config = CLIPTextConfig(
        vocab_size=32,
        hidden_size=32,
        num_attention_heads=2,
        num_hidden_layers=1,
        intermediate_size=64,
        max_position_embeddings=8,
        bos_token_id=1,
        eos_token_id=2,
    )
    config.save_pretrained(tmp_path)
    reference = CLIPTextModel(config).eval().bfloat16()
    weights = tmp_path / "model.safetensors"
    save_file({f"text_model.{k}": v for k, v in reference.state_dict().items()}, weights)
    pipeline = get_pipeline_class("FluxPipeline")("cpu", True, 0, 1, 0, 1, 0, 1, *([_unexpected_collective] * 5))
    with safe_open(weights, framework="pt") as shard:
        pipeline.load_component("text_encoder", str(tmp_path), [shard])
    ids = torch.tensor([[1, 9, 12, 2]])
    actual = pipeline._components["text_encoder"](ids)
    torch.testing.assert_close(actual.pooler_output, reference(ids).pooler_output)


@pytest.mark.skipif(os.environ.get("XLLM_TEST_NPU") != "1", reason="requires an idle NPU")
@pytest.mark.parametrize(("pipeline_class", "channels"), [(FluxPipeline, 64), (FluxFillPipeline, 384)])
@torch.no_grad()
def test_flux_matches_diffusers(tmp_path: Path, pipeline_class: type, channels: int) -> None:
    torch.manual_seed(42)
    device = torch.device("npu:0")
    transformer = FluxTransformer2DModel(
        in_channels=channels,
        out_channels=64,
        num_layers=1,
        num_single_layers=2,
        num_attention_heads=2,
        attention_head_dim=128,
        guidance_embeds=True,
    ).eval()
    vae = AutoencoderKL(
        block_out_channels=(32, 32, 32, 32),
        down_block_types=("DownEncoderBlock2D",) * 4,
        up_block_types=("UpDecoderBlock2D",) * 4,
        latent_channels=16,
        shift_factor=0.1159,
        scaling_factor=0.3611,
    ).eval()
    scheduler = FlowMatchEulerDiscreteScheduler(use_dynamic_shifting=True)
    pipeline = get_pipeline_class(pipeline_class.__name__)(
        str(device), True, 0, 1, 0, 1, 0, 1, *([_unexpected_collective] * 5)
    )
    pipeline._components.update(tokenizer=None, tokenizer_2=None, text_encoder=None, text_encoder_2=None)
    for name, model in (("transformer", transformer), ("vae", vae)):
        path = tmp_path / name
        model.save_pretrained(path)
        with safe_open(path / "diffusion_pytorch_model.safetensors", framework="pt") as shard:
            pipeline.load_component(name, str(path), [shard])
    scheduler.save_pretrained(tmp_path / "scheduler")
    pipeline.load_component("scheduler", str(tmp_path / "scheduler"), [])
    reference = pipeline_class(
        transformer=transformer.to(device, torch.bfloat16),
        vae=vae.to(device, torch.bfloat16),
        scheduler=scheduler,
        tokenizer=None,
        tokenizer_2=None,
        text_encoder=None,
        text_encoder_2=None,
    )
    prompt = torch.randn(1, 16, 4096, device=device, dtype=torch.bfloat16)
    pooled = torch.randn(1, 768, device=device, dtype=torch.bfloat16)
    # Cross the 32-step modulation boundary and exercise the final partial chunk.
    generation = dict(height=64, width=96, num_inference_steps=33, guidance_scale=3.5, max_sequence_length=16)
    media: dict[str, torch.Tensor] = {}
    if pipeline_class is FluxFillPipeline:
        image = torch.randint(256, (1, 3, 64, 96), dtype=torch.uint8)
        mask = torch.zeros_like(image)
        mask[:, :, 16:48, 24:72] = 255
        media = {"mask_image": mask, "image": image}
    expected = reference(
        **{name: Image.fromarray(value[0].permute(1, 2, 0).numpy()) for name, value in media.items()},
        prompt_embeds=prompt,
        pooled_prompt_embeds=pooled,
        generator=torch.Generator().manual_seed(0),
        output_type="pt",
        **generation,
    ).images
    batch = dict(
        generation_params=dict(**generation, seed=0, seed_is_set=True),
        media_sources=[(name, "image", value, {}) for name, value in media.items()],
        tensor_sources=[("prompt_embed", prompt, {}), ("pooled_prompt_embed", pooled, {})],
    )
    outputs, audio = pipeline.forward(batch)
    assert not audio
    assert len(outputs) == 1
    # NPU RoPE and attention round to BF16 before the VAE.
    error = (outputs[0] - expected.float()).abs()
    assert error.mean() < 1 / 255
    assert error.max() < 8 / 255

    # Packing Q and K must not change the original checkpoint on reload.
    path = tmp_path / "transformer"
    with safe_open(path / "diffusion_pytorch_model.safetensors", framework="pt") as shard:
        pipeline.load_component("transformer", str(path), [shard])
    pipeline.load_component("scheduler", str(tmp_path / "scheduler"), [])
    reloaded, _ = pipeline.forward(batch)
    torch.testing.assert_close(reloaded[0], outputs[0], rtol=0, atol=0)
