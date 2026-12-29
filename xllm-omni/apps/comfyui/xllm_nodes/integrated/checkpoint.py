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

"""Open Diffusers transformer weights from ComfyUI's diffusion_models directory."""

from __future__ import annotations

import json
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from pathlib import Path

import folder_paths
from safetensors import safe_open

_WEIGHTS = "diffusion_pytorch_model.safetensors"


def transformer_names() -> list[str]:
    return sorted(
        {
            str(Path(name).parent)
            for name in folder_paths.get_filename_list("diffusion_models")
            if Path(name).name == _WEIGHTS or Path(name).match("diffusion_pytorch_model-00001-of-*.safetensors")
        }
    )


def transformer_path(name: str) -> Path:
    if name not in transformer_names():
        raise ValueError(f"Unknown diffusion_models transformer: {name}")
    config = folder_paths.get_full_path_or_raise("diffusion_models", str(Path(name) / "config.json"))
    return Path(config).parent


def weight_files(directory: Path) -> list[Path]:
    index = directory / f"{_WEIGHTS}.index.json"
    if not index.exists():
        return [directory / _WEIGHTS]
    names = sorted(set(json.loads(index.read_text(encoding="utf-8"))["weight_map"].values()))
    if not names or any(Path(name).name != name or not name.endswith(".safetensors") for name in names):
        raise ValueError(f"Invalid transformer shard names in {index}")
    return [directory / name for name in names]


@contextmanager
def open_shards(files: list[Path]) -> Iterator[list[safe_open]]:
    with ExitStack() as stack:
        yield [stack.enter_context(safe_open(str(path), framework="pt", device="cpu")) for path in files]
