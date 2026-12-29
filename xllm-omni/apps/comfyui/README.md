<!-- Copyright 2026 The xLLM Authors.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    https://github.com/xLLM-AI/xllm/blob/main/LICENSE

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
-->

# xLLM for ComfyUI

Run FLUX.1-dev or MiniMax-H3 on an xLLM server. For FLUX.1-dev you can
also use a local xLLM transformer with ComfyUI's sampler.

## Install

Copy [`xllm_nodes`](xllm_nodes) to `ComfyUI/custom_nodes/xllm_nodes` and
restart ComfyUI. From the xLLM repository root, run

```bash
cp -R xllm-omni/apps/comfyui/xllm_nodes /path/to/ComfyUI/custom_nodes/
```

Use ComfyUI with the V3 API (`comfy_api.latest`). MiniMax-H3 also needs native `VIDEO`
and MiniMax-H3 text encoding. ComfyUI already includes `torch` and `aiohttp`.

## FLUX.1-dev

Both examples return a native `IMAGE` to Save Image. Submit the API prompt
dictionaries below to ComfyUI or connect the nodes in the UI.

### Server mode

Start the [FLUX.1-dev service](../../../docs/src/content/docs/en/cookbook/diffusion_models/flux/flux.md#start-the-service).
Connect **xLLM Server** to **xLLM FLUX.1-dev Generate**. Set the server URL
without `/v1` and match the model ID to `--model_id`. ComfyUI needs no local
weights or xLLM installation. Use multiples of 16 for width and height.
The node returns one RGB image and JSON metadata.

[Server workflow](workflows/flux_server_api.json)

### Integrated mode

Install xLLM in ComfyUI's Python environment on a single Ascend NPU.
Use the BF16 Diffusers transformer directory, including `config.json`,
the safetensors files and their index if sharded. The example expects
these paths relative to `ComfyUI/models/`.

| Path | Component |
| --- | --- |
| `diffusion_models/flux1-dev/` | Contents of `FLUX.1-dev/transformer/` |
| `text_encoders/clip_l.safetensors` | CLIP-L |
| `text_encoders/t5xxl.safetensors` | T5-XXL in one file |
| `vae/ae.safetensors` | FLUX.1 autoencoder |

Select `flux1-dev` in **xLLM FLUX.1-dev DiT Loader** and connect its
`MODEL` output to KSampler. Use batch size 1, CFG 1 and FluxGuidance.
ComfyUI runs both text encoders, scheduling and VAE decoding. The xLLM
transformer stays resident until model eviction. LoRA, ControlNet,
reference images and custom RoPE settings are unsupported.

[Integrated workflow](workflows/flux_integrated_api.json)

To run either example from this directory, adjust the filenames or server
address in the JSON and set `workflow` to the desired file.

```bash
workflow=workflows/flux_integrated_api.json
jq '{prompt: .}' "$workflow" | curl -fsS http://127.0.0.1:8188/api/prompt \
  -H 'Content-Type: application/json' --data-binary @-
```

## FLUX.2-dev

Both workflows accept one ComfyUI FLUX.2 text conditioning. Use CLIP
Text Encode with a FLUX.2 Mistral encoder, or save the `prompt` tensor from
the FLUX.2-dev cookbook before reshaping it.

```python
from safetensors.torch import save_file

save_file({"prompt_embed": prompt[0].cpu().contiguous()}, "flux2-prompt.safetensors")
```

Put the file in ComfyUI's input directory. **xLLM FLUX.2-dev Conditioning
Loader** reads a floating-point tensor of shape `[tokens, 15360]`, with 1
to 512 tokens. Recompute it for each prompt. Server mode sends the three
Mistral layers as BF16 to the service running with `--model_id=flux2-dev`.

For integrated mode, link the Diffusers `transformer/` directory to
`models/diffusion_models/flux2-dev` and use `models/vae/flux2-vae.safetensors`.
Choose Empty Flux 2 Latent, batch size 1 and CFG 1. On a 64 GB Ascend NPU,
keep the last 12 single-stream blocks on the host with Accelerate.
Set `offload_blocks` to zero only when the entire BF16 model and activations fit.

[Server Mode](workflows/flux2_dev_server_api.json) · [Integrated Mode](workflows/flux2_dev_integrated_api.json)

## MiniMax-H3 server mode

Follow the [MiniMax-H3 cookbook](../../../docs/src/content/docs/en/cookbook/diffusion_models/minimax/minimax_h3.md#comfyui-server-mode)
to start `xllm serve`, prepare the text encoder and submit an example workflow.
Use `--model_impl=python` and `--dit_h3_task_type=fl2va` without keyframes.
Both workflows send precomputed conditioning, so the server can run without
a text encoder. Set **xLLM Server** to the server's `--model_id` and base URL,
for example `http://127.0.0.1:8000` without `/v1`.

### Generate from text

1. Use ComfyUI's **Load CLIP** with `type=minimax` and the matching **MiniMax-H3
   video text-encoder** weights. These are the H3 Qwen3-VL-32B encoder weights
   truncated to the first 50 layers, without the final normalization or LM head.
   Select CPU if the ComfyUI host has no supported accelerator.
   Provision RAM for the encoder weights and workspace. You can also encode
   text on another machine and load the conditioning file.
2. Connect it to **xLLM MiniMax-H3 Text Encode** and enter the prompt.
3. Connect that conditioning and **xLLM Server** to **xLLM Generate MiniMax-H3**.
4. Connect `VIDEO` to **Save Video**. **Get Video Components** can extract frames,
   audio and FPS for later processing.

The text node forwards the H3 encoder's `minimax_token_tags` with the embeddings.
It accepts one unscheduled, text-only conditioning.

### Generate from existing conditioning

Put a trusted `conditioning.pt` in `ComfyUI/input/` and use **xLLM MiniMax-H3
Conditioning Loader**. Save these fields in a PyTorch dictionary.

- `prompt`: the original string used by the H3 encoder.
- `prompt_embed`: floating point `[L, 5120]` or `[1, L, 5120]`.
- `prompt_token_tags`: int64 `[L]`, all ones for the current Python T2VA path.

Loading uses `torch.load(..., weights_only=True)` on CPU. Changing file contents
invalidates the loader's cache. This route is useful for comparing a known
conditioning against a direct HTTP request.

### Parameters and results

The initial settings are 1344×768, 124 frames, 24 FPS, 50 steps and seed 42.
Each request produces one video with 32 kHz audio. xLLM aligns the dimensions and
frame count. Inspect the node's `metadata` output for the actual returned values.
Request at least 5 seconds. The server rounds the frame count up to 5 plus
a multiple of 17, and the resulting duration must be at most 15 seconds.

The nodes support text-to-video with audio. Reference media, custom samplers,
negative prompts and CFG controls are outside this workflow.

The HTTP client uses `/v1/video/generation` and base64 MP4 output. It preserves
server errors and never retries a generation automatically. Cancel stops the
client waiting. An already running server generation may continue. The node
keeps its turn on ComfyUI's execution thread while it waits, so queued workflows
can resume once the request finishes or you cancel it.

ComfyUI caches node results. Change the seed to generate a new sample. Clear the
ComfyUI execution cache after changing weights or backend implementation behind
an unchanged endpoint/model ID. Temporary MP4 files remain available to downstream
nodes and cached `VIDEO` objects. Use Save Video for durable output.

### Example API workflows

The [conditioning](workflows/minimax_h3_conditioning_api.json) and
[text-to-video](workflows/minimax_h3_text_to_video_api.json) examples are
ComfyUI **API prompt dictionaries**, for submission in the `prompt` field to
ComfyUI's `/api/prompt` endpoint. They are not UI-exported canvas layouts. Set the
server URL/model ID and, for text input, replace the example `clip_name` with the
actual filename offered by Load CLIP. Build the same node chain in the UI for
interactive use.

## Adding a video model

Keep model inputs and parameter validation together, as in
[`minimax_h3/`](xllm_nodes/minimax_h3/). Define the ComfyUI nodes alongside
[`minimax_h3_nodes.py`](xllm_nodes/minimax_h3_nodes.py) and list them in
[`XLLMExtension.get_node_list`](xllm_nodes/nodes.py). Use the shared `SERVER`
input and pass the model's `inputs` and `parameters` to
[`execution.generate_video`](xllm_nodes/execution.py). It handles interruption
and returns a native `VIDEO` and metadata for a single Base64 MP4 response.
