# comfy-mcp

[![tests](https://github.com/zhousndsb/comfy-mcp/actions/workflows/ci.yml/badge.svg)](https://github.com/zhousndsb/comfy-mcp/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/badge/pypi-coming%20soon-lightgrey)]()
[![Python](https://img.shields.io/badge/python-3.10%2B-blue)]()
[![License](https://img.shields.io/badge/license-MIT-green)]()

**ComfyUI as a Model Context Protocol server.**

Turn a local ComfyUI instance into a set of typed tools that any MCP-capable
agent can call — list models, run a workflow, generate an image or a video,
inspect the queue — without hand-writing JSON graphs or scraping the browser UI.

---

## Why

ComfyUI's HTTP API is powerful but raw: you POST a whole node graph, poll
`/history`, then dig a filename out of a nested `outputs` object. Every agent
integration ends up re-implementing the same 200 lines of glue.

`comfy-mcp` ships that glue once, as a standard protocol server.

| Without | With comfy-mcp |
| --- | --- |
| Agent builds a 10-node JSON graph by hand | `generate_image(prompt="a cat")` |
| Poll `/history/{id}` in a loop | tool blocks until the file exists |
| Parse `outputs[*].gifs[*].filename` | returns an absolute path |
| Model names differ per install | `list_models()` queries the live instance |

## Quick start

Until the first PyPI release lands, install from the repository:

```bash
git clone https://github.com/zhousndsb/comfy-mcp
cd comfy-mcp
pip install .
comfy-mcp --comfy-url http://127.0.0.1:8188
```

Once published, `pip install comfy-mcp` will work the same way.

Register it in your MCP client:

```json
{
  "mcpServers": {
    "comfy": {
      "command": "comfy-mcp",
      "args": ["--comfy-url", "http://127.0.0.1:8188"]
    }
  }
}
```

## Tools

| Tool | What it does |
| --- | --- |
| `list_models` | Every checkpoint / diffusion model / VAE / text encoder / LoRA the instance can see, grouped by folder |
| `list_workflows` | Built-in templates: SDXL text-to-image, Flux text-to-image, Wan 2.1 text-to-video, Wan 2.1 image-to-video |
| `generate_image` | Prompt → PNG path. Picks a compatible checkpoint automatically |
| `generate_video` | Prompt → WebM/MP4 path. Handles frame count, fps and resolution per model |
| `run_workflow` | Raw escape hatch: POST any API-format graph, get the output paths back |
| `queue_status` | Running / pending jobs, plus the current node progress |
| `interrupt` | Cancel the running job |
| `system_info` | ComfyUI version, torch/CUDA versions, VRAM total and free |

Every tool returns structured JSON, never a screenshot or a scraped string.

## Model awareness

The server reads `/object_info` on startup and derives what the instance can
actually do:

- which `CLIPLoader` types are registered (`wan`, `flux`, `sd3`, …)
- whether `EmptyHunyuanLatentVideo` / `EmptyLTXVLatentVideo` / `EmptyMochiLatentVideo`
  exist, and therefore which video families are runnable
- the real model filenames, so a template can be filled with what is on disk
  instead of a hardcoded guess

If a model file is missing, the tool fails with the exact expected filename and
the folder it belongs in — not a generic 500.

## Supported model families

| Family | Image | Video | Notes |
| --- | --- | --- | --- |
| SD 1.5 / SDXL | ✅ | — | any checkpoint in `models/checkpoints` |
| Flux | ✅ | — | needs `flux-ae` VAE + t5/clip encoders |
| Wan 2.1 | — | ✅ | T2V 1.3B and 14B, plus I2V |
| Wan 2.2 | — | ✅ | TI2V-5B |
| LTX-Video | — | ✅ | fast, low VRAM |
| HunyuanVideo | — | ✅ | |
| MiniMax H3 | — | ✅ | video + audio joint generation |

## Design notes

**No model downloads.** This project never fetches weights. It reports what is
missing and where to put it. Model fetching belongs to a different tool.

**No baked-in defaults that lie.** A template declares the node IDs it needs and
the input slots it will fill; the server validates those slots against the live
`/object_info` before submitting, so a ComfyUI upgrade that renames an input
produces a clear error instead of a silently wrong render.

**Bounded polling.** Every job has a timeout and an interrupt path. A hung
ComfyUI process returns a timeout error, not a dead tool call.

**No telemetry.** The server talks to one URL and nothing else.

## Development

```bash
git clone https://github.com/zhousndsb/comfy-mcp
cd comfy-mcp
pip install -e ".[dev]"
pytest
```

Tests run against a recorded `/object_info` fixture, so they do not need a live
ComfyUI instance.

## Status

Early, but verified end to end rather than only unit-tested. The tool surface is
stable; model templates are added as they are tested against real installs.

Verified against:

| | |
|---|---|
| ComfyUI | 0.30.2, Windows portable build |
| Runtime | Python 3.13.11, torch 2.9.1+cu128 |
| GPU | RTX 5060 Laptop, 8 GB — Wan 2.1 T2V 1.3B, 832×480, 81 frames, 20 steps, ~13 min per clip |
| MCP SDK | 1.x (`FastMCP`) and 2.x (`MCPServer`) both work |

Twelve unit tests run with no ComfyUI present. The stdio handshake, tool listing,
`system_info`, `list_models`, `queue_status` and `generate_video` were all driven
over a real MCP transport against the instance above.

If ComfyUI sits behind a proxy, note that `ComfyClient` ignores proxy environment
variables by default. A system-wide `HTTP_PROXY` answers `502` for `127.0.0.1`,
which makes a perfectly healthy server look offline. Pass `trust_env=True` only
when the ComfyUI URL is genuinely remote.

Issues with a workflow JSON and the resulting error are the most useful kind of
report.

## License

MIT
