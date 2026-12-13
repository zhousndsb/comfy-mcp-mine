"""MCP server exposing a local ComfyUI instance as typed tools."""

from __future__ import annotations

import argparse
import json
import os
import sys
from importlib import resources
from typing import Any

try:  # mcp 1.x
    from mcp.server.fastmcp import FastMCP as _Server
except ImportError:  # mcp >= 2.0 renamed FastMCP to MCPServer
    from mcp.server.mcpserver import MCPServer as _Server

from .client import ComfyClient, ComfyError

DEFAULT_NEGATIVE = (
    "low quality, worst quality, blurry, jpeg artifacts, watermark, text, "
    "deformed, extra limbs, bad anatomy, static frame"
)

mcp = _Server("comfy")

# Filled in main(); tools read from here.
_settings: dict[str, Any] = {"url": "http://127.0.0.1:8188", "output_dir": None}


def _client() -> ComfyClient:
    return ComfyClient(_settings["url"], _settings["output_dir"])


# --------------------------------------------------------------------- helpers


def _load_template(name: str) -> dict[str, Any]:
    pkg = resources.files("comfy_mcp") / "workflows" / f"{name}.json"
    return json.loads(pkg.read_text(encoding="utf-8"))


def _fill(node: Any, values: dict[str, Any]) -> Any:
    if isinstance(node, dict):
        return {k: _fill(v, values) for k, v in node.items() if k != "_comment"}
    if isinstance(node, list):
        return [_fill(v, values) for v in node]
    if isinstance(node, str) and node.startswith("__") and node.endswith("__"):
        slot = node[2:-2]
        if slot not in values:
            raise ComfyError(f"template slot {node} has no value")
        return values[slot]
    return node


def _pick(
    candidates: list[str],
    prefer: str | None,
    kind: str,
    patterns: tuple[str, ...] = (),
) -> str:
    """Choose one file. `patterns` are substring hints, tried in order.

    Without them the first installed file wins, which is wrong whenever a
    ComfyUI install holds models from several families — a Wan graph handed
    MiniMax's text encoder fails deep inside CLIPLoader with a bare TypeError.
    """
    if prefer:
        if prefer in candidates:
            return prefer
        raise ComfyError(f"{kind} '{prefer}' not found. Available: {candidates}")

    pool = [c for c in candidates if "put_" not in c]
    for pat in patterns:
        for c in pool:
            if pat in c.lower():
                return c
    if pool:
        return pool[0]
    raise ComfyError(f"no {kind} installed on this ComfyUI instance")


def _video_defaults(length_frames: int) -> int:
    """Wan expects length = 4n + 1."""
    return max(1, (length_frames // 4) * 4 + 1)


# ---------------------------------------------------------------------- tools


@mcp.tool()
async def system_info() -> dict[str, Any]:
    """ComfyUI version, torch/CUDA versions, VRAM totals, and which video families are runnable."""
    async with _client() as c:
        stats = await c.system_stats()
        caps = await c.capabilities()
    device = (stats.get("devices") or [{}])[0]
    return {
        "comfyui_version": stats.get("system", {}).get("comfyui_version"),
        "python": stats.get("system", {}).get("python_version"),
        "torch": stats.get("system", {}).get("pytorch_version"),
        "device": device.get("name"),
        "vram_total_mb": round(device.get("vram_total", 0) / 1_048_576),
        "vram_free_mb": round(device.get("vram_free", 0) / 1_048_576),
        **caps,
    }


@mcp.tool()
async def list_models() -> dict[str, list[str]]:
    """Every model file the instance can see, grouped by loader folder."""
    async with _client() as c:
        return await c.list_models()


@mcp.tool()
async def list_workflows() -> dict[str, str]:
    """Built-in workflow templates and what each one needs."""
    return {
        "sdxl_t2i": "SDXL/SD1.5 text-to-image. Needs a checkpoint in models/checkpoints.",
        "wan_t2v": "Wan 2.1 text-to-video. Needs a Wan UNET, umt5 text encoder and wan_2.1 VAE.",
    }


@mcp.tool()
async def generate_image(
    prompt: str,
    negative: str = DEFAULT_NEGATIVE,
    width: int = 1024,
    height: int = 1024,
    steps: int = 25,
    cfg: float = 7.0,
    seed: int = -1,
    checkpoint: str | None = None,
    timeout_seconds: float = 600.0,
) -> dict[str, Any]:
    """Render one image and return its local path.

    Locks a checkpoint from models/checkpoints; pass `checkpoint` to choose one.
    `seed=-1` picks a random seed and reports it back so the image is reproducible.
    """
    import random

    if seed < 0:
        seed = random.randint(0, 2**32 - 1)

    async with _client() as c:
        models = await c.list_models()
        ckpt = _pick(models["checkpoints"], checkpoint, "checkpoint", ("sdxl", "xl"))
        # Only SDXL is trained at 1024². A 1.5 checkpoint rendered there comes out
        # with duplicated anatomy, so fall back to 512² when the caller left the
        # default size untouched.
        if (width, height) == (1024, 1024) and not any(
            t in ckpt.lower() for t in ("xl", "sdxl")
        ):
            width = height = 512
        graph = _load_template("sdxl_t2i")
        graph = _fill(
            graph,
            {
                "CKPT": ckpt,
                "POS": prompt,
                "NEG": negative,
                "W": width,
                "H": height,
                "SEED": seed,
                "STEPS": steps,
                "CFG": cfg,
                "PREFIX": "comfy_mcp/image",
            },
        )
        prompt_id = await c.submit(graph)
        entry = await c.wait(prompt_id, timeout=timeout_seconds)
        files = c.output_files(entry)

    return {"prompt_id": prompt_id, "seed": seed, "checkpoint": ckpt, "files": files}


@mcp.tool()
async def generate_video(
    prompt: str,
    negative: str = DEFAULT_NEGATIVE,
    width: int = 832,
    height: int = 480,
    seconds: float = 5.0,
    fps: int = 16,
    steps: int = 20,
    cfg: float = 6.0,
    shift: float = 8.0,
    seed: int = -1,
    unet: str | None = None,
    clip: str | None = None,
    vae: str | None = None,
    timeout_seconds: float = 1800.0,
) -> dict[str, Any]:
    """Generate a Wan 2.1 text-to-video clip and return its local path.

    Frame count is derived from `seconds * fps` and rounded to Wan's 4n+1
    requirement. Model files are picked from what is installed unless named.
    """
    import random

    if seed < 0:
        seed = random.randint(0, 2**32 - 1)

    frames = _video_defaults(int(round(seconds * fps)))

    async with _client() as c:
        models = await c.list_models()
        unet_name = _pick(
            models["diffusion_models"], unet, "diffusion model", ("wan2.1", "wan2.2", "wan")
        )
        clip_name = _pick(models["text_encoders"], clip, "text encoder", ("umt5",))
        vae_name = _pick(models["vae"], vae, "VAE", ("wan_2.1", "wan2.1", "wan"))
        graph = _load_template("wan_t2v")
        graph = _fill(
            graph,
            {
                "UNET": unet_name,
                "CLIP": clip_name,
                "VAE": vae_name,
                "POS": prompt,
                "NEG": negative,
                "W": width,
                "H": height,
                "LEN": frames,
                "SEED": seed,
                "STEPS": steps,
                "CFG": cfg,
                "SHIFT": shift,
                "FPS": fps,
                "PREFIX": "comfy_mcp/video",
            },
        )
        prompt_id = await c.submit(graph)
        entry = await c.wait(prompt_id, timeout=timeout_seconds)
        files = c.output_files(entry)

    return {
        "prompt_id": prompt_id,
        "seed": seed,
        "frames": frames,
        "fps": fps,
        "duration_seconds": round(frames / fps, 2),
        "models": {"unet": unet_name, "clip": clip_name, "vae": vae_name},
        "files": files,
    }


@mcp.tool()
async def run_workflow(graph: dict[str, Any], timeout_seconds: float = 1800.0) -> dict[str, Any]:
    """Submit any API-format ComfyUI graph verbatim and return the produced files.

    Escape hatch for workflows this server has no template for. The graph is
    validated by ComfyUI itself; a rejected graph returns ComfyUI's error text.
    """
    async with _client() as c:
        prompt_id = await c.submit(graph)
        entry = await c.wait(prompt_id, timeout=timeout_seconds)
        return {"prompt_id": prompt_id, "files": c.output_files(entry)}


@mcp.tool()
async def queue_status() -> dict[str, Any]:
    """What is running and what is waiting, including the current node progress."""
    async with _client() as c:
        q = await c.queue()
    running = q.get("queue_running") or []
    pending = q.get("queue_pending") or []
    return {"running": len(running), "pending": len(pending), "raw": {"running": running[:5], "pending": pending[:5]}}


@mcp.tool()
async def interrupt() -> dict[str, str]:
    """Cancel the currently running job."""
    async with _client() as c:
        await c.interrupt()
    return {"status": "interrupted"}


# ----------------------------------------------------------------------- entry


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="comfy-mcp", description=__doc__)
    parser.add_argument(
        "--comfy-url",
        default=os.environ.get("COMFY_URL", "http://127.0.0.1:8188"),
        help="Base URL of the ComfyUI instance (env: COMFY_URL)",
    )
    parser.add_argument(
        "--output-dir",
        default=os.environ.get("COMFY_OUTPUT_DIR"),
        help="ComfyUI's output folder, so returned files are local paths (env: COMFY_OUTPUT_DIR)",
    )
    args = parser.parse_args(argv)

    _settings["url"] = args.comfy_url
    _settings["output_dir"] = args.output_dir

    try:
        mcp.run()
    except KeyboardInterrupt:
        sys.exit(0)


if __name__ == "__main__":
    main()
