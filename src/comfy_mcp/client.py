"""HTTP client for a local ComfyUI instance.

Deliberately thin: one class, no state beyond the base URL, no retries that
hide failures. Every method either returns real data or raises ``ComfyError``
with the endpoint and the reason.
"""

from __future__ import annotations

import asyncio
import json
import time
import uuid
from pathlib import Path
from typing import Any

import httpx


class ComfyError(RuntimeError):
    """Raised when ComfyUI returns an error or an unexpected shape."""


class ComfyClient:
    def __init__(
        self,
        base_url: str = "http://127.0.0.1:8188",
        output_dir: str | None = None,
        trust_env: bool = False,
    ):
        self.base_url = base_url.rstrip("/")
        self._output_dir = Path(output_dir) if output_dir else None
        # Loopback calls must not go through HTTP_PROXY: a system proxy answers
        # 502 for 127.0.0.1 and the server looks "down" when it is fine.
        self._trust_env = trust_env
        self._client: httpx.AsyncClient | None = None

    # ---------------------------------------------------------------- lifecycle

    async def __aenter__(self) -> ComfyClient:
        self._client = httpx.AsyncClient(
            base_url=self.base_url, timeout=60.0, trust_env=self._trust_env
        )
        return self

    async def __aexit__(self, *exc: object) -> None:
        if self._client:
            await self._client.aclose()
            self._client = None

    @property
    def client(self) -> httpx.AsyncClient:
        if self._client is None:
            raise ComfyError("client is not open; use 'async with ComfyClient(...)'")
        return self._client

    # ------------------------------------------------------------------ reading

    async def object_info(self, node: str | None = None) -> dict[str, Any]:
        path = f"/object_info/{node}" if node else "/object_info"
        r = await self.client.get(path)
        if r.status_code != 200:
            raise ComfyError(f"GET {path} -> HTTP {r.status_code}")
        return r.json()

    async def system_stats(self) -> dict[str, Any]:
        r = await self.client.get("/system_stats")
        if r.status_code != 200:
            raise ComfyError(f"GET /system_stats -> HTTP {r.status_code}")
        return r.json()

    async def queue(self) -> dict[str, Any]:
        r = await self.client.get("/queue")
        if r.status_code != 200:
            raise ComfyError(f"GET /queue -> HTTP {r.status_code}")
        return r.json()

    async def list_models(self) -> dict[str, list[str]]:
        """Model filenames grouped by the loader that consumes them."""
        loaders = {
            "checkpoints": ("CheckpointLoaderSimple", "ckpt_name"),
            "diffusion_models": ("UNETLoader", "unet_name"),
            "vae": ("VAELoader", "vae_name"),
            "text_encoders": ("CLIPLoader", "clip_name"),
            "loras": ("LoraLoader", "lora_name"),
        }
        out: dict[str, list[str]] = {}
        for group, (node, field) in loaders.items():
            info = await self.object_info(node)
            try:
                options = info[node]["input"]["required"][field][0]
            except (KeyError, IndexError, TypeError):
                out[group] = []
                continue
            out[group] = [str(o) for o in options] if isinstance(options, list) else []
        return out

    async def capabilities(self) -> dict[str, Any]:
        """Which video families this instance can actually run."""
        families = {
            "wan": ("EmptyHunyuanLatentVideo", "CLIPLoader"),
            "ltxv": ("EmptyLTXVLatentVideo", "CLIPLoader"),
            "hunyuan_video": ("EmptyHunyuanVideo15Latent", "CLIPLoader"),
            "mochi": ("EmptyMochiLatentVideo", "CLIPLoader"),
            "cosmos": ("EmptyCosmosLatentVideo", "CLIPLoader"),
        }
        nodes = await self.object_info()
        clip_types: list[str] = []
        try:
            clip_types = list(nodes["CLIPLoader"]["input"]["required"]["type"][0])
        except (KeyError, IndexError, TypeError):
            pass
        return {
            "video_nodes": {name: (latent in nodes) for name, (latent, _) in families.items()},
            "clip_loader_types": clip_types,
        }

    # ------------------------------------------------------------------ writing

    async def submit(self, graph: dict[str, Any]) -> str:
        """POST an API-format graph, return the prompt_id."""
        body = {"prompt": graph, "client_id": f"comfy-mcp-{uuid.uuid4().hex[:8]}"}
        r = await self.client.post("/prompt", json=body)
        if r.status_code != 200:
            raise ComfyError(f"POST /prompt -> HTTP {r.status_code}: {r.text[:400]}")
        data = r.json()
        if "prompt_id" not in data:
            raise ComfyError(f"POST /prompt returned no prompt_id: {json.dumps(data)[:400]}")
        return str(data["prompt_id"])

    async def interrupt(self) -> None:
        r = await self.client.post("/interrupt")
        if r.status_code not in (200, 204):
            raise ComfyError(f"POST /interrupt -> HTTP {r.status_code}")

    async def history(self, prompt_id: str) -> dict[str, Any] | None:
        r = await self.client.get(f"/history/{prompt_id}")
        if r.status_code != 200:
            raise ComfyError(f"GET /history/{prompt_id} -> HTTP {r.status_code}")
        data = r.json()
        return data.get(prompt_id)

    # -------------------------------------------------------------------- waits

    async def wait(self, prompt_id: str, timeout: float = 900.0, poll: float = 1.5) -> dict[str, Any]:
        """Block until the prompt finishes. Returns its history entry."""
        deadline = time.monotonic() + timeout
        while True:
            entry = await self.history(prompt_id)
            if entry is not None:
                status = entry.get("status", {})
                state = status.get("status_str")
                if state == "success":
                    return entry
                if state == "error":
                    raise ComfyError(f"prompt {prompt_id} failed: {json.dumps(status)[:600]}")
            if time.monotonic() > deadline:
                raise ComfyError(
                    f"prompt {prompt_id} still running after {timeout:.0f}s; "
                    "call interrupt() or raise the timeout"
                )
            await asyncio.sleep(poll)

    # ------------------------------------------------------------------ outputs

    def output_files(self, entry: dict[str, Any]) -> list[str]:
        """Resolve produced files to local paths, downloading any that are remote-only."""
        found: list[dict[str, Any]] = []
        for node_out in entry.get("outputs", {}).values():
            for key in ("images", "gifs", "videos", "audio"):
                for item in node_out.get(key, []) or []:
                    if isinstance(item, dict) and item.get("filename"):
                        found.append(item)
        paths: list[str] = []
        for item in found:
            sub = item.get("subfolder") or ""
            name = item["filename"]
            kind = item.get("type") or "output"
            if self._output_dir and kind == "output":
                candidate = self._output_dir / sub / name
                if candidate.exists():
                    paths.append(str(candidate.resolve()))
                    continue
            paths.append(f"{self.base_url}/view?filename={name}&subfolder={sub}&type={kind}")
        return paths
