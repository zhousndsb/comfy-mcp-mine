"""Offline tests: no live ComfyUI needed."""

import pytest

from comfy_mcp.client import ComfyClient, ComfyError
from comfy_mcp.server import _fill, _pick, _video_defaults


def test_fill_replaces_slots_and_drops_comments():
    graph = {
        "_comment": "x",
        "1": {"class_type": "A", "inputs": {"name": "__NAME__", "n": 3}},
        "2": {"class_type": "B", "inputs": {"link": ["1", 0]}},
    }
    out = _fill(graph, {"NAME": "wan.safetensors"})
    assert "_comment" not in out
    assert out["1"]["inputs"]["name"] == "wan.safetensors"
    assert out["1"]["inputs"]["n"] == 3
    assert out["2"]["inputs"]["link"] == ["1", 0]


def test_fill_missing_slot_raises():
    with pytest.raises(ComfyError, match="no value"):
        _fill({"a": "__MISSING__"}, {})


def test_pick_prefers_explicit_and_rejects_unknown():
    models = ["put_x_here", "wan2.1_t2v_1.3B_fp16.safetensors"]
    assert _pick(models, None, "model") == "wan2.1_t2v_1.3B_fp16.safetensors"
    assert _pick(models, "put_x_here", "model") == "put_x_here"
    with pytest.raises(ComfyError, match="not found"):
        _pick(models, "nope.safetensors", "model")


def test_pick_skips_placeholders_and_errors_when_empty():
    assert _pick(["put_a_here", "real.safetensors"], None, "vae") == "real.safetensors"
    with pytest.raises(ComfyError, match="no vae installed"):
        _pick(["put_a_here"], None, "vae")


@pytest.mark.parametrize(
    "requested,expected",
    [(1, 1), (4, 5), (5, 5), (80, 81), (81, 81), (100, 101)],
)
def test_video_defaults_are_4n_plus_1(requested, expected):
    assert _video_defaults(requested) == expected


def test_output_files_resolves_local_path(tmp_path):
    out = tmp_path / "sub"
    out.mkdir()
    (out / "clip.webm").write_bytes(b"x")
    c = ComfyClient("http://127.0.0.1:8188", str(tmp_path))
    entry = {"outputs": {"10": {"gifs": [{"filename": "clip.webm", "subfolder": "sub", "type": "output"}]}}}
    files = c.output_files(entry)
    assert files == [str((out / "clip.webm").resolve())]


def test_output_files_falls_back_to_view_url():
    c = ComfyClient("http://127.0.0.1:8188")
    entry = {"outputs": {"10": {"images": [{"filename": "a.png", "subfolder": "x", "type": "output"}]}}}
    files = c.output_files(entry)
    assert files == ["http://127.0.0.1:8188/view?filename=a.png&subfolder=x&type=output"]
