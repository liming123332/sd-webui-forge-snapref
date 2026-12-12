"""SnapRef adapter files (tensor format anima_ref_kv/1): the two stream LoRAs, the mode embedding and block routing.

Ported from ArcAnima/SnapRef, comfyui_nodes/snapref/__init__.py and adapter_info.py (Apache-2.0).

A SnapRef adapter is not a regular LoRA: its keys are anima_ref_kv.<stream>.<module>.lora_down / lora_up / alpha,
with one LoRA per stream ("ref" while the reference is encoded, "tgt" in every target forward), and the reference
stream LoRA must never be merged into the base model.
"""

from __future__ import annotations

import json
import logging
import os
import struct
import weakref

import torch
from safetensors import safe_open
from safetensors.torch import load_file

from backend.logging import setup_logger

logger = logging.getLogger("SnapRef")
setup_logger(logger)

FORMAT = "anima_ref_kv/1"
BRANCH_PREFIX = "anima_ref_kv.branch."
MAX_HEADER = 100 * 1024 * 1024  # bytes; real adapter headers are well under 1 MB

# Anima-2.9B inserts these blocks into the 28-block base, shifting its original layers. The same positions are the
# repeated entries of BLOCK_MAPPINGS[(28, 40)] in backend/nn/anima.py.
INSERTED_29B = frozenset((2, 5, 8, 11, 14, 17, 21, 24, 27, 30, 33, 36))


def read_meta(path: str) -> dict:
    """The adapter's own metadata (__metadata__["snapref"] or ["anima_ref_kv"], JSON) from the header alone."""
    with open(path, "rb") as handle:
        head = handle.read(8)
        if len(head) != 8:
            raise ValueError("not a safetensors file (no header)")

        (size,) = struct.unpack("<Q", head)
        if size > MAX_HEADER:
            raise ValueError(f"header too large ({size} bytes)")

        raw = handle.read(size)
    if len(raw) != size:
        raise ValueError("header cut short (file incomplete)")

    header = json.loads(raw)
    meta = (header.get("__metadata__") or {}) if isinstance(header, dict) else {}
    out = json.loads(meta.get("snapref") or meta.get("anima_ref_kv") or "{}")
    if not isinstance(out, dict):
        raise ValueError("adapter metadata is not an object")

    return out


def is_adapter(path: str) -> bool:
    try:
        return read_meta(path).get("format") == FORMAT
    except Exception:  # noqa: BLE001 - a file that cannot be read is simply not offered
        return False


def adapter_block_map(indices, model) -> tuple[int, ...]:
    """Model block for every adapter block, in adapter order (the identity for a native layout)."""
    indices = set(indices)
    if not indices:
        raise ValueError("The adapter has no diffusion block weights")

    model_blocks = len(model.blocks)
    if max(indices) + 1 == model_blocks:
        return tuple(range(model_blocks))

    from backend.nn.anima import Anima

    if isinstance(model, Anima) and model_blocks == 40 and indices == set(range(28)):
        return tuple(i for i in range(40) if i not in INSERTED_29B)

    raise ValueError(f"The adapter covers {max(indices) + 1} blocks but the model has {model_blocks}. Only native layouts and the 28-to-40-block Anima-2.9B expansion are supported.")


class Adapter:
    """One adapter file. The LoRA matrices stay on the CPU in bf16; cast() keeps device copies for the current run only."""

    def __init__(self, path: str):
        tensors = load_file(path)
        with safe_open(path, "pt") as handle:
            metadata = handle.metadata() or {}

        self.path = path
        self.meta = json.loads(metadata.get("snapref") or metadata.get("anima_ref_kv") or "{}")
        if self.meta.get("format") != FORMAT:
            raise ValueError(f"{os.path.basename(path)} is not a {FORMAT} adapter (use it in the SnapRef panel, not as a LoRA)")

        self.ref_t = int(self.meta.get("ref_t", 10))
        self.modes = list(self.meta.get("modes", ["cs"]))
        self.mode_embed = tensors.get("anima_ref_kv.mode_embed")

        self.lora = {}  # module name -> stream -> [down, up, scale]
        for key in tensors:
            if not key.endswith(".lora_down"):
                continue
            root = key[: -len("lora_down")]
            _, stream, name = root[:-1].split(".", 2)
            down, up = (self._dequant(tensors, root + part) for part in ("lora_down", "lora_up"))
            alpha = float(tensors[root + "alpha"])
            self.lora.setdefault(name, {})[stream] = [down, up, alpha / down.shape[0]]

        self.block_indices = {int(name.split(".")[1]) for name in self.lora if name.startswith("blocks.")}
        # Mode-gated branches (style mode, mix) exist only in adapters newer than the stable v2a; this port reads cs / char.
        self.has_branches = bool(self.meta.get("branches")) or any(key.startswith(BRANCH_PREFIX) for key in tensors)
        self.hooked = weakref.WeakSet()  # diffusion models carrying our hooks (id() is reused after unload)

        self._cast = {}  # (module, stream, device, dtype) -> (down, up), current sampling run only

    def cast(self, key, weights, x):
        """down / up of one LoRA in x's device and dtype. The stored bf16 CPU matrices are left untouched, so a later
        run in another dtype does not start from a rounded copy."""
        key = (*key, x.device, x.dtype)
        hit = self._cast.get(key)
        if hit is None:
            hit = self._cast[key] = (weights[0].to(x.device, x.dtype), weights[1].to(x.device, x.dtype))

        return hit

    def release(self) -> None:
        """End of a sampling run: drop the device copies of the LoRA weights."""
        self._cast.clear()

    def device_bytes(self, itemsize: int) -> int:
        """VRAM of the LoRA matrices once cast to the model's computation dtype."""
        return sum((down.numel() + up.numel()) * itemsize for streams in self.lora.values() for down, up, _ in streams.values())

    def check_mode(self, mode: str, label: str) -> None:
        """cs / char: never an error. Any other mode needs a style branch, which this port does not run."""
        if mode in ("cs", "char"):
            return
        raise ValueError(f"SnapRef: mode '{mode}' is not supported here (adapter '{label}' lists: {', '.join(self.modes)}). Use cs or char.")

    @staticmethod
    def _dequant(tensors, key):
        """bf16 matrix; FP8 files (deploy/quantize_adapter_fp8.py) carry a per-row float32 <key>_scale."""
        weight = tensors[key]
        if key + "_scale" in tensors:
            weight = weight.float() * tensors[key + "_scale"]

        return weight.to(torch.bfloat16)


_adapters: dict[tuple, Adapter] = {}


def load_adapter(path: str) -> Adapter:
    """The adapter of this file, re-read when the file changes on disk. One object per file, so hooks can tell
    adapters apart by identity."""
    stat = os.stat(path)
    key = (path, stat.st_mtime_ns, stat.st_size)
    adapter = _adapters.get(key)
    if adapter is None:
        for old in [k for k in _adapters if k[0] == path]:
            del _adapters[old]

        adapter = _adapters[key] = Adapter(path)

    return adapter
