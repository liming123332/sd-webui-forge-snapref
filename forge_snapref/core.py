"""SnapRef on Forge Neo: the stream LoRAs, the reference K/V cache and the model handed to the sampler.

Ported from ArcAnima/SnapRef, comfyui_nodes/snapref/__init__.py (Apache-2.0).

The reference runs once per sampling run through its own stream (sigma 0, its own LoRA, RoPE frame t = ref_t, centred
on the target) and every block's self-attention K/V are kept. Each target forward then prepends those K/V in
self-attention, with the target LoRA, inside Forge's own blocks, so any sampler / scheduler works. The target LoRA is
on in every target forward. By default only the positive (cond) branch reads the reference.

What differs from the ComfyUI node, because of Forge's sampling loop (backend/sampling/sampling_function.py):
* The node wraps the diffusion-model call. Here a conditioning modifier hands the sampler a ReferencedModel whose
  apply_model sets the per-call state around KModel.apply_model. Modifiers are a list, so nothing is overwritten, and
  the tiled-diffusion wrappers (which call the model function they were given, once per tile) stay nested.
* The reference K/V are keyed by the size of the whole latent, which the modifier sees, not of a tile.
* Which batch rows read the reference comes from transformer_options["cond_indices" / "uncond_indices"].
"""

from __future__ import annotations

import hashlib
import logging
import math
import uuid

import torch
import torch.nn.functional as F

from backend.logging import setup_logger
from forge_snapref.adapter import Adapter, adapter_block_map
from forge_snapref.attention import _rows_attention, _weighted_attention

logger = logging.getLogger("SnapRef")
setup_logger(logger)

NO_REF_KEY = "snapref_off"  # transformer_options flag: run this call without the reference

_STATE = {"adapter": None, "stream": None}  # read by the LoRA hooks, which do not see transformer_options
_IDLE = {"adapter": None, "stream": None}
_WARNED = set()


def _warn_once(key: str, message: str) -> None:
    if key not in _WARNED:
        _WARNED.add(key)
        logger.warning(message)


def install(dm, adapter: Adapter) -> None:
    """Forward hooks on the targeted Linears (the LoRA delta of the active stream) and the self-attention record /
    prepend patch. Both are no-ops while no stream is active."""
    block_map = adapter_block_map(adapter.block_indices, dm)  # raises on a block-count mismatch
    if dm in adapter.hooked:
        return

    # Resolve every module first: a failed install must not be remembered as successful.
    targets = []
    for name, streams in adapter.lora.items():
        if name.startswith("blocks."):
            _, index, suffix = name.split(".", 2)
            name = f"blocks.{block_map[int(index)]}.{suffix}"

        targets.append((dm.get_submodule(name), streams))

    for index, (module, streams) in enumerate(targets):

        def hook(mod, args, out, _streams=streams, _me=adapter, _index=index):
            if _STATE["adapter"] is not _me or not args:
                return out
            weights = _streams.get(_STATE["stream"])
            if weights is None:
                return out

            x = args[0]
            down, up = _me.cast((_index, _STATE["stream"]), weights, x)
            return out + F.linear(F.linear(x, down), up) * weights[2]

        module.register_forward_hook(hook)

    for index, block in enumerate(dm.blocks):
        attn = block.self_attn
        if getattr(attn, "_snapref_state", "missing") != "missing":
            continue

        attn._snapref_state = None
        original = attn.forward

        def forward(x, context=None, rope_emb=None, transformer_options=None, _attn=attn, _i=index, _orig=original):
            state = _attn._snapref_state
            if state is None:
                return _orig(x, context, rope_emb=rope_emb, transformer_options=transformer_options)

            transformer_options = transformer_options or {}
            q, k, v = _attn.compute_qkv(x, context, rope_emb=rope_emb)
            if "record" in state:
                state["record"][_i] = (k, v)
            else:
                kv_ref, sizes, biases = state["cache"][_i], state["sizes"], state["biases"]
                if state.get("rows") is not None:  # mixed batch: only the rows in state["rows"] read the reference
                    out = _rows_attention(q, k, v, kv_ref, sizes, biases, state["rows"], state.get("row_biases"))
                elif any(b != 0.0 for b in biases):
                    out = _weighted_attention(q, k, v, kv_ref, sizes, biases)
                else:
                    k_r, v_r = kv_ref
                    k = torch.cat([k_r.expand(k.shape[0], *k_r.shape[1:]).to(k.dtype), k], dim=1)
                    v = torch.cat([v_r.expand(v.shape[0], *v_r.shape[1:]).to(v.dtype), v], dim=1)
                    return _attn.compute_attention(q, k, v, transformer_options=transformer_options)

                return _attn.output_dropout(_attn.output_proj(out))

            return _attn.compute_attention(q, k, v, transformer_options=transformer_options)

        attn.forward = forward

    adapter.hooked.add(dm)


def _set_attn_state(dm, state) -> None:
    for block in dm.blocks:
        block.self_attn._snapref_state = state


def _model_token(dm) -> str:
    """Cache key of this model object (id() is reused after unload)."""
    token = getattr(dm, "_snapref_token", None)
    if token is None:
        token = dm._snapref_token = uuid.uuid4().hex

    return token


def _rope(pe, t, h, w):
    """VideoRopePosition3DEmb for explicit per-token positions (train/anima_env.rope_from_positions)."""

    def rot(pos, freqs):
        angle = torch.outer(pos.float(), freqs)
        return torch.stack([angle.cos(), -angle.sin(), angle.sin(), angle.cos()], dim=-1)

    dev = t.device
    emb = torch.cat(
        [
            rot(t, 1.0 / ((10000.0 * pe.t_ntk_factor) ** pe.dim_temporal_range.to(dev))),
            rot(h, 1.0 / ((10000.0 * pe.h_ntk_factor) ** pe.dim_spatial_range.to(dev))),
            rot(w, 1.0 / ((10000.0 * pe.w_ntk_factor) ** pe.dim_spatial_range.to(dev))),
        ],
        dim=-2,
    )
    return emb.reshape(*emb.shape[:-1], 2, 2).float()


@torch.no_grad()
def encode_reference(adapter: Adapter, dm, ref, context, target_hw, mode: str) -> list:
    """Per-block (k, v) of the reference stream. ref [B, 16, 1, h, w] model-space latent, context [B, L, 1024] the
    reference's text, target_hw (H, W) of the target latent. Returns [(k, v)] per block, each [B, N_ref, heads, dim]."""
    x_emb, _, _ = dm.prepare_embedded_sequence(ref, padding_mask=None)
    _, _, hp, wp, _ = x_emb.shape
    h0 = round((target_hw[0] // 2) / 2 - hp / 2)
    w0 = round((target_hw[1] // 2) / 2 - wp / 2)
    hh, ww = torch.meshgrid(torch.arange(hp, device=ref.device) + h0, torch.arange(wp, device=ref.device) + w0, indexing="ij")
    rope = _rope(dm.pos_embedder, torch.full_like(hh, adapter.ref_t).flatten(), hh.flatten(), ww.flatten())

    t_emb, adaln = dm.t_embedder[1](dm.t_embedder[0](torch.zeros(ref.shape[0], 1, device=ref.device)).to(x_emb.dtype))
    t_emb = dm.t_embedding_norm(t_emb)
    if adapter.mode_embed is not None and mode in adapter.modes:  # reference mode (character & style / character only)
        t_emb = t_emb + adapter.mode_embed[adapter.modes.index(mode)].to(t_emb)[None, None, :]

    record = [None] * len(dm.blocks)
    _set_attn_state(dm, {"record": record})
    _STATE.update(adapter=adapter, stream="ref")
    try:
        # as Forge's own Anima.forward: fp32 residual stream under fp16 compute (fp16 overflows -> NaN K/V -> black image)
        x = x_emb.float() if x_emb.dtype == torch.float16 else x_emb
        for block in dm.blocks:
            x = block(x, t_emb, context, rope_emb_L_1_1_D=rope.unsqueeze(1).unsqueeze(0), adaln_lora_B_T_3D=adaln, extra_per_block_pos_emb=None, transformer_options={})
    finally:
        _set_attn_state(dm, None)
        _STATE.update(_IDLE)

    return record


def _concat_kv(records: list) -> list:
    if len(records) == 1:
        return records[0]

    out = []
    for i in range(len(records[0])):
        out.append((torch.cat([r[i][0] for r in records], dim=1), torch.cat([r[i][1] for r in records], dim=1)))
        for r in records:  # free each block's parts once joined: peak is one block over the K/V, not twice the K/V
            r[i] = None

    return out


def _move_kv(entry, device):
    kv, sizes = entry
    if kv[0][0].device == device:
        return entry

    return [(k.to(device), v.to(device)) for k, v in kv], sizes


def _ref_digest(ref_latents: list, ref_cond, mode: str) -> str:
    """Content key of a reference set: same pictures + caption + mode -> same K/V."""
    h = hashlib.sha256(mode.encode())
    for lat in ref_latents:
        t = lat.detach().float().cpu().contiguous()
        h.update(str(tuple(t.shape)).encode())
        h.update(t.numpy().tobytes())

    cross = ref_cond.detach().float().cpu().contiguous()
    h.update(str(tuple(cross.shape)).encode())
    h.update(cross.numpy().tobytes())

    return h.hexdigest()


class ReferenceSet:
    """One configured reference (pictures, caption, mode, weights) and its per-target-size K/V caches."""

    def __init__(self, adapter: Adapter, ref_latents: list, ref_cond, mode: str, in_uncond: bool, weights=None, uncond_bias=None):
        self.adapter = adapter
        self.ref_latents = list(ref_latents)
        self.ref_cond = ref_cond
        self.mode = mode
        self.in_uncond = in_uncond
        self.biases = [math.log(w) for w in (weights or [1.0] * len(self.ref_latents))]  # weight 0 = dropped by the caller
        self.uncond_bias = uncond_bias  # Fidelity < 1: the negative branch reads the reference with this extra log bias
        self.digest = _ref_digest(self.ref_latents, ref_cond, mode)
        self.cache = {}  # (digest, model, target HxW, dtype, device) -> ([(k, v)] per block, sizes), most recently used last

    def ensure(self, dm, target_hw, dtype, device):
        """The reference K/V for this model, target size, dtype and device; encoded on first use. At most two target
        sizes stay cached (a hires pass uses two); only the one in use stays on the GPU (~0.9 GB per 1 MP in bf16)."""
        key = (self.digest, _model_token(dm), tuple(target_hw), dtype, device)
        store = self.cache
        for other in [k for k in store if k != key]:
            if other[1] != key[1]:  # a replaced model: its K/V are never read again
                del store[other]
            else:
                store[other] = _move_kv(store[other], torch.device("cpu"))

        if key in store:
            store[key] = _move_kv(store.pop(key), device)
        else:
            context = self.ref_cond.to(device, dtype)
            records = [encode_reference(self.adapter, dm, lat.to(device, dtype), context, target_hw, self.mode) for lat in self.ref_latents]
            sizes = [r[0][0].shape[1] for r in records]
            store[key] = (_concat_kv(records), sizes)
            while len(store) > 2:
                del store[next(iter(store))]

            logger.info(f"Reference encoded: {', '.join(str(n) for n in sizes)} tokens, {len(self.ref_latents)} picture(s), mode {self.mode}, target {target_hw[0]}x{target_hw[1]}")

        return store[key]

    def release(self) -> None:
        """End of a sampling run: park the reference K/V on the CPU and drop the device copies of the LoRA weights, so
        no VRAM outside Forge's model management stays held during VAE decode or in runs without SnapRef."""
        self.adapter.release()
        cpu = torch.device("cpu")
        for key in self.cache:
            self.cache[key] = _move_kv(self.cache[key], cpu)

    def attention_state(self, entry, options: dict, batch: int):
        """Per-call state of the self-attention patch: None when this call reads no reference."""
        if options.get(NO_REF_KEY):
            return None

        cache, sizes = entry
        cond_rows = list(options.get("cond_indices") or [])
        uncond_rows = list(options.get("uncond_indices") or [])
        if not cond_rows and not uncond_rows:  # no row lists: derive them from cond_or_uncond
            flags = options.get("cond_or_uncond") or [0]
            n = batch // max(1, len(flags))
            cond_rows = [r for i, flag in enumerate(flags) if flag == 0 for r in range(i * n, (i + 1) * n)]
            uncond_rows = [r for i, flag in enumerate(flags) if flag != 0 for r in range(i * n, (i + 1) * n)]

        if self.uncond_bias is not None:  # Fidelity: every row reads the reference, the uncond rows weaker (one call)
            row_biases = [0.0 if r in cond_rows else self.uncond_bias for r in range(batch)]
            return {"cache": cache, "sizes": sizes, "biases": self.biases, "rows": list(range(batch)), "row_biases": row_biases}

        rows = sorted(r for r in cond_rows + uncond_rows if r < batch) if self.in_uncond else sorted(r for r in cond_rows if r < batch)
        if not rows:
            return None
        if len(rows) == batch:  # every row reads it
            return {"cache": cache, "sizes": sizes, "biases": self.biases}

        return {"cache": cache, "sizes": sizes, "biases": self.biases, "rows": rows}

    def reserved_bytes(self, dm, dtype) -> int:
        """VRAM outside Forge's model management to reserve during sampling: the reference K/V and the LoRA matrices."""
        itemsize = torch.empty((), dtype=dtype).element_size()
        tokens = sum(lat.shape[-2] // dm.patch_spatial * (lat.shape[-1] // dm.patch_spatial) for lat in self.ref_latents)

        return tokens * dm.blocks[0].x_dim * 2 * itemsize * len(dm.blocks) + self.adapter.device_bytes(itemsize)


class ReferencedModel:
    """KModel stand-in handed to the sampler: apply_model runs with the target LoRA and, for the batch rows that read
    it, the reference K/V. Everything else is the wrapped model."""

    def __init__(self, model, refs: ReferenceSet, entry):
        self.model = model
        self.refs = refs
        self.entry = entry

    def memory_required(self, input_shape) -> float:
        return self.model.memory_required(input_shape)

    def apply_model(self, x, t, *args, **kwargs):
        dm = self.model.diffusion_model
        state = self.refs.attention_state(self.entry, kwargs.get("transformer_options") or {}, x.shape[0])
        _STATE.update(adapter=self.refs.adapter, stream="tgt")
        _set_attn_state(dm, state)
        try:
            return self.model.apply_model(x, t, *args, **kwargs)
        finally:
            _set_attn_state(dm, None)
            _STATE.update(_IDLE)

    def __getattr__(self, name):
        return getattr(self.model, name)


def make_modifier(refs: ReferenceSet):
    """The conditioning modifier that swaps the model for a ReferencedModel. It runs once per denoising step, before
    cond / uncond are batched, so x is the whole latent: the reference is centred on the whole image even when a
    tiled-diffusion wrapper splits the actual model calls afterwards. Only a model carrying the hooks (install) is
    swapped; any other model the sampler may hand over runs as it is."""

    def modifier(model, x, timestep, uncond, cond, cond_scale, model_options, seed):
        rest = (x, timestep, uncond, cond, cond_scale, model_options, seed)
        dm = getattr(model, "diffusion_model", None)
        if dm is None or dm not in refs.adapter.hooked or not isinstance(x, torch.Tensor) or x.ndim < 3:
            return (model, *rest)  # not the model the script installed the hooks on: nothing to run there
        if x.ndim >= 5 and x.shape[-3] != 1:  # several frames: the reference sits on a single RoPE frame
            _warn_once("frames", "SnapRef skipped: a latent with several frames is not supported, only still pictures.")
            return (model, *rest)

        entry = refs.ensure(dm, x.shape[-2:], getattr(model, "computation_dtype", x.dtype), x.device)

        return (ReferencedModel(model, refs, entry), *rest)

    return modifier


_FLOAT64 = {}  # device type -> float64 arithmetic works there


def _correction_dtype(t) -> torch.dtype:
    """float64 where the device computes in it (NVIDIA CUDA), float32 elsewhere: a backend can hold float64 tensors
    and still have no arithmetic for them (ZLUDA, XPU), so that is probed once per device type."""
    kind = t.device.type
    if kind not in _FLOAT64:
        try:
            probe = torch.ones(8, device=t.device, dtype=torch.float64)
            float((probe * 2.0 + 1.0).sum().item())
            _FLOAT64[kind] = True
        except (RuntimeError, NotImplementedError, TypeError):
            _FLOAT64[kind] = False

    return torch.float64 if _FLOAT64[kind] else torch.float32


def _correct(guided, pos, correction, rescale_phi=0.5):
    """APG (drop the update's component parallel to the cond prediction) or CFG rescale, in x0 space."""
    dims = tuple(range(1, pos.ndim))
    if correction == "apg":
        cdt = _correction_dtype(pos)
        update = (guided - pos).to(cdt)
        unit = F.normalize(pos.to(cdt).flatten(1), dim=1).view_as(pos)
        return pos + (update - (update * unit).sum(dim=dims, keepdim=True) * unit).to(pos.dtype)

    if correction == "rescale":
        ratio = pos.std(dim=dims, keepdim=True) / guided.std(dim=dims, keepdim=True)
        return rescale_phi * guided * ratio + (1 - rescale_phi) * guided

    return guided


def make_ref_guidance(ref_guidance: float, correction: str, ref_end: float):
    """Post-CFG: guided = base + rg * (uncond_ref - base) + cfg * (cond_ref - uncond_ref), base = the branch without
    the reference (one extra model call per step, until ref_end). The sampler's CFG already gives
    uncond_ref + cfg * (cond_ref - uncond_ref), so add (rg - 1) * (uncond_ref - base). Without CFG (scale 1) there
    is no uncond branch and the positive one stands in: guided + (rg - 1) * (cond_ref - cond_base)."""

    def post_cfg(args):
        guided, pos = args["denoised"], args["cond_denoised"]
        predictor = getattr(args["model"], "predictor", None)
        sigma = float(args["sigma"].flatten()[0])
        if ref_end >= 1.0 or predictor is None or sigma >= predictor.percent_to_sigma(ref_end) - 1e-5:
            from backend.sampling.sampling_function import calc_cond_uncond_batch

            options = dict(args["model_options"])
            options["transformer_options"] = {**options.get("transformer_options", {}), NO_REF_KEY: True}
            if "model_function_wrapper" in options:
                _warn_once("wrapper", "SnapRef: ref_guidance runs one extra model call per step, which forecasting wrappers (Spectrum) do not expect. Turn ref_guidance off with Spectrum.")

            if args["uncond"] is not None and not math.isclose(float(args["cond_scale"]), 1.0):
                _, base = calc_cond_uncond_batch(args["model"], [], args["uncond"], args["input"], args["sigma"], options)
                guided = guided + (ref_guidance - 1.0) * (args["uncond_denoised"] - base)
            else:
                base, _ = calc_cond_uncond_batch(args["model"], args["cond"], None, args["input"], args["sigma"], options)
                guided = guided + (ref_guidance - 1.0) * (pos - base)

        return _correct(guided, pos, correction)

    return post_cfg
