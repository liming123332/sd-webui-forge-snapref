"""Tests of the SnapRef port; run_tests.py runs them with the WebUI's own Python.

A toy Anima (Forge's backend/nn/anima.py: 3 blocks, 64 channels, weights initialised by hand) stands in for the real
model, inside a real KModel / UnetPatcher and driven through Forge's own sampling_function. Expected values come from
float64 softmax or from a second copy of the toy model with the LoRA weights merged and the reference K/V prepended
by hand, so nothing is checked against the port itself.
"""

import contextlib
import inspect
import json
import logging
import math
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import gradio as gr
import numpy as np
import torch
from PIL import Image
from safetensors.torch import save_file

import forge_snapref
from backend import attention as forge_attention
from backend import memory_management
from backend.args import dynamic_args
from backend.modules.k_model import KModel
from backend.modules.k_prediction import PredictionDiscreteFlow
from backend.nn import anima
from backend.nn.anima import BLOCK_MAPPINGS
from backend.operations import ForgeOperations, using_forge_operations
from backend.patcher.unet import UnetPatcher
from backend.sampling.sampling_function import sampling_function
from forge_snapref import attention, core, images
from forge_snapref.adapter import (
    FORMAT,
    INSERTED_29B,
    Adapter,
    adapter_block_map,
    is_adapter,
    load_adapter,
    read_meta,
)
from forge_snapref.core import NO_REF_KEY
from modules import script_loading, scripts, shared

EXTENSION_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(forge_snapref.__file__)))  # the package's folder is one level down
SCRIPT = os.path.join(EXTENSION_ROOT, "scripts", "snapref.py")

CHANNELS, HEADS, CONTEXT, BLOCKS, RANK = 64, 4, 64, 3, 4
LORA_MODULES = ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.output_proj", "mlp.layer1", "mlp.layer2", "cross_attn.q_proj")
CPU = torch.device("cpu")
CUDA = torch.device("cuda") if torch.cuda.is_available() else None
MACHINE_ATTENTION = anima.attention_function  # the attention backend the WebUI starts with on this machine


def setUpModule():
    anima.attention_function = forge_attention.attention_pytorch  # bound by name when anima is imported; defined for every head dimension
    memory_management.logger.setLevel(logging.WARNING)  # KModel logs its configuration at every construction


def tearDownModule():
    anima.attention_function = MACHINE_ATTENTION
    memory_management.logger.setLevel(logging.INFO)


@contextlib.contextmanager
def unbatched_cond_uncond():
    """The positive and the negative branch in separate model calls, as with the option 'Batch Cond/Uncond' off."""
    before = shared.opts.data["batch_cond_uncond"]
    shared.opts.data["batch_cond_uncond"] = False
    try:
        yield
    finally:
        shared.opts.data["batch_cond_uncond"] = before


def build(device=CPU, dtype=torch.float32, manual_cast=False, blocks=BLOCKS, channels=CHANNELS, heads=HEADS, init=True, seed=0):
    """A toy Anima. Forge's operations never initialise weights (a checkpoint overwrites them), so a model that is
    used for its values is initialised by hand; init=False only builds the structure."""
    torch.manual_seed(seed)
    with using_forge_operations(operations=ForgeOperations, device=device, dtype=dtype, manual_cast_enabled=manual_cast):
        model = anima.Anima(in_channels=16, out_channels=16, patch_spatial=2, patch_temporal=1, model_channels=channels, crossattn_emb_channels=CONTEXT, num_blocks=blocks, num_heads=heads)

    if init:
        for module in model.modules():
            if isinstance(module, torch.nn.Linear):
                torch.nn.Linear.reset_parameters(module)
            elif isinstance(module, torch.nn.RMSNorm):
                torch.nn.RMSNorm.reset_parameters(module)

    return model.eval().requires_grad_(False)


def write_adapter(path, model, modules=LORA_MODULES, streams=("ref", "tgt"), rank=RANK, alpha=1.5, modes=("cs", "char"), meta=None, fp8=False, seed=11):
    """A synthetic anima_ref_kv/1 file with a LoRA on every listed module of every block of model (the shapes are read
    from it). Returns {module: {stream: (down, up, alpha / rank)}} of the values that were written."""
    generator = torch.Generator().manual_seed(seed)
    tensors, written = {}, {}
    for index in range(len(model.blocks)):
        for name in modules:
            module = model.get_submodule(f"blocks.{index}.{name}")
            written[f"blocks.{index}.{name}"] = {}
            for stream in streams:
                down = torch.randn(rank, module.in_features, generator=generator) * 0.2 / math.sqrt(module.in_features)
                up = torch.randn(module.out_features, rank, generator=generator) * 0.2 / math.sqrt(rank)
                written[f"blocks.{index}.{name}"][stream] = (down, up, alpha / rank)

                tensors[f"anima_ref_kv.{stream}.blocks.{index}.{name}.alpha"] = torch.tensor(alpha)
                for part, weight in (("lora_down", down), ("lora_up", up)):
                    key = f"anima_ref_kv.{stream}.blocks.{index}.{name}.{part}"
                    if fp8:  # deploy/quantize_adapter_fp8.py: per-row float32 scales
                        scale = weight.abs().amax(dim=1, keepdim=True) / 448.0 + 1e-12
                        tensors[key] = (weight / scale).to(torch.float8_e4m3fn)
                        tensors[key + "_scale"] = scale
                    else:
                        tensors[key] = weight.to(torch.bfloat16)

    if modes:
        tensors["anima_ref_kv.mode_embed"] = torch.randn(len(modes), model.blocks[0].x_dim, generator=generator)

    info = {"format": FORMAT, "ref_t": 10, "modes": list(modes), "step": 4321, **(meta or {})}
    save_file(tensors, path, metadata={"snapref": json.dumps(info)})
    return written


def merged(model, adapter, stream):
    """model with the LoRA of this stream added to its weights."""
    with torch.no_grad():
        for name, streams in adapter.lora.items():
            down, up, scale = streams[stream]
            module = model.get_submodule(name)
            module.weight.add_((scale * up.float() @ down.float()).to(module.weight))

    return model


def capture_kv(model, function):
    """function(model) with every block's compute_qkv wrapped so that its k / v are kept; returns them per block."""
    kept, originals = [], []
    for block in model.blocks:
        attn = block.self_attn
        original = attn.compute_qkv
        originals.append((attn, original))

        def spy(*args, _original=original, **kwargs):
            q, k, v = _original(*args, **kwargs)
            kept.append((k, v))
            return q, k, v

        attn.compute_qkv = spy

    try:
        function(model)
    finally:
        for attn, original in originals:
            del attn.compute_qkv

    return kept


def prepend(model, records):
    """Every self-attention of this model reads the reference K/V first, by hand."""
    for block, (k_ref, v_ref) in zip(model.blocks, records):
        attn = block.self_attn
        original = attn.compute_qkv

        def with_reference(x, context=None, rope_emb=None, _original=original, _k=k_ref, _v=v_ref):
            q, k, v = _original(x, context, rope_emb=rope_emb)
            k = torch.cat([_k.expand(k.shape[0], -1, -1, -1).to(k.dtype), k], dim=1)
            v = torch.cat([_v.expand(v.shape[0], -1, -1, -1).to(v.dtype), v], dim=1)
            return q, k, v

        attn.compute_qkv = with_reference

    return model


def make_unet(dm, device):
    """Forge's KModel (flow-matching predictor) and UnetPatcher around a toy model."""
    dm.storage_dtype = dm.computation_dtype = next(dm.parameters()).dtype
    predictor = PredictionDiscreteFlow(SimpleNamespace(sampling_settings={"shift": 1.0, "multiplier": 1000}))
    kmodel = KModel(model=dm, diffusers_scheduler=None, config=SimpleNamespace(memory_usage_factor=1.0), k_predictor=predictor)
    return UnetPatcher(model=kmodel, load_device=device, offload_device=CPU, current_device=device)


def sample_step(unet, x, sigma, context, negative, cond_scale=7.0):
    """One CFG step through Forge's own sampling_function with this UnetPatcher, as the sampler calls it."""
    sampler = SimpleNamespace(inner_model=SimpleNamespace(inner_model=SimpleNamespace(forge_objects=SimpleNamespace(unet=unet))), p=SimpleNamespace(seeds=[0]))
    params = SimpleNamespace(x=x, sigma=sigma, text_uncond=negative, text_cond=context, image_cond=None)
    return sampling_function(sampler, params, cond_scale, [[(0, 1.0)]] * x.shape[0])


def rel(found, expected):
    """largest difference relative to the largest value of expected"""
    return ((found.double() - expected.double()).abs().max() / expected.double().abs().max().clamp_min(1e-12)).item()


def exact_attention(q, k, v, bias):
    """float64 softmax(q k^T / sqrt(d) + bias) v; q [B, S, H, D], k / v [B, M, H, D], bias broadcasts to [B or 1, S, 1, M]."""
    logits = torch.einsum("bshd,bmhd->bshm", q.double(), k.double()) / math.sqrt(q.shape[-1]) + torch.as_tensor(bias, dtype=torch.float64, device=q.device)
    return torch.einsum("bshm,bmhd->bshd", torch.softmax(logits, dim=-1), v.double())


class TempAdapter(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = os.path.join(self.tmp.name, "snapref_test.safetensors")

    def write(self, **kwargs):
        return write_adapter(self.path, kwargs.pop("model", build()), **kwargs)


class AdapterFileTests(TempAdapter):
    def test_loads_streams_scaling_and_metadata(self):
        dm = build()
        written = self.write(model=dm)
        adapter = load_adapter(self.path)

        self.assertEqual((adapter.meta["format"], adapter.ref_t, adapter.modes, adapter.meta["step"]), (FORMAT, 10, ["cs", "char"], 4321))
        self.assertEqual(adapter.block_indices, {0, 1, 2})
        self.assertEqual(tuple(adapter.mode_embed.shape), (2, CHANNELS))
        self.assertFalse(adapter.has_branches)
        self.assertEqual(set(adapter.lora), set(written))

        for name, streams in written.items():
            module = dm.get_submodule(name)
            self.assertEqual(set(adapter.lora[name]), {"ref", "tgt"})
            for stream, (down, up, scale) in streams.items():
                loaded_down, loaded_up, loaded_scale = adapter.lora[name][stream]
                self.assertEqual((loaded_down.dtype, loaded_up.dtype), (torch.bfloat16, torch.bfloat16))
                self.assertEqual((tuple(loaded_down.shape), tuple(loaded_up.shape)), ((RANK, module.in_features), (module.out_features, RANK)))
                self.assertEqual(loaded_scale, 1.5 / RANK)
                self.assertEqual(scale, 1.5 / RANK)
                torch.testing.assert_close(loaded_down.float(), down, rtol=0.1, atol=0)  # a bf16 copy of the written matrix
                torch.testing.assert_close(loaded_up.float(), up, rtol=0.1, atol=0)

    def test_is_loaded_once_per_file_content(self):
        self.write()
        first = load_adapter(self.path)
        self.assertIs(load_adapter(self.path), first)
        os.utime(self.path, (0, 0))  # another file under the same name; the mtime tells them apart
        self.write(seed=99)
        second = load_adapter(self.path)
        self.assertIsNot(second, first)
        self.assertIs(load_adapter(self.path), second)

    def test_rejects_files_that_are_not_adapters(self):
        plain = os.path.join(self.tmp.name, "plain.safetensors")
        save_file({"some.weight": torch.zeros(2, 2)}, plain)
        self.assertFalse(is_adapter(plain))
        with self.assertRaises(ValueError):
            Adapter(plain)

        self.write(meta={"format": "something_else/7"})
        self.assertFalse(is_adapter(self.path))
        with self.assertRaises(ValueError):
            Adapter(self.path)

        broken = Path(self.tmp.name) / "broken.safetensors"
        for content in (b"not a safetensors file at all", b"\x40\x00\x00\x00\x00\x00\x00\x00"):  # no header size; a header size, then nothing
            broken.write_bytes(content)
            self.assertFalse(is_adapter(str(broken)))
            with self.assertRaises(ValueError):
                read_meta(str(broken))

        self.write()
        self.assertTrue(is_adapter(self.path))
        self.assertEqual(read_meta(self.path)["format"], FORMAT)

    def test_fp8_file_is_dequantized(self):
        written = self.write(fp8=True, modules=("self_attn.q_proj", "mlp.layer1"))
        adapter = load_adapter(self.path)
        for name, streams in written.items():
            down, up, _ = streams["tgt"]
            loaded_down, loaded_up, _ = adapter.lora[name]["tgt"]
            self.assertEqual((loaded_down.dtype, loaded_up.dtype), (torch.bfloat16, torch.bfloat16))
            torch.testing.assert_close(loaded_down.float(), down, rtol=0.12, atol=0)
            torch.testing.assert_close(loaded_up.float(), up, rtol=0.12, atol=0)

    def test_check_mode(self):
        self.write()
        adapter = load_adapter(self.path)
        adapter.check_mode("cs", "x")
        adapter.check_mode("char", "x")
        with self.assertRaises(ValueError):
            adapter.check_mode("style", "x")

    def test_block_map(self):
        self.assertEqual(adapter_block_map({0, 1, 2}, build()), (0, 1, 2))

        expanded = build(blocks=40, channels=32, heads=2, init=False)
        mapping = adapter_block_map(set(range(28)), expanded)
        self.assertEqual(len(mapping), 28)
        for adapter_block, model_block in enumerate(mapping):  # the insertion positions of Forge's own expansion
            self.assertEqual(BLOCK_MAPPINGS[(28, 40)][model_block], adapter_block)
        self.assertLessEqual(set(range(40)) - set(mapping), INSERTED_29B)

        for indices, model in ((set(range(28)), build(blocks=52, channels=32, heads=2, init=False)), ({0, 1, 5}, build()), (set(), build())):
            with self.subTest(indices=len(indices), blocks=len(model.blocks)), self.assertRaises(ValueError):
                adapter_block_map(indices, model)

    def test_install_follows_the_block_map(self):
        small = dict(channels=32, heads=2, init=False)
        write_adapter(self.path, build(blocks=28, **small), modules=("self_attn.q_proj",))
        adapter = load_adapter(self.path)

        expanded = build(blocks=40, **small)
        core.install(expanded, adapter)
        hooked = {id(module) for module in expanded.modules() if isinstance(module, torch.nn.Linear) and module._forward_hooks}
        self.assertEqual(hooked, {id(expanded.get_submodule(f"blocks.{model_block}.self_attn.q_proj")) for model_block in adapter_block_map(set(range(28)), expanded)})
        self.assertTrue(all(block.self_attn._snapref_state is None for block in expanded.blocks))

        core.install(expanded, adapter)
        self.assertEqual(len(expanded.blocks[0].self_attn.q_proj._forward_hooks), 1)  # installing twice changes nothing

        wider = build(blocks=52, **small)
        with self.assertRaises(ValueError):
            core.install(wider, adapter)
        self.assertFalse(any(module._forward_hooks for module in wider.modules() if isinstance(module, torch.nn.Linear)))  # nothing half-installed
        self.assertNotIn(wider, adapter.hooked)


class Rig:
    """A toy model with the adapter installed, inputs for it, and the model handed to the sampler."""

    def __init__(self, path, device=CPU, dtype=torch.float32, manual_cast=False):
        self.device, self.dtype, self.manual_cast = device, dtype, manual_cast
        self.dm = build(device, dtype, manual_cast)
        write_adapter(path, build(device, dtype, manual_cast))
        self.adapter = load_adapter(path)
        core.install(self.dm, self.adapter)

        generator = torch.Generator().manual_seed(2)
        self.x = torch.randn(2, 16, 1, 8, 20, generator=generator).to(device, dtype)
        self.sigma = torch.full((2,), 0.7, device=device)
        self.context = (torch.randn(2, 24, CONTEXT, generator=generator) * 0.5).to(device, dtype)
        self.negative = (torch.randn(1, 24, CONTEXT, generator=generator) * 0.5).to(device, dtype)
        self.ref = torch.randn(1, 16, 1, 12, 8, generator=generator).to(device, dtype)
        self.ref_context = (torch.randn(1, 24, CONTEXT, generator=generator) * 0.5).to(device, dtype)

    def oracle(self, stream):
        """A second copy of the toy model whose weights already hold this stream's LoRA. It carries the attention
        patch, but the LoRA hooks only run while the Rig's own model is the active one, never during an oracle call."""
        model = merged(build(self.device, self.dtype, self.manual_cast), self.adapter, stream)
        core.install(model, self.adapter)
        return model

    def reference_kv(self):
        """The reference K/V computed without any hook."""
        adapter = SimpleNamespace(ref_t=self.adapter.ref_t, modes=self.adapter.modes, mode_embed=self.adapter.mode_embed)
        return core.encode_reference(adapter, self.oracle("ref"), self.ref, self.ref_context, (8, 20), "cs")

    def refs(self, in_uncond=False, weights=None):
        return core.ReferenceSet(self.adapter, [self.ref], self.ref_context, "cs", in_uncond, weights)

    def armed(self, in_uncond=False, weights=None, guidance=None):
        """A UnetPatcher whose sampler model reads the reference, as the script arms it."""
        unet = make_unet(self.dm, self.device)
        unet.add_conditioning_modifier(core.make_modifier(self.refs(in_uncond, weights)))
        if guidance:
            unet.set_model_sampler_post_cfg_function(core.make_ref_guidance(*guidance))
        return unet


class ReferenceStreamTests(TempAdapter):
    def rig(self, **kwargs):
        return Rig(self.path, **kwargs)

    def test_idle_hooks_change_nothing_and_the_reference_stream_equals_merged_weights(self):
        for manual_cast in (False, True):
            with self.subTest(manual_cast=manual_cast):
                rig = self.rig(manual_cast=manual_cast)
                plain = build(manual_cast=manual_cast)(rig.x, rig.sigma, context=rig.context)
                self.assertTrue(torch.equal(rig.dm(rig.x, rig.sigma, context=rig.context), plain))  # installed, no stream active

                record = core.encode_reference(rig.adapter, rig.dm, rig.ref, rig.ref_context, (8, 20), "cs")
                self.assertEqual([tuple(k.shape) for k, _ in record], [(1, 24, HEADS, CHANNELS // HEADS)] * BLOCKS)
                for (k, v), (k0, v0) in zip(record, rig.reference_kv()):
                    torch.testing.assert_close(k, k0, rtol=1e-4, atol=1e-6)
                    torch.testing.assert_close(v, v0, rtol=1e-4, atol=1e-6)

                other = core.encode_reference(rig.adapter, rig.dm, rig.ref, rig.ref_context, (8, 20), "char")
                self.assertGreater(rel(other[0][0], record[0][0]), 1e-2)  # the mode embedding selects a mode

                self.assertEqual(core._STATE, core._IDLE)
                self.assertTrue(all(block.self_attn._snapref_state is None for block in rig.dm.blocks))
                self.assertTrue(torch.equal(rig.dm(rig.x, rig.sigma, context=rig.context), plain))  # and back to idle

    def test_centring_depends_on_the_target_size(self):
        rig = self.rig()
        centred = core.encode_reference(rig.adapter, rig.dm, rig.ref, rig.ref_context, (8, 20), "cs")
        elsewhere = core.encode_reference(rig.adapter, rig.dm, rig.ref, rig.ref_context, (4, 30), "cs")
        self.assertGreater(rel(elsewhere[0][0], centred[0][0]), 1e-2)

    def test_reference_at_frame_zero_on_a_same_size_target_is_the_plain_forward(self):
        self.write(meta={"ref_t": 0}, modes=())  # no mode embedding: comparable to the model's own forward
        adapter = load_adapter(self.path)
        dm = build()
        core.install(dm, adapter)
        generator = torch.Generator().manual_seed(3)
        latent, context = torch.randn(1, 16, 1, 12, 8, generator=generator), torch.randn(1, 24, CONTEXT, generator=generator)

        record = core.encode_reference(adapter, dm, latent, context, (12, 8), "cs")
        expected = capture_kv(merged(build(), adapter, "ref"), lambda model: model(latent, torch.zeros(1), context=context))
        for (k, v), (k0, v0) in zip(record, expected):
            torch.testing.assert_close(k, k0, rtol=0, atol=0.02 * k0.abs().max())  # Forge rounds the RoPE frequencies to fp16
            torch.testing.assert_close(v, v0, rtol=1e-4, atol=1e-6)

    def test_positions_are_those_of_the_model_position_embedding(self):
        dm = build()
        frames, rows, cols = 12, 9, 7
        full = dm.pos_embedder(torch.zeros(1, frames, rows, cols, CHANNELS), device=CPU)
        self.assertEqual(tuple(full.shape), (frames * rows * cols, CHANNELS // HEADS // 2, 2, 2))

        grid_rows, grid_cols = torch.meshgrid(torch.arange(rows), torch.arange(cols), indexing="ij")
        ours = core._rope(dm.pos_embedder, torch.full((rows * cols,), 10), grid_rows.flatten(), grid_cols.flatten())
        theirs = full.view(frames, rows, cols, *full.shape[1:])[10].reshape(rows * cols, *full.shape[1:])
        torch.testing.assert_close(ours, theirs, rtol=0, atol=0.02)  # Forge rounds the RoPE frequencies to fp16

        here = core._rope(dm.pos_embedder, torch.tensor([3]), torch.tensor([5]), torch.tensor([6]))[0]
        later = core._rope(dm.pos_embedder, torch.tensor([4]), torch.tensor([5]), torch.tensor([6]))[0]
        temporal = dm.pos_embedder.dim_temporal_range.numel()  # each frequency is one [2, 2] cell
        self.assertFalse(torch.equal(here[:temporal], later[:temporal]))  # the frame moves the temporal part only
        self.assertTrue(torch.equal(here[temporal:], later[temporal:]))


class TargetTests(TempAdapter):
    def setUp(self):
        super().setUp()
        self.rig = Rig(self.path)

    def test_target_equals_merged_lora_with_prepended_kv(self):
        rig = self.rig
        expected = sample_step(make_unet(prepend(rig.oracle("tgt"), rig.reference_kv()), CPU), rig.x, rig.sigma, rig.context, rig.negative, 7.0)
        plain = sample_step(make_unet(build(), CPU), rig.x, rig.sigma, rig.context, rig.negative, 7.0)
        self.assertGreater(rel(expected[1], plain[1]), 0.02)  # the reference is visible in the oracle itself

        for in_uncond in (True, False):
            with self.subTest(in_uncond=in_uncond):
                found = sample_step(rig.armed(in_uncond=in_uncond), rig.x, rig.sigma, rig.context, rig.negative, 7.0)
                self.assertTrue(all(torch.isfinite(t).all() for t in found))
                torch.testing.assert_close(found[1], expected[1], rtol=1e-4, atol=1e-6)  # the positive rows read the reference
                if in_uncond:
                    torch.testing.assert_close(found[2], expected[2], rtol=1e-4, atol=1e-6)
                else:  # the negative rows: the LoRA only, no reference
                    torch.testing.assert_close(found[2], sample_step(make_unet(rig.oracle("tgt"), CPU), rig.x, rig.sigma, rig.context, rig.negative, 7.0)[2], rtol=1e-4, atol=1e-6)

        self.assertEqual(core._STATE, core._IDLE)
        self.assertTrue(all(block.self_attn._snapref_state is None for block in rig.dm.blocks))

    def test_mixed_batch_rows_equal_separate_calls(self):
        rig = self.rig
        seen = []
        handle = rig.dm.register_forward_pre_hook(lambda module, args: seen.append(args[0].shape[0]))
        self.addCleanup(handle.remove)

        mixed = sample_step(rig.armed(), rig.x, rig.sigma, rig.context, rig.negative, 7.0)
        self.assertEqual(seen, [4])  # two positive and two negative rows in one call

        self.assertTrue(shared.batch_cond_uncond)
        with unbatched_cond_uncond():
            separate = sample_step(rig.armed(), rig.x, rig.sigma, rig.context, rig.negative, 7.0)
        self.assertEqual(seen, [4, 2, 2])

        for together, apart in zip(mixed, separate):  # the same math through two attention paths: float32 rounding apart
            torch.testing.assert_close(together, apart, rtol=1e-3, atol=1e-5)

    def test_weight_is_a_log_scale_bias_on_the_reference(self):
        rig = self.rig
        step = lambda unet: sample_step(unet, rig.x, rig.sigma, rig.context, rig.negative, 1.0)[1]  # noqa: E731

        lora_only = step(make_unet(rig.oracle("tgt"), CPU))
        full = step(rig.armed(in_uncond=True))
        weak = step(rig.armed(in_uncond=True, weights=[0.001]))
        self.assertGreater(rel(full, lora_only), 0.02)
        self.assertLess(rel(weak, lora_only), 0.2 * rel(full, lora_only))

    def test_fidelity_weakens_the_reference_for_the_negative_rows(self):
        rig = self.rig
        bias = math.log(0.5)
        refs = core.ReferenceSet(rig.adapter, [rig.ref], rig.ref_context, "cs", False, None, bias)
        state = refs.attention_state((None, None), {"cond_indices": [0, 1], "uncond_indices": [2, 3]}, 4)
        self.assertEqual((state["rows"], state["row_biases"]), ([0, 1, 2, 3], [0.0, 0.0, bias, bias]))

    def test_ref_guidance_adds_the_reference_free_negative_branch(self):
        rig = self.rig
        without = make_unet(rig.dm, CPU)
        without.add_conditioning_modifier(core.make_modifier(rig.refs(True)))
        without.model_options["transformer_options"][NO_REF_KEY] = True

        denoised, cond, negative = sample_step(rig.armed(True, guidance=(3.0, "none", 1.0)), rig.x, rig.sigma, rig.context, rig.negative, 7.0)
        base_negative = sample_step(without, rig.x, rig.sigma, rig.context, rig.negative, 7.0)[2]
        self.assertGreater(rel(negative, base_negative), 0.02)
        torch.testing.assert_close(denoised, negative + 7.0 * (cond - negative) + 2.0 * (negative - base_negative), rtol=1e-4, atol=1e-6)

        denoised, cond, _ = sample_step(rig.armed(True, guidance=(3.0, "none", 1.0)), rig.x, rig.sigma, rig.context, rig.negative, 1.0)  # no CFG: the positive branch stands in
        base_cond = sample_step(without, rig.x, rig.sigma, rig.context, rig.negative, 1.0)[1]
        torch.testing.assert_close(denoised, cond + 2.0 * (cond - base_cond), rtol=1e-4, atol=1e-6)

        late = torch.full((2,), 0.2, device=rig.x.device)  # past ref_end 0.5: no guidance, no extra call
        denoised, cond, negative = sample_step(rig.armed(True, guidance=(3.0, "none", 0.5)), rig.x, late, rig.context, rig.negative, 7.0)
        torch.testing.assert_close(denoised, negative + 7.0 * (cond - negative), rtol=1e-4, atol=1e-6)
        denoised, cond, negative = sample_step(rig.armed(True, guidance=(3.0, "none", 0.5)), rig.x, rig.sigma, rig.context, rig.negative, 7.0)
        self.assertGreater(rel(denoised, negative + 7.0 * (cond - negative)), 1e-3)

    def test_apg_correction_is_applied_per_sample(self):
        rig = self.rig
        guided, cond, _ = sample_step(rig.armed(True, guidance=(3.0, "apg", 1.0)), rig.x, rig.sigma, rig.context, rig.negative, 7.0)
        update, unit = (guided - cond).double().flatten(1), cond.double().flatten(1)
        cosine = ((update * unit).sum(1) / (update.norm(dim=1) * unit.norm(dim=1))).abs().max()  # orthogonal per sample
        self.assertLess(float(cosine), 1e-4)


class StateAndCacheTests(TempAdapter):
    def test_which_rows_read_the_reference(self):
        rig = Rig(self.path)
        cond, uncond = {"cond_indices": [0, 1], "uncond_indices": [2, 3]}, {"cond_indices": [], "uncond_indices": [0, 1]}

        def state(refs, options, batch=4):
            return refs.attention_state((None, None), options, batch)

        whole = state(rig.refs(), cond)  # cond + uncond, cond reads only: split by rows
        self.assertEqual((whole["rows"], whole["biases"]), ([0, 1], [0.0]))
        self.assertNotIn("row_biases", whole)
        self.assertEqual(state(rig.refs(), {"cond_indices": [0], "uncond_indices": [1]}, 2)["rows"], [0])

        positive_only = state(rig.refs(), {"cond_indices": [0, 1], "uncond_indices": []}, 2)
        self.assertNotIn("rows", positive_only)  # every row of the call reads it
        self.assertIsNone(state(rig.refs(), uncond))  # a negative-only call: no row reads it
        self.assertNotIn("rows", state(rig.refs(True), uncond, 2))  # ... unless the negative branch is switched on
        self.assertIsNone(state(rig.refs(True), {**cond, NO_REF_KEY: True}))  # the reference-free call of ref_guidance

        derived = state(rig.refs(), {"cond_or_uncond": [0, 0, 1, 1]})  # no index lists: two rows per flag
        self.assertEqual(derived["rows"], [0, 1])
        self.assertNotIn("rows", state(rig.refs(), {"cond_or_uncond": [0]}))

        weighted = state(rig.refs(True, [2.0]), cond)
        self.assertEqual(weighted["biases"], [math.log(2.0)])

    def test_kv_cache_keeps_two_target_sizes_per_model_and_releases_to_cpu(self):
        rig = Rig(self.path)
        refs = rig.refs()
        with mock.patch.object(core, "encode_reference", side_effect=core.encode_reference) as encode:
            entry = refs.ensure(rig.dm, (8, 20), torch.float32, CPU)
            self.assertEqual(encode.call_count, 1)
            self.assertIs(refs.ensure(rig.dm, (8, 20), torch.float32, CPU)[0], entry[0])
            refs.ensure(rig.dm, (8, 30), torch.float32, CPU)
            refs.ensure(rig.dm, (10, 10), torch.float32, CPU)
            self.assertEqual(encode.call_count, 3)
            self.assertEqual(sorted(key[2] for key in refs.cache), [(8, 30), (10, 10)])  # the oldest size is gone

            other = build(seed=7)
            core.install(other, rig.adapter)
            refs.ensure(other, (8, 20), torch.float32, CPU)
            self.assertEqual({key[1] for key in refs.cache}, {core._model_token(other)})  # a replaced model's K/V are never read again

        self.assertEqual(refs.reserved_bytes(rig.dm, torch.float32), 24 * CHANNELS * 2 * 4 * BLOCKS + rig.adapter.device_bytes(4))
        core.encode_reference(rig.adapter, rig.dm, rig.ref, rig.ref_context, (8, 20), "cs")
        self.assertTrue(rig.adapter._cast)
        refs.release()
        self.assertEqual(rig.adapter._cast, {})
        self.assertTrue(all(k.device.type == "cpu" and v.device.type == "cpu" for (kv, _) in refs.cache.values() for k, v in kv))

    def test_digest_covers_pictures_caption_and_mode(self):
        rig = Rig(self.path)
        digest = rig.refs().digest
        self.assertEqual(digest, rig.refs().digest)
        self.assertNotEqual(digest, core.ReferenceSet(rig.adapter, [rig.ref], rig.ref_context, "char", False).digest)
        self.assertNotEqual(digest, core.ReferenceSet(rig.adapter, [rig.ref + 1], rig.ref_context, "cs", False).digest)
        self.assertNotEqual(digest, core.ReferenceSet(rig.adapter, [rig.ref], rig.ref_context + 1, "cs", False).digest)

    def test_several_frames_are_left_alone(self):
        rig = Rig(self.path)
        model = SimpleNamespace(diffusion_model=rig.dm, computation_dtype=torch.float32)
        frames = torch.zeros(1, 16, 2, 8, 8)
        core._WARNED.clear()
        with self.assertLogs("SnapRef", level="WARNING") as logs:
            out = core.make_modifier(rig.refs())(model, frames, rig.sigma, None, [], 1.0, {}, 0)
        self.assertIs(out[0], model)
        self.assertIs(out[1], frames)
        self.assertEqual(len(logs.records), 1)

    def test_a_model_without_the_hooks_is_left_alone(self):
        rig = Rig(self.path)
        plain = build(seed=7)  # another model, never installed
        model = SimpleNamespace(diffusion_model=plain, computation_dtype=torch.float32)
        out = core.make_modifier(rig.refs())(model, rig.x, rig.sigma, None, [], 1.0, {}, 0)
        self.assertEqual([out[0] is model, out[1] is rig.x], [True, True])
        self.assertEqual(rig.refs().cache, {})  # nothing was encoded for it
        self.assertFalse(hasattr(plain.blocks[0].self_attn, "_snapref_state"))
        self.assertTrue(hasattr(rig.dm.blocks[0].self_attn, "_snapref_state"))

    def test_state_is_reset_when_the_model_raises(self):
        rig = Rig(self.path)

        entry = rig.refs().ensure(rig.dm, (8, 20), torch.float32, CPU)

        class Exploding:
            """A sampler model whose diffusion model raises, as a failed forward does."""
            computation_dtype = torch.float32
            diffusion_model = rig.dm

            def apply_model(self, *args, **kwargs):
                raise RuntimeError("boom")

        with self.assertRaises(RuntimeError):
            core.ReferencedModel(Exploding(), rig.refs(), entry).apply_model(rig.x, rig.sigma, transformer_options={"cond_indices": [0, 1]})
        self.assertEqual(core._STATE, core._IDLE)
        self.assertTrue(all(block.self_attn._snapref_state is None for block in rig.dm.blocks))

        model = make_unet(rig.dm, CPU).model
        proxy = core.ReferencedModel(model, rig.refs(), entry)
        self.assertEqual(proxy.memory_required([2, 16, 1, 8, 20]), model.memory_required([2, 16, 1, 8, 20]))
        self.assertIs(proxy.predictor, model.predictor)
        self.assertIs(proxy.computation_dtype, torch.float32)

    def test_correct_rescale_and_none(self):
        generator = torch.Generator().manual_seed(8)
        guided, pos = torch.randn(3, 16, 1, 8, 20, generator=generator), torch.randn(3, 16, 1, 8, 20, generator=generator)
        dims = (1, 2, 3, 4)
        expected = 0.5 * guided * (pos.std(dim=dims, keepdim=True) / guided.std(dim=dims, keepdim=True)) + 0.5 * guided
        torch.testing.assert_close(core._correct(guided, pos, "rescale"), expected, rtol=1e-5, atol=1e-6)
        self.assertIs(core._correct(guided, pos, "none"), guided)
        update, unit = (core._correct(guided, pos, "apg") - pos).double().flatten(1), pos.double().flatten(1)
        expected = (guided - pos).double().flatten(1)
        expected = expected - ((expected * unit).sum(1, keepdim=True) / unit.norm(dim=1, keepdim=True) ** 2) * unit
        torch.testing.assert_close(update, expected, rtol=1e-4, atol=1e-5)


class AttentionMathTests(unittest.TestCase):
    SIZES, BIASES = [21, 8], [0.7, math.log(0.4)]
    ROWS, ROW_BIAS = [0, 2], math.log(0.5)

    def setUp(self):
        generator = torch.Generator().manual_seed(5)

        def rand(*shape):
            return torch.randn(*shape, generator=generator)

        self.q, self.k, self.v = rand(3, 40, 4, 128), rand(3, 40, 4, 128), rand(3, 40, 4, 128)
        self.k_ref, self.v_ref = rand(1, 29, 4, 128), rand(1, 29, 4, 128)

    def cases(self):
        yield CPU, torch.float32, 1e-5
        if CUDA is not None:
            yield CUDA, torch.bfloat16, 5e-2  # the fused log-sum-exp path
            yield CUDA, torch.float16, 5e-2
            yield CUDA, torch.float32, 1e-4  # no fused kernel in fp32: the masked fallback on the GPU too

    def inputs(self, device, dtype):
        return tuple(t.to(device, dtype) for t in (self.q, self.k, self.v, self.k_ref, self.v_ref))

    def expected(self, q, k, v, k_ref, v_ref, rows=None, row_bias=None):
        """float64 softmax over [K_ref_1 + b_1; K_ref_2 + b_2; K] for every row, or for the rows in rows only."""
        keys = torch.cat([k_ref.expand(q.shape[0], -1, -1, -1), k], dim=1)
        values = torch.cat([v_ref.expand(q.shape[0], -1, -1, -1), v], dim=1)
        bias = torch.zeros(q.shape[0] if rows is not None else 1, q.shape[1], 1, keys.shape[1], dtype=torch.float64, device=q.device)
        bias[..., : self.SIZES[0]] = self.BIASES[0]
        bias[..., self.SIZES[0] : sum(self.SIZES)] = self.BIASES[1]
        if rows is not None:
            bias[[row for row in range(q.shape[0]) if row not in rows], ..., : sum(self.SIZES)] = float("-inf")
            if row_bias is not None:
                bias[rows, ..., : sum(self.SIZES)] += row_bias

        return exact_attention(q, keys, values, bias)

    def check(self, out, expected, tol):
        torch.testing.assert_close(out.reshape(expected.shape).double(), expected, rtol=0, atol=tol * expected.abs().max().item())

    def test_every_row_reads_the_weighted_reference(self):
        for device, dtype, tol in self.cases():
            with self.subTest(device=device.type, dtype=dtype):
                q, k, v, k_ref, v_ref = self.inputs(device, dtype)
                expected = self.expected(q, k, v, k_ref, v_ref)
                for out in (
                    attention._weighted_attention(q, k, v, (k_ref, v_ref), self.SIZES, self.BIASES),
                    attention._masked_attention(q, k, v, (k_ref, v_ref), self.SIZES, self.BIASES),
                    attention._rows_attention(q, k, v, (k_ref, v_ref), self.SIZES, self.BIASES, [0, 1, 2]),
                ):
                    self.assertEqual(tuple(out.shape), (3, 40, 512))
                    self.check(out, expected, tol)

    def test_only_some_rows_read_the_reference(self):
        for device, dtype, tol in self.cases():
            with self.subTest(device=device.type, dtype=dtype):
                q, k, v, k_ref, v_ref = self.inputs(device, dtype)
                rows = self.ROWS

                out = attention._rows_attention(q, k, v, (k_ref, v_ref), self.SIZES, self.BIASES, rows).reshape(3, 40, 4, 128)
                self.check(out, self.expected(q, k, v, k_ref, v_ref, rows=rows), tol)
                self.check(out[1], exact_attention(q[1:2], k[1:2], v[1:2], 0.0), tol)  # the row without the reference: plain attention

                for biased in (
                    attention._rows_attention(q, k, v, (k_ref, v_ref), self.SIZES, self.BIASES, rows, [self.ROW_BIAS] * 2),
                    attention._masked_attention(q, k, v, (k_ref, v_ref), self.SIZES, self.BIASES, rows, [self.ROW_BIAS] * 2),
                ):
                    self.check(biased.reshape(3, 40, 4, 128), self.expected(q, k, v, k_ref, v_ref, rows=rows, row_bias=self.ROW_BIAS), tol)


class ImageTests(unittest.TestCase):
    def test_tensor_from_pil(self):
        pixels = images.to_tensor(Image.new("RGB", (4, 2), (255, 128, 0)))
        self.assertEqual((tuple(pixels.shape), pixels.dtype, pixels.device.type), ((1, 3, 2, 4), torch.float32, "cpu"))
        torch.testing.assert_close(pixels[:, 0], torch.ones(1, 2, 4))
        torch.testing.assert_close(pixels[:, 1], torch.full((1, 2, 4), 128 / 255))
        torch.testing.assert_close(pixels[:, 2], torch.zeros(1, 2, 4))

    def test_fit_megapixels_shrinks_to_multiples_of_16_and_never_enlarges(self):
        small = images.fit_megapixels(torch.rand(1, 3, 30, 50), 1.0)
        self.assertEqual(tuple(small.shape), (1, 3, 16, 48))

        aligned = torch.rand(1, 3, 64, 96)
        self.assertIs(images.fit_megapixels(aligned, 1.0), aligned)  # within the budget and aligned: untouched

        big = images.fit_megapixels(torch.rand(1, 3, 1024, 2048), 1.0)  # [B, C, H, W]: a wide picture
        self.assertEqual(tuple(big.shape), (1, 3, 720, 1440))
        self.assertLessEqual(big.shape[-1] * big.shape[-2], images.PATCH_PIXELS)
        self.assertAlmostEqual(big.shape[-1] / big.shape[-2], 2.0, delta=0.01)

    def test_stitch_is_side_by_side_at_the_first_height(self):
        first, second = torch.zeros(1, 3, 64, 32), torch.ones(1, 3, 32, 64)
        out = images.stitch([first, second])
        self.assertEqual(tuple(out.shape), (1, 3, 64, 160))
        self.assertTrue(torch.all(out[..., :32] == 0) and torch.all(out[..., 64:] == 1))

    def test_prepare_drops_weightless_pictures_and_can_stitch(self):
        class LocalVAE:
            """[1, H, W, 3] in [0, 1] -> [1, 16, 1, H / 16, W / 16], scaled by 10; process_in divides by 10 again."""

            def __init__(self):
                self.calls = 0
                self.raw = None
                self.first_stage_model = SimpleNamespace(process_in=lambda z: z * 0.1)  # the latent format step

            def encode(self, pixels):
                self.calls += 1
                assert pixels.ndim == 4 and pixels.shape[-1] == 3 and pixels.dtype == torch.float32
                assert 0.0 <= float(pixels.min()) and float(pixels.max()) <= 1.0
                self.raw = pixels.movedim(-1, 1).unsqueeze(2)[:, :, :, ::16, ::16].repeat(1, 6, 1, 1, 1)[:, :16]
                return self.raw * 10.0

        vae = LocalVAE()
        pictures = [torch.rand(1, 3, 64, 64), torch.rand(1, 3, 32, 32)]

        latents, info = images.prepare(vae, pictures, [0.0, 1.0], 1.0, "separate")
        self.assertEqual((vae.calls, len(latents)), (1, 1))  # the weightless picture costs nothing
        self.assertEqual((tuple(latents[0].shape), latents[0].dtype, info), ((1, 16, 1, 2, 2), torch.float32, [(1.0, (32, 32))]))
        torch.testing.assert_close(latents[0], vae.raw)  # encode, then the latent format step

        latents, info = images.prepare(vae, pictures, [1.0, 1.0], 1.0, "stitch")
        self.assertEqual((vae.calls, info), (2, [(1.0, (128, 64))]))  # one reference: side by side, at weight 1

        self.assertEqual(images.prepare(vae, [None, pictures[1]], [1.0, 0.0], 1.0, "separate"), ([], []))

    def test_encode_latent_runs_both_steps(self):
        vae = SimpleNamespace(first_stage_model=SimpleNamespace(process_in=lambda z: z * 0.1), encode=lambda pixels: pixels.movedim(-1, 1)[:, :, ::16, ::16].unsqueeze(2))
        latent = images.encode_latent(vae, torch.ones(1, 3, 64, 64))
        self.assertEqual((tuple(latent.shape), latent.dtype, latent.device.type), ((1, 3, 1, 4, 4), torch.float32, "cpu"))
        torch.testing.assert_close(latent, torch.full((1, 3, 1, 4, 4), 0.1))

        flat = SimpleNamespace(first_stage_model=SimpleNamespace(process_in=lambda z: z), encode=lambda pixels: pixels.movedim(-1, 1)[:, :, ::16, ::16])  # a 4-D VAE output
        self.assertEqual(tuple(images.encode_latent(flat, torch.ones(1, 3, 64, 64)).shape), (1, 3, 1, 4, 4))


class FakeVAE:
    """Enough of Forge's VAE for the script: [1, H, W, 3] in [0, 1] -> [1, 16, 1, H / 16, W / 16]."""

    def __init__(self):
        self.calls = 0
        self.first_stage_model = SimpleNamespace(process_in=lambda z: z)

    def encode(self, pixels):
        self.calls += 1
        return pixels.movedim(-1, 1).unsqueeze(2)[:, :, :, ::16, ::16].repeat(1, 6, 1, 1, 1)[:, :16]


UI_VALUES = dict(enabled=True, adapter="snapref_test.safetensors", mode="cs", strength=1.0, weight_2=1.0, weight_3=0.0, layout="separate", ref_megapixels=1.0, ref_caption="1girl, red dress", fidelity=1.0, ref_in_uncond=False, ref_guidance_on=False, ref_guidance=4.5, correction="apg", ref_end=1.0)


def arm(script, p, image, **changes):
    """script.process_before_every_sampling with UI values, passed in the order ui() returns its controls."""
    values = {**UI_VALUES, **changes}
    script.process_before_every_sampling(
        p,
        values["enabled"], values["adapter"], values["mode"], image, None, None, values["strength"], values["weight_2"], values["weight_3"], values["layout"],
        values["ref_megapixels"], values["ref_caption"], values["fidelity"], values["ref_in_uncond"], values["ref_guidance_on"], values["ref_guidance"], values["correction"], values["ref_end"],
    )


class ScriptTests(TempAdapter):
    def setUp(self):
        super().setUp()
        for name in ("lora_dir", "lora_dirs"):
            self.addCleanup(setattr, shared.cmd_opts, name, getattr(shared.cmd_opts, name))
        shared.cmd_opts.lora_dir, shared.cmd_opts.lora_dirs = self.tmp.name, []

        module = script_loading.load_module(SCRIPT)  # the loader scripts.load_scripts uses
        self.Script = next(c for c in vars(module).values() if inspect.isclass(c) and issubclass(c, scripts.Script))
        self.module = module

    def new_script(self):
        script = self.Script()  # as ScriptRunner.initialize_scripts sets it up
        script.filename = SCRIPT
        script.is_txt2img, script.is_img2img, script.tabname, script.alwayson = True, False, "txt2img", True
        return script

    def engine(self, unet):
        caption = torch.randn(1, 24, CONTEXT)
        engine = SimpleNamespace(forge_objects=SimpleNamespace(unet=unet, vae=FakeVAE(), clip=SimpleNamespace(patcher=None)), text_processing_engine_qwen=lambda texts: [caption.clone()])
        return SimpleNamespace(sd_model=engine, extra_generation_params={})

    @staticmethod
    def picture(seed=1, size=64):
        return Image.fromarray(np.random.default_rng(seed).integers(0, 256, (size, size, 3), dtype=np.uint8))

    def test_adapter_files_are_found_by_name_or_by_header(self):
        self.write()
        for name in ("anima_edit.safetensors", "other.safetensors"):
            save_file({"weight": torch.zeros(2, 2)}, os.path.join(self.tmp.name, name))
        nested = Path(self.tmp.name) / "nested"
        nested.mkdir()
        write_adapter(str(nested / "snapref_nested.safetensors"), build())
        write_adapter(os.path.join(self.tmp.name, "anima_ref_kv.safetensors"), build())  # no "snapref" in the name: the header says it
        write_adapter(os.path.join(self.tmp.name, "unrelated.safetensors"), build())
        (Path(self.tmp.name) / "snapref_notes.txt").write_text("not a model")

        self.assertEqual(list(self.module.adapter_files()), ["anima_ref_kv.safetensors", "snapref_nested.safetensors", "snapref_test.safetensors"])
        self.assertTrue(all(Path(path).is_file() for path in self.module.adapter_files().values()))

    def test_ui_is_built_by_the_webui_runner(self):
        self.write()
        script = self.new_script()
        with gr.Blocks(), gr.Group():
            scripts.ScriptRunner().create_script_ui(script)

        self.assertEqual((script.args_from, script.args_to), (1, 19))
        self.assertEqual(script.name, "snapref")
        self.assertEqual([type(control).__name__ for control in script.controls], ["InputAccordionImpl", "Dropdown", "Radio", "Image", "Image", "Image", "Slider", "Slider", "Slider", "Radio", "Slider", "Textbox", "Slider", "Checkbox", "Checkbox", "Slider", "Radio", "Slider"])
        self.assertEqual([choice[0] if isinstance(choice, tuple) else choice for choice in script.controls[1].choices], ["snapref_test.safetensors"])  # tuples after processing
        self.assertEqual([field.label for field in script.infotext_fields], script.paste_field_names)
        self.assertEqual(len(set(script.paste_field_names)), len(script.paste_field_names))
        self.assertTrue(all(name.startswith("SnapRef") for name in script.paste_field_names))
        self.assertEqual((script.api_info.name, script.api_info.is_alwayson), ("snapref", True))

        with gr.Blocks(), gr.Group():  # the img2img tab builds it again
            script.is_txt2img, script.is_img2img = False, True
            scripts.ScriptRunner().create_script_ui(script)
        self.assertEqual(script.args_to - script.args_from, 18)

    def test_arms_a_cloned_unet_and_reuses_the_encoded_reference(self):
        self.write()
        script = self.new_script()
        unet = make_unet(build(), CPU)
        p = self.engine(unet)
        vae = p.sd_model.forge_objects.vae
        image = self.picture(size=256)  # 64 reference tokens against 40 target tokens: the reference is clearly visible in the result
        generator = torch.Generator().manual_seed(4)
        x, sigma = torch.randn(2, 16, 1, 8, 20, generator=generator), torch.full((2,), 0.7)
        context, negative = torch.randn(2, 24, CONTEXT, generator=generator), torch.randn(1, 24, CONTEXT, generator=generator)

        with mock.patch.object(memory_management, "load_model_gpu"):
            arm(script, p, image)
            armed = p.sd_model.forge_objects.unet
            self.assertIsNot(armed, unet)
            self.assertIs(armed.parent, unet)
            self.assertEqual(len(armed.model_options["conditioning_modifiers"]), 1)
            self.assertNotIn("conditioning_modifiers", unet.model_options)
            self.assertNotIn("sampler_post_cfg_function", armed.model_options)
            self.assertGreater(armed.extra_preserved_memory_during_sampling, 0)
            self.assertEqual(p.extra_generation_params["SnapRef Adapter"], "snapref_test.safetensors")
            self.assertEqual(p.extra_generation_params["SnapRef Reference"], "256x256")

            found = sample_step(armed, x, sigma, context, negative, 7.0)
            bare = armed.clone()  # the same armed patcher, told not to read the reference
            bare.model_options["transformer_options"][NO_REF_KEY] = True
            without = sample_step(bare, x, sigma, context, negative, 7.0)
            plain = sample_step(make_unet(build(), CPU), x, sigma, context, negative, 7.0)
            self.assertTrue(all(torch.isfinite(t).all() for t in found))
            self.assertGreater(rel(found[1], without[1]), 0.02)  # the reference reached the positive branch
            torch.testing.assert_close(found[2], without[2], rtol=1e-4, atol=1e-5)  # the negative branch reads no reference
            self.assertGreater(rel(without[2], plain[2]), 0.001)  # and carries the target LoRA
            self.assertEqual(vae.calls, 1)

            p.sd_model.forge_objects.unet = unet  # the WebUI resets forge_objects before every sampling pass
            arm(script, p, image)
            self.assertEqual(vae.calls, 1)  # same pictures and caption: the encoded reference is reused
            self.assertEqual(len(p.sd_model.forge_objects.unet.model_options["conditioning_modifiers"]), 1)

            p.sd_model.forge_objects.unet = unet
            arm(script, p, self.picture(seed=2, size=256))
            self.assertEqual(vae.calls, 2)  # another picture: encoded again

            script.post_sample(p, None)
            self.assertEqual(script.refs.adapter._cast, {})
            self.assertTrue(all(k.device.type == "cpu" for kv, _ in script.refs.cache.values() for k, _ in kv))

    def test_ref_guidance_is_wired_only_when_switched_on(self):
        self.write()
        script = self.new_script()
        unet = make_unet(build(), CPU)
        p = self.engine(unet)
        with mock.patch.object(memory_management, "load_model_gpu"):
            arm(script, p, self.picture(), ref_guidance_on=True, ref_guidance=3.0, correction="rescale", ref_end=0.8)
        armed = p.sd_model.forge_objects.unet
        self.assertEqual(len(armed.model_options["sampler_post_cfg_function"]), 1)
        self.assertEqual({key: p.extra_generation_params[key] for key in ("SnapRef Guidance", "SnapRef End", "SnapRef Correction")}, {"SnapRef Guidance": 3.0, "SnapRef End": 0.8, "SnapRef Correction": "rescale"})
        self.assertIs(p.extra_generation_params["SnapRef Uncond"], False)
        self.assertEqual(len(p.sd_model.forge_objects.unet.model_options["conditioning_modifiers"]), 1)

    def test_skips_with_a_message_when_it_cannot_run(self):
        self.write()
        script = self.new_script()
        unet = make_unet(build(), CPU)
        p = self.engine(unet)

        arm(script, p, self.picture(), enabled=False)  # switched off: nothing happens, nothing is logged
        self.assertIs(p.sd_model.forge_objects.unet, unet)
        self.assertIsNone(script.refs)

        for picture, changes, prefix in (
            (self.picture(), dict(adapter="missing.safetensors"), "Skipped: adapter 'missing.safetensors' not found"),
            (self.picture(), dict(mode="style"), "Skipped: mode 'style' is not supported"),  # one line, no traceback
            (None, {}, "Skipped: no reference picture"),
        ):
            with self.subTest(changes=changes), self.assertLogs("SnapRef", level="ERROR") as logs:
                arm(script, p, picture, **changes)
            self.assertEqual(len(logs.records), 1)
            self.assertTrue(logs.records[0].getMessage().startswith(prefix), logs.records[0].getMessage())
            self.assertIs(p.sd_model.forge_objects.unet, unet)
            self.assertIsNone(script.refs)

        (Path(self.tmp.name) / "snapref_broken.safetensors").write_bytes(b"not a safetensors file at all")  # offered by its name alone
        with self.assertLogs("SnapRef", level="ERROR") as logs:
            arm(script, p, self.picture(), adapter="snapref_broken.safetensors")
        self.assertEqual(len(logs.records), 1)
        self.assertTrue(logs.records[0].getMessage().startswith("Skipped: cannot read the adapter 'snapref_broken.safetensors'"), logs.records[0].getMessage())
        self.assertIs(p.sd_model.forge_objects.unet, unet)

        engine = p.sd_model
        p.sd_model = SimpleNamespace(forge_objects=SimpleNamespace(unet=SimpleNamespace(model=SimpleNamespace(diffusion_model=object()))))
        with self.assertLogs("SnapRef", level="ERROR"):
            arm(script, p, self.picture())
        p.sd_model = engine

        self.addCleanup(setattr, dynamic_args, "ref_latents", dynamic_args.ref_latents)
        dynamic_args.ref_latents = [torch.zeros(1, 16, 1, 4, 4)]  # Anima's own channel-concatenated references
        with self.assertLogs("SnapRef", level="ERROR"):
            arm(script, p, self.picture())
        self.assertIs(p.sd_model.forge_objects.unet, unet)


class CudaTests(TempAdapter):
    @unittest.skipIf(CUDA is None, "no CUDA device")
    def test_bfloat16_on_the_gpu(self):
        rig = Rig(self.path, CUDA, torch.bfloat16)
        mixed = sample_step(rig.armed(), rig.x, rig.sigma, rig.context, rig.negative, 7.0)
        self.assertTrue(all(torch.isfinite(t).all() for t in mixed))

        without = make_unet(rig.dm, CUDA)
        without.add_conditioning_modifier(core.make_modifier(rig.refs(True)))
        without.model_options["transformer_options"][NO_REF_KEY] = True
        base_negative = sample_step(without, rig.x, rig.sigma, rig.context, rig.negative, 7.0)[2]
        plain = sample_step(make_unet(build(CUDA, torch.bfloat16), CUDA), rig.x, rig.sigma, rig.context, rig.negative, 7.0)
        self.assertGreater(rel(mixed[1], plain[1]), 0.02)  # the positive rows read the reference
        self.assertLess(rel(mixed[2], base_negative), 0.05)  # the negative rows carry the LoRA only

        with unbatched_cond_uncond():
            separate = sample_step(rig.armed(), rig.x, rig.sigma, rig.context, rig.negative, 7.0)
        for together, apart in zip(mixed, separate):
            torch.testing.assert_close(together.float(), apart.float(), rtol=0, atol=0.05 * apart.float().abs().max())

    @unittest.skipIf(CUDA is None, "no CUDA device")
    def test_prepended_keys_through_the_machine_attention_backend(self):
        """head_dim 128, as the real model: the backend the WebUI starts with must accept K longer than Q."""
        if MACHINE_ATTENTION is forge_attention.attention_pytorch:
            self.skipTest("this machine's WebUI already uses the PyTorch backend")

        wide = build(CUDA, torch.bfloat16, blocks=2, channels=256, heads=2)
        write_adapter(self.path, wide)
        adapter = load_adapter(self.path)
        core.install(wide, adapter)
        generator = torch.Generator().manual_seed(6)
        x, sigma = torch.randn(2, 16, 1, 8, 20, generator=generator).to(CUDA, torch.bfloat16), torch.full((2,), 0.7, device=CUDA)
        context, negative = (torch.randn(2, 24, CONTEXT, generator=generator) * 0.5).to(CUDA, torch.bfloat16), (torch.randn(1, 24, CONTEXT, generator=generator) * 0.5).to(CUDA, torch.bfloat16)
        reference = torch.randn(1, 16, 1, 12, 8, generator=generator).to(CUDA, torch.bfloat16)

        outputs = []
        for backend in (MACHINE_ATTENTION, forge_attention.attention_pytorch):
            anima.attention_function = backend
            unet = make_unet(wide, CUDA)
            unet.add_conditioning_modifier(core.make_modifier(core.ReferenceSet(adapter, [reference], negative[:1], "cs", True)))
            outputs.append(sample_step(unet, x, sigma, context, negative, 1.0)[1].float())
        anima.attention_function = forge_attention.attention_pytorch

        self.assertTrue(torch.isfinite(outputs[0]).all())
        self.assertLess(rel(outputs[0], outputs[1]), 0.1)


if __name__ == "__main__":
    unittest.main()
