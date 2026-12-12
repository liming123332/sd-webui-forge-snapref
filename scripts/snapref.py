"""SnapRef for Forge Neo: one-picture character reference for Anima, as an always-visible accordion in txt2img / img2img.

Give Anima a picture of a character and write only the scene: hair, eyes and outfit come from the reference and follow
the new pose. Port of the ComfyUI node ArcAnima/SnapRef (Apache-2.0); the model work is in forge_snapref/.

On every sampling pass the script encodes the reference pictures, clones the live UnetPatcher with a conditioning
modifier that hands the sampler a model reading the cached reference K/V, and replaces p.sd_model.forge_objects.unet
with it for this pass (the WebUI resets forge_objects before every pass). The device copies of the K/V and LoRA
weights are released when the samples are made (post_sample), before the VAE decode.
"""

from __future__ import annotations

import hashlib
import logging
import math
import os
import sys

import gradio as gr
import torch

from modules import scripts, shared
from modules.infotext_utils import PasteField
from modules.ui_components import InputAccordion

EXTENSION_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if EXTENSION_ROOT not in sys.path:
    sys.path.append(EXTENSION_ROOT)  # last, so that nothing in this folder can shadow a module of the WebUI or of Python

from forge_snapref import core, images  # noqa: E402
from forge_snapref.adapter import is_adapter, load_adapter  # noqa: E402

logger = logging.getLogger("SnapRef")

MODES = ("cs", "char")
LAYOUTS = ("separate", "stitch")
CORRECTIONS = ("apg", "rescale", "none")


class SnapRefError(Exception):
    """A reference that cannot be used; reported without a traceback and the generation goes on without SnapRef."""


def adapter_files() -> dict:
    """SnapRef adapters in the LoRA folders by file name: a name with "snapref" in it, or any safetensors whose header
    says anima_ref_kv/1."""
    folders = [getattr(shared.cmd_opts, "lora_dir", None), *getattr(shared.cmd_opts, "lora_dirs", [])]
    found = {}
    for folder in folders:
        if not folder or not os.path.isdir(folder):
            continue

        for path in shared.walk_files(folder, allowed_extensions=[".safetensors"]):
            name = os.path.basename(path)
            if name not in found and ("snapref" in name.lower() or ("anima" in name.lower() and is_adapter(path))):
                found[name] = path

    return dict(sorted(found.items(), key=lambda item: shared.natural_sort_key(item[0])))


def image_key(image) -> str:
    return hashlib.sha256(image.convert("RGB").tobytes()).hexdigest()


class Script(scripts.Script):
    sorting_priority = 166

    def __init__(self):
        self.refs = None  # the ReferenceSet of the current settings; its K/V stay parked on the CPU between runs
        self.key = None  # the inputs self.refs was built from

    def title(self):
        return "SnapRef"

    def show(self, is_img2img):
        return scripts.AlwaysVisible

    def ui(self, is_img2img):
        adapters = list(adapter_files()) or ["none"]
        with InputAccordion(False, label="SnapRef 角色参考 / Character Reference") as enabled:
            gr.Markdown(
                "给 Anima 一张角色图，提示词只写场景（姿势、地点、光线）：发色、瞳色、服装来自参考图。"
                "`cs` 模式连画风也取自参考图；`char` 模式的画风由底模和提示词决定。"
                "适配器不是普通 LoRA，只能在这里用，不要写成 `<lora:...>`。"
            )
            with gr.Row():
                with gr.Column(scale=3):
                    adapter = gr.Dropdown(
                        label="适配器 Adapter",
                        choices=adapters,
                        value=adapters[0],
                        elem_id=self.elem_id("adapter"),
                        info="models/Lora 里名字含 snapref 的 .safetensors（例如 snapref_v2a.safetensors）",
                    )
                    mode = gr.Radio(
                        label="模式 Mode",
                        choices=list(MODES),
                        value="cs",
                        elem_id=self.elem_id("mode"),
                        info="cs = 角色 + 画风；char = 只要角色，把画师写进提示词",
                    )
                    strength = gr.Slider(
                        label="强度 Strength",
                        minimum=0.0,
                        maximum=2.0,
                        value=1.0,
                        step=0.05,
                        elem_id=self.elem_id("strength"),
                        info="每张参考图算多少：1 = 训练时的权重，0 = 关闭，2 = 两倍",
                    )
                    fidelity = gr.Slider(
                        label="保真度 Fidelity",
                        minimum=0.0,
                        value=1.0,
                        maximum=1.0,
                        step=0.05,
                        elem_id=self.elem_id("fidelity"),
                        info="1 = 保留参考图的全部细节；调低则更听从提示词（约慢 12%）。下面两个开关打开时无效",
                    )
                with gr.Column(scale=2):
                    image = gr.Image(
                        label="参考图 Reference",
                        type="pil",
                        sources=["upload", "clipboard"],
                        height=300,
                        elem_id=self.elem_id("image"),
                    )
            with gr.Row():
                image_2 = gr.Image(label="参考图 2（可选，同一角色）", type="pil", sources=["upload", "clipboard"], height=240, elem_id=self.elem_id("image_2"))
                image_3 = gr.Image(label="参考图 3（可选，同一角色）", type="pil", sources=["upload", "clipboard"], height=240, elem_id=self.elem_id("image_3"))
            gr.Markdown("多张参考图请放**同一个角色**，例如一张半身照（管脸）加一张全身照（管服装）。")
            with gr.Row():
                weight_2 = gr.Slider(label="参考图 2 权重", minimum=0.0, maximum=2.0, value=1.0, step=0.05, elem_id=self.elem_id("weight_2"), info="0 = 不用这张")
                weight_3 = gr.Slider(label="参考图 3 权重", minimum=0.0, maximum=2.0, value=1.0, step=0.05, elem_id=self.elem_id("weight_3"), info="0 = 不用这张")
            with gr.Row():
                layout = gr.Radio(
                    label="多图布局 Layout",
                    choices=list(LAYOUTS),
                    value="separate",
                    elem_id=self.elem_id("layout"),
                    info="separate = 每张单独编码（更清晰，图多更慢）；stitch = 拼成一张（和一张一样快）",
                )
                ref_megapixels = gr.Slider(
                    label="参考分辨率 Reference MP",
                    minimum=0.25,
                    maximum=2.0,
                    value=1.0,
                    step=0.05,
                    elem_id=self.elem_id("ref_megapixels"),
                    info="参考图大于这个面积时会等比缩小；训练时不超过 1.0",
                )
            ref_caption = gr.Textbox(
                label="参考描述 Ref caption",
                value="",
                placeholder="可选：参考图的外观标签（性别、solo、发色、瞳色、服装）；不要写角色名或画师",
                elem_id=self.elem_id("ref_caption"),
            )
            ref_in_uncond = gr.Checkbox(label="负面分支也读参考 ref_in_uncond", value=False, elem_id=self.elem_id("ref_in_uncond"), info="关闭（训练默认）时只有正向分支读参考；打开后更弱、更听从提示词")
            with gr.Accordion("高级 Advanced", open=False):
                ref_guidance_on = gr.Checkbox(label="参考引导 ref_guidance（每步多一次模型前向）", value=False, elem_id=self.elem_id("ref_guidance_on"))
                with gr.Row():
                    ref_guidance = gr.Slider(label="参考引导强度", minimum=0.0, maximum=15.0, value=4.5, step=0.1, elem_id=self.elem_id("ref_guidance"), info="与 CFG 相当：等于 CFG 时和不开一样（外加颜色修正），更大约束更强")
                    ref_end = gr.Slider(label="作用终点 ref_end", minimum=0.0, maximum=1.0, value=1.0, step=0.01, elem_id=self.elem_id("ref_end"), info="去噪进度到此为止；约 0.6 更快")
                correction = gr.Radio(label="颜色修正 Correction", choices=list(CORRECTIONS), value="apg", elem_id=self.elem_id("correction"), info="参考引导打开时防止颜色跑偏")

        fields = {
            "SnapRef": enabled,
            "SnapRef Adapter": adapter,
            "SnapRef Mode": mode,
            "SnapRef Strength": strength,
            "SnapRef Weight 2": weight_2,
            "SnapRef Weight 3": weight_3,
            "SnapRef Layout": layout,
            "SnapRef MP": ref_megapixels,
            "SnapRef Caption": ref_caption,
            "SnapRef Fidelity": fidelity,
            "SnapRef Uncond": ref_in_uncond,
            "SnapRef Guidance On": ref_guidance_on,
            "SnapRef Guidance": ref_guidance,
            "SnapRef End": ref_end,
            "SnapRef Correction": correction,
        }
        self.infotext_fields = [PasteField(component, name) for name, component in fields.items()]
        self.paste_field_names = list(fields)

        # the order is the argument order of process_before_every_sampling
        return [
            enabled, adapter, mode, image, image_2, image_3, strength, weight_2, weight_3, layout, ref_megapixels,
            ref_caption, fidelity, ref_in_uncond, ref_guidance_on, ref_guidance, correction, ref_end,
        ]

    def _reference_set(self, p, key, pictures, weights, layout, ref_megapixels, ref_caption, adapter, mode, in_uncond, fidelity):
        """The ReferenceSet of these inputs, reused while they stay the same (the K/V of a previous pass or run are
        then still valid); encodes the pictures and the caption when they changed."""
        if self.refs is not None and self.key == key:
            return self.refs, None

        vae = p.sd_model.forge_objects.vae
        latents, info = images.prepare(vae, pictures, weights, ref_megapixels, layout)
        if not latents:
            raise SnapRefError("every reference picture has weight 0")

        from backend import memory_management

        memory_management.load_model_gpu(p.sd_model.forge_objects.clip.patcher)
        cond = p.sd_model.text_processing_engine_qwen([ref_caption.strip()])[0]

        uncond_bias = None if fidelity >= 1.0 or in_uncond else math.log(max(1.0 - float(fidelity), 1e-6))
        self.refs = core.ReferenceSet(adapter, latents, cond, mode, in_uncond, [weight for weight, _ in info], uncond_bias)
        self.key = key

        return self.refs, info

    def process_before_every_sampling(self, p, enabled, adapter, mode, image, image_2, image_3, strength, weight_2, weight_3, layout, ref_megapixels, ref_caption, fidelity, ref_in_uncond, ref_guidance_on, ref_guidance, correction, ref_end, **kwargs):
        if not enabled:
            self.refs = None
            self.key = None
            return

        try:
            unet = p.sd_model.forge_objects.unet
            from backend.nn.anima import Anima

            dm = getattr(getattr(unet, "model", None), "diffusion_model", None)
            if not isinstance(dm, Anima):
                raise SnapRefError("the active checkpoint is not Anima")

            from backend.args import dynamic_args

            if dynamic_args.ref_latents:  # Anima's own references travel in the latent channels; the reference stream has no such input
                raise SnapRefError("Anima's own reference latents are active (the [Anima] Enable Reference option with an img2img init image, or Image Stitch); SnapRef cannot be combined with them.")

            pictures = [(images.to_tensor(pic), image_key(pic)) for pic in (image, image_2, image_3) if pic is not None]
            if not pictures:
                raise SnapRefError("no reference picture")

            path = adapter_files().get(adapter)
            if not path:
                raise SnapRefError(f"adapter '{adapter}' not found in the LoRA folders; put e.g. snapref_v2a.safetensors there")

            try:
                model = load_adapter(path)
                model.check_mode(mode, adapter)
                core.install(dm, model)
            except ValueError as exc:  # not an adapter, an unsupported mode, or blocks that do not fit the model
                raise SnapRefError(str(exc).removeprefix("SnapRef: ")) from None
            except Exception as exc:  # noqa: BLE001 - a damaged file: one line in the console, the generation goes on
                raise SnapRefError(f"cannot read the adapter '{adapter}': {exc}") from None

            weights = [float(strength) * w for w in (1.0, float(weight_2), float(weight_3))]
            in_uncond = bool(ref_in_uncond or ref_guidance_on)
            key = (
                path, os.path.getmtime(path), mode, layout, float(ref_megapixels), ref_caption.strip(), in_uncond, round(float(fidelity), 6),
                tuple((digest, round(w, 6)) for (_, digest), w in zip(pictures, weights)),
            )
            refs, info = self._reference_set(p, key, [pixels for pixels, _ in pictures], weights, layout, float(ref_megapixels), ref_caption, model, mode, in_uncond, float(fidelity))

            dtype = getattr(unet.model, "computation_dtype", torch.float32)
            reserved = refs.reserved_bytes(dm, dtype)
            if info is not None:  # first pass with these settings
                logger.info(f"{adapter} step {model.meta.get('step')}, reference {', '.join(f'{w}x{h} ({weight:g})' for weight, (w, h) in info)}, mode {mode}, strength {float(strength):g}, fidelity {float(fidelity):g}, ref_guidance {float(ref_guidance) if ref_guidance_on else 'off'}; K/V and LoRA take about {reserved / 2**30:.2f} GB of VRAM")

            if hasattr(unet.model, "_forge_compiled_model"):
                logger.warning("The diffusion model is compiled (sd_forge_compile); SnapRef's hooks may be skipped there. Pick 'Disable' in the Compile panel if the result ignores the reference.")

            unet = unet.clone()
            unet.add_conditioning_modifier(core.make_modifier(refs))
            unet.add_extra_preserved_memory_during_sampling(reserved)
            if ref_guidance_on:
                unet.set_model_sampler_post_cfg_function(core.make_ref_guidance(float(ref_guidance), correction, float(ref_end)))

            p.sd_model.forge_objects.unet = unet
            p.extra_generation_params.update({"SnapRef Adapter": adapter, "SnapRef Mode": mode, "SnapRef Strength": round(float(strength), 3)})
            p.extra_generation_params.update({"SnapRef Weight 2": round(float(weight_2), 3), "SnapRef Weight 3": round(float(weight_3), 3), "SnapRef Layout": layout, "SnapRef MP": round(float(ref_megapixels), 3)})
            p.extra_generation_params.update({"SnapRef Caption": ref_caption.strip(), "SnapRef Fidelity": round(float(fidelity), 3), "SnapRef Uncond": bool(ref_in_uncond), "SnapRef Reference": " + ".join(f"{w}x{h}" for _, (w, h) in (info or self._sizes(refs)))})
            if ref_guidance_on:
                p.extra_generation_params.update({"SnapRef Guidance On": True, "SnapRef Guidance": round(float(ref_guidance), 3), "SnapRef End": round(float(ref_end), 3), "SnapRef Correction": correction})

        except SnapRefError as exc:
            self.refs = None
            self.key = None
            logger.error(f"Skipped: {exc}")

    @staticmethod
    def _sizes(refs):
        return [(1.0, (0, 0))] * len(refs.ref_latents)

    def post_sample(self, p, ps, *args):
        self._release()
        samples = getattr(ps, "samples", None)
        if self.refs is not None and isinstance(samples, torch.Tensor) and not torch.isfinite(samples).all():
            logger.warning(
                "The sampled latent contains NaN (a black image): the attention backend overflowed on this adapter's "
                "attention. Switch the attention backend from SageAttention to PyTorch, or lower the reference strength."
            )

    def postprocess(self, p, processed, *args):
        self._release()

    def _release(self):
        if self.refs is not None:
            self.refs.release()
