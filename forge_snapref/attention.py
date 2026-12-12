"""Attention over [K_reference_1 + b_1; ...; K_reference_n + b_n; K_target] for the SnapRef self-attention patch.

Ported unchanged from ArcAnima/SnapRef, comfyui_nodes/snapref/__init__.py (Apache-2.0).

strength and the per-reference weights are log-scale biases on the attention logits of the reference keys. They are
applied without materialising a mask: the keys are split into groups (target + bias-0 references, and every other
reference), each group runs the fused attention kernel with its log-sum-exp, and the groups are merged as a softmax
over all keys would (out = sum_g w_g e^lse_g o_g / sum_g w_g e^lse_g). Where the fused kernels are unavailable (CPU,
fp32) the masked SDPA is used instead.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def _lse_attention(q, k, v):
    """Fused attention with its log-sum-exp. q, k, v [B, H, S, D] -> out [B, H, S, D] (float32), lse [B, H, S, 1]."""
    if not (q.is_cuda and q.dtype in (torch.float16, torch.bfloat16)):
        raise RuntimeError("no fused kernel")

    try:
        out, lse = torch.ops.aten._scaled_dot_product_flash_attention(q, k, v, 0.0, False, False)[:2]
    except (RuntimeError, AttributeError):  # e.g. a torch build without the flash kernel
        out, lse = torch.ops.aten._scaled_dot_product_efficient_attention(q, k, v, None, True, 0.0, False)[:2]

    return out.float(), lse.float()[..., : q.shape[2], None]


def _masked_attention(q, k_t, v_t, kv_ref, sizes, biases, rows=None, row_biases=None):
    """Reference implementation (and fallback) of _weighted_attention: SDPA with an additive key mask.

    rows: only these batch rows read the reference; row_biases: extra log bias per row in rows.
    q, k_t, v_t [B, S, H, D]; kv_ref the concatenated reference (k, v) [1, sum(sizes), H, D]. Returns [B, S, H * D].
    Off CUDA the mask holds no -inf: MPS returns NaN (a black image) for -inf in an additive mask, although no query
    row is ever fully masked here. So off CUDA the keys are not padded, and rows that do not read the reference run as
    a separate plain call over the target keys. On CUDA nothing changes: keys are padded to a multiple of 16 (aligned
    mask rows for the memory-efficient kernel) and masked with -inf."""
    B, S, H, D = q.shape
    if rows is not None and not q.is_cuda:
        rows = list(rows)
        others = [r for r in range(B) if r not in rows]
        if others:
            out = q.new_empty(B, S, H * D)
            if rows:
                sel = torch.as_tensor(rows, device=q.device)
                out[sel] = _masked_attention(q[sel], k_t[sel], v_t[sel], kv_ref, sizes, biases, list(range(len(rows))), row_biases)

            o = torch.as_tensor(others, device=q.device)
            plain = F.scaled_dot_product_attention(q[o].transpose(1, 2), k_t[o].transpose(1, 2), v_t[o].transpose(1, 2))
            out[o] = plain.transpose(1, 2).reshape(len(others), S, H * D)

            return out

    k_r, v_r = kv_ref
    k = torch.cat([k_r.expand(B, *k_r.shape[1:]).to(q.dtype), k_t], dim=1).transpose(1, 2)
    v = torch.cat([v_r.expand(B, *v_r.shape[1:]).to(q.dtype), v_t], dim=1).transpose(1, 2)
    n = k.shape[2]
    pad = (-n) % 16 if q.is_cuda else 0
    if pad:
        k, v = F.pad(k, (0, 0, 0, pad)), F.pad(v, (0, 0, 0, pad))

    mask = torch.zeros(B if rows is not None else 1, 1, 1, n + pad, device=q.device, dtype=q.dtype)
    start = 0
    for size, bias in zip(sizes, biases):
        mask[..., start : start + size] = bias
        start += size

    if rows is not None:
        selected = torch.zeros(B, device=q.device, dtype=torch.bool)
        selected[rows] = True
        mask[~selected, ..., :start] = float("-inf")
        if row_biases is not None:
            mask[rows, ..., :start] += torch.as_tensor(row_biases, device=q.device, dtype=q.dtype).view(-1, 1, 1, 1)

    if pad:
        mask[..., n:] = float("-inf")

    out = F.scaled_dot_product_attention(q.transpose(1, 2), k, v, attn_mask=mask.expand(B, H, S, n + pad))

    return out.transpose(1, 2).reshape(B, S, H * D)


def _merge(parts, fallback):
    """Merge attention groups by their log-sum-exp: out = sum_g e^(lse_g + b_g - m) o_g / sum_g e^(lse_g + b_g - m).
    parts: [(bias, out [B, H, S, D] float32 or float per row, lse [B, H, S, 1])]. A RuntimeError from the fused
    kernel (CPU, fp32, unsupported shape) hands over to the masked fallback."""
    try:
        m = torch.stack([(lse + b).expand_as(parts[0][2]) for b, _, lse in parts]).amax(dim=0)
        num, den = 0.0, 0.0
        for b, out, lse in parts:
            w = torch.exp(lse + b - m)
            num = num + w * out
            den = den + w

        return num / den
    except RuntimeError:
        return fallback()


def _weighted_attention(q, k_t, v_t, kv_ref, sizes, biases):
    """softmax over [K_ref_1 + b_1; ...; K_ref_n + b_n; K_t] for every row of the batch. q, k_t, v_t [B, S, H, D];
    kv_ref the concatenated reference (k, v) [1, sum(sizes), H, D]. Returns [B, S, H * D]."""
    k_r, v_r = kv_ref
    B, S, H, D = q.shape
    kr = k_r.expand(B, *k_r.shape[1:]).to(q.dtype)
    vr = v_r.expand(B, *v_r.shape[1:]).to(q.dtype)
    starts = [sum(sizes[:i]) for i in range(len(sizes))]

    def span(t, i):
        return t[:, starts[i] : starts[i] + sizes[i]]

    zero = [i for i, b in enumerate(biases) if b == 0.0]
    groups = [(0.0, torch.cat([span(kr, i) for i in zero] + [k_t], dim=1), torch.cat([span(vr, i) for i in zero] + [v_t], dim=1))]
    groups += [(biases[i], span(kr, i), span(vr, i)) for i in range(len(sizes)) if biases[i] != 0.0]
    qh = q.transpose(1, 2)
    try:
        parts = [(b, *_lse_attention(qh, kk.transpose(1, 2), vv.transpose(1, 2))) for b, kk, vv in groups]
    except RuntimeError:  # CPU / fp32 / no fused kernel: one masked SDPA over all keys
        return _masked_attention(q, k_t, v_t, kv_ref, sizes, biases)

    out = _merge(parts, lambda: _masked_attention(q, k_t, v_t, kv_ref, sizes, biases)).to(q.dtype)

    return out.transpose(1, 2).reshape(B, S, H * D)


def _rows_attention(q, k_t, v_t, kv_ref, sizes, biases, rows, row_biases=None):
    """One call for a batch where only some rows read the reference (cond reads it, uncond does not): plain attention
    over the target keys for every row, plus the reference groups merged by log-sum-exp into the rows that read them.
    Rows without the reference get exactly the plain attention. row_biases: optional extra log bias per selected row,
    added to every reference group of that row (Fidelity: uncond rows at log(1 - f)). Returns [B, S, H * D]."""
    B, S, H, D = q.shape
    qh, kt, vt = q.transpose(1, 2), k_t.transpose(1, 2), v_t.transpose(1, 2)
    sel = torch.as_tensor(rows, device=q.device)
    k_r, v_r = kv_ref
    starts = [sum(sizes[:i]) for i in range(len(sizes))]
    n = len(rows)

    def fallback():
        return _masked_attention(q, k_t, v_t, kv_ref, sizes, biases, rows, row_biases)

    try:
        out_t, lse_t = _lse_attention(qh, kt, vt)
        qs = qh.index_select(0, sel)
        parts = [(0.0, out_t.index_select(0, sel), lse_t.index_select(0, sel))]
        for i, b in enumerate(biases):
            kr = k_r[:, starts[i] : starts[i] + sizes[i]].expand(n, -1, -1, -1).to(q.dtype).transpose(1, 2)
            vr = v_r[:, starts[i] : starts[i] + sizes[i]].expand(n, -1, -1, -1).to(q.dtype).transpose(1, 2)
            parts.append((b, *_lse_attention(qs, kr, vr)))
    except RuntimeError:
        return fallback()

    if row_biases is not None:
        extra = torch.as_tensor(row_biases, device=q.device, dtype=torch.float32).view(-1, 1, 1, 1)
        parts = [parts[0]] + [(b + extra, o, lse) for b, o, lse in parts[1:]]  # the target group stays at 0

    out = out_t.clone()
    out.index_copy_(0, sel, _merge(parts, fallback).to(out_t.dtype))

    return out.to(q.dtype).transpose(1, 2).reshape(B, S, H * D)
