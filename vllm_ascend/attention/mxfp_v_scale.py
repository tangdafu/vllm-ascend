# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project

from collections.abc import Iterable, Iterator
from typing import Any
from weakref import proxy

import torch


def fill_mxfp_v_scale_cache(value_scale: torch.Tensor, value_scale_cache: torch.Tensor) -> None:
    """Broadcast V's static per-channel E8M0 scale over its whole paged cache.

    ``value_scale`` is the checkpoint's flat ``(num_kv_heads * head_dim,)``
    E8M0 byte vector, ``value_scale_cache`` the PA_NZ 6-D cache
    ``[num_blocks, num_kv_heads, head_dim // 16, block_size // 64, 16, 2]``.
    Reshaping the source to ``(num_kv_heads, head_dim // 16, 1, 16, 1)`` lines
    its channel axis up with the cache's fragment split and lets the block,
    token-group and even/odd axes broadcast. Head count and V head dim are
    read from the cache so a model whose V head dim differs from Q/K's stays
    correct. Fill the whole cache at allocation, then refill only newly
    assigned physical pages before attention. Hybrid Mamba groups can
    overwrite these bytes while they own a page; static checkpoint scales
    do not imply a permanent value in shared backing storage.
    """
    value_scale_cache.copy_(_scale_view(value_scale, value_scale_cache))


def _scale_view(scale: torch.Tensor, pages: torch.Tensor) -> torch.Tensor:
    return scale.view(1, pages.shape[1], pages.shape[2], 1, pages.shape[4], 1)


# TODO(vllm-project/vllm-ascend#24634): Remove the dense page refills once
# quant_flash_attn can consume the static per-channel scale directly.
class MXFPVScale:
    """Static calibration for one bound attention layer.

    Resolve device tensors from the layer so clearing its KV cache also releases
    the pages. Only the calibration snapshot survives a KV- or weights-only sleep.
    """

    shared_pages = True

    def __init__(self, layer: Any) -> None:
        self.layer = proxy(layer)
        self.value_scale_cpu = self.value_scale.detach().to(device="cpu", copy=True)

    @classmethod
    def bind(cls, layer: Any) -> None:
        if getattr(layer, "kv_sharing_target_layer_name", None):
            return
        state = cls(layer)
        fill_mxfp_v_scale_cache(state.value_scale, state.value_scale_cache)
        layer.mxfp_v_scale = state

    @property
    def value_scale(self) -> torch.Tensor:
        return self.layer.v_cache_scale

    @property
    def value_scale_cache(self) -> torch.Tensor:
        return self.layer.kv_cache[3]

    def refresh(self, kv_resident: bool) -> None:
        snapshot = self.value_scale.detach().to(device="cpu", copy=True)
        # Discarded dense weights may still be zero after a partial update.
        if bool((snapshot != 0).all()):
            self.value_scale_cpu = snapshot

    def restore_weights(self) -> None:
        """Dedicated scale banks can seed their parameters on a weights wake."""

    def restore_cache(self) -> None:
        pages = self.value_scale_cache
        fill_mxfp_v_scale_cache(self.value_scale_cpu.to(device=pages.device), pages)

    def refill_pages(self, indices: torch.Tensor) -> None:
        pages = self.value_scale_cache
        source = _scale_view(self.value_scale, pages)
        pages[indices] = source.expand(indices.numel(), *pages.shape[1:])


def bound_mxfp_v_scales(layers: Iterable[Any]) -> Iterator[MXFPVScale]:
    for layer in layers:
        state = getattr(layer, "mxfp_v_scale", None)
        if isinstance(state, MXFPVScale):
            yield state


class MXFPScalePages:
    """Shared packet layouts that need static V scales restored on block reuse."""

    def __init__(self, layers: Iterable[Any], num_blocks: int) -> None:
        self.num_blocks = num_blocks
        self.layouts: dict[tuple[torch.device, int], list[MXFPVScale]] = {}
        if num_blocks <= 0:
            return
        for state in bound_mxfp_v_scales(layers):
            if state.shared_pages:
                pages = state.value_scale_cache
                ratio, remainder = divmod(pages.shape[0], num_blocks)
                assert ratio > 0 and remainder == 0
                self.layouts.setdefault((pages.device, ratio), []).append(state)

    def validate(self, block_ids: list[int]) -> None:
        low, high = min(block_ids), max(block_ids)
        if low < 0 or high >= self.num_blocks:
            bad = low if low < 0 else high
            raise IndexError(f"C8 physical block ID out of range: {bad} (num_blocks={self.num_blocks})")

    def refill(self, block_ids: list[int]) -> None:
        for (device, ratio), states in self.layouts.items():
            indices = torch.tensor(block_ids, dtype=torch.long, device=device)
            if ratio != 1:
                indices = (indices[:, None] * ratio + torch.arange(ratio, device=device)).flatten()
            for state in states:
                state.refill_pages(indices)
