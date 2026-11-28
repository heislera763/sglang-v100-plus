"""Fused single-pass SM70 Volta WMMA paged E4M3 indexer scorer (zero FP16 unpack buffer)."""

import torch

from sglang.kernels.jit.utils import cache_once, load_jit


@cache_once
def _module():
    return load_jit(
        "sm70_fused_paged_indexer",
        cuda_files=["attention/sm70_fused_paged_indexer.cuh"],
        cuda_wrappers=[("run", "sm70_fused_paged_indexer_run")],
    )


def sm70_fused_paged_indexer_supported(
    q: torch.Tensor,
    cache: torch.Tensor,
    weights: torch.Tensor,
    lengths: torch.Tensor,
    table: torch.Tensor,
    cache_page: int,
    table_page: int = 1,
    key_stride: int = 1,
) -> bool:
    if not (
        q.is_cuda
        and cache.is_cuda
        and weights.is_cuda
        and lengths.is_cuda
        and table.is_cuda
        and q.device == cache.device == weights.device == lengths.device == table.device
        and q.ndim == 3
        and q.shape[1] in (16, 32, 64)
        and q.shape[2] == 128
        and q.dtype in (torch.float8_e4m3fn, torch.float16)
        and (
            not q.is_contiguous()
            or q.data_ptr() % (4 if q.dtype == torch.float8_e4m3fn else 8) == 0
        )
        and weights.dtype == torch.float32
        and lengths.dtype == torch.int32
        and table.dtype == torch.int32
        and table.ndim == 1
        and cache.dtype in (torch.uint8, torch.float8_e4m3fn)
        and (cache.ndim == 2 or cache.is_contiguous())
        and cache.stride(-1) == 1
        and cache.data_ptr() % 4 == 0
        and cache.stride(0) % 4 == 0
        and cache_page > 0
        and table_page > 0
        and key_stride > 0
        and cache.stride(0) >= cache_page * 132
    ):
        return False
    return torch.cuda.get_device_capability(q.device) == (7, 0)


def fused_shared_paged_scores_sm70(
    q: torch.Tensor,
    cache: torch.Tensor,
    weights: torch.Tensor,
    lengths: torch.Tensor,
    table: torch.Tensor,
    width: int,
    *,
    cache_page: int,
    table_page: int,
    key_stride: int,
    rows_per_block: int | None = None,
) -> torch.Tensor:
    """Fused E4M3 paged unpack + Volta WMMA scoring with zero FP16 key intermediate."""
    rows, heads, _ = q.shape
    out = torch.empty((rows, width), dtype=torch.float32, device=q.device)
    if rows == 0 or width == 0:
        return out
    q_c = q.contiguous()
    w_c = weights.reshape(rows, heads).contiguous()
    l_c = lengths.reshape(rows).contiguous()
    t_c = table.contiguous()
    cache_u8 = cache.view(torch.uint8)
    if rows_per_block is None:
        # Small widths (e.g. 8K ctx = 2048 pooled keys -> 32 key tiles) need more CTAs
        # across row groups to saturate all 80 Volta SMs; large widths maximize key reuse
        # of the register-cached E4M3 key fragments up to 64 query rows per CTA.
        if rows <= 8:
            rows_per_block = 2 if width <= 4096 else rows
        else:
            k_tiles = (width + 63) // 64
            min_row_blocks = max(1, (320 + k_tiles - 1) // k_tiles)
            max_rpb = max(4, (rows + min_row_blocks - 1) // min_row_blocks)
            rows_per_block = min(64, max(4, (max_rpb // 4) * 4))
    _module().run(
        q_c.view(torch.uint8) if q_c.dtype == torch.float8_e4m3fn else q_c,
        cache_u8,
        w_c,
        l_c,
        t_c,
        out,
        int(cache_u8.stride(0)),
        int(rows_per_block),
        int(cache_page),
        int(table_page),
        int(key_stride),
        1 if q_c.dtype == torch.float8_e4m3fn else 0,
    )
    return out
