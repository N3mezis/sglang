import sys

import pytest
import torch
import torch.nn.functional as F

from sglang.kernels.arch import current_arch
from sglang.kernels.ops.gemm import hc_mix
from sglang.kernels.ops.gemm.hc_mix import (
    _FUSED_MIX_MAX_ROWS,
    _pick_block_k,
    fused_hc_mix,
    fused_hc_mix_supported,
)
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=30, stage="base-b-kernel-unit", runner_config="4-gpu-b200")

HC_COUNT = 4
HIDDEN_SIZE = 2560
LOWRANK = 320


def _reference_mix(
    hyper_input_normed: torch.Tensor,
    w_down: torch.Tensor,
    w_up: torch.Tensor,
    hc: int,
    hs: int,
    compute_dtype: torch.dtype = torch.float64,
) -> torch.Tensor:
    """Mirrors GatedResidual._mix_compute in hyperconnection.py."""
    x = hyper_input_normed.to(compute_dtype)
    t = F.silu(F.linear(x, w_down.to(compute_dtype)) / hc)
    u = torch.sigmoid(F.linear(t, w_up.to(compute_dtype)))
    return (u.unflatten(-1, (hc, hs)) * x.unflatten(-1, (hc, hs))).mean(dim=-2)


def _make_inputs(num_tokens: int, dtype: torch.dtype):
    torch.manual_seed(0)
    x = torch.randn(num_tokens, HC_COUNT * HIDDEN_SIZE, dtype=dtype, device="cuda")
    w_down = (
        torch.randn(LOWRANK, HC_COUNT * HIDDEN_SIZE, dtype=dtype, device="cuda") * 0.02
    )
    w_up = (
        torch.randn(HC_COUNT * HIDDEN_SIZE, LOWRANK, dtype=dtype, device="cuda") * 0.02
    )
    return x, w_down, w_up


_TOLERANCES = {
    torch.bfloat16: dict(rtol=1e-2, atol=5e-3),
    torch.float16: dict(rtol=2e-3, atol=1e-3),
}


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("num_tokens", [1, 4, 7, _FUSED_MIX_MAX_ROWS])
def test_fused_hc_mix_matches_reference(dtype, num_tokens):
    x, w_down, w_up = _make_inputs(num_tokens, dtype)
    assert fused_hc_mix_supported(x, w_down, w_up)
    out = fused_hc_mix(x, w_down, w_up, HC_COUNT, HIDDEN_SIZE)
    ref = _reference_mix(x, w_down, w_up, HC_COUNT, HIDDEN_SIZE)
    torch.testing.assert_close(out.to(torch.float64), ref, **_TOLERANCES[dtype])


def test_fused_hc_mix_no_less_accurate_than_eager():
    """The fused kernel (fp32 accumulation throughout) must not be farther
    from the fp64 reference than the eager bf16 chain it replaces."""
    x, w_down, w_up = _make_inputs(8, torch.bfloat16)
    ref = _reference_mix(x, w_down, w_up, HC_COUNT, HIDDEN_SIZE)
    fused = fused_hc_mix(x, w_down, w_up, HC_COUNT, HIDDEN_SIZE)
    eager = _reference_mix(
        x, w_down, w_up, HC_COUNT, HIDDEN_SIZE, compute_dtype=torch.bfloat16
    )
    fused_err = (fused.to(torch.float64) - ref).abs().max()
    eager_err = (eager.to(torch.float64) - ref).abs().max()
    assert fused_err <= eager_err * 1.5 + 1e-6


def test_fused_hc_mix_gate_rejects_prefill_rows():
    x, w_down, w_up = _make_inputs(_FUSED_MIX_MAX_ROWS + 1, torch.bfloat16)
    assert not fused_hc_mix_supported(x, w_down, w_up)


# Shared memory per CTA of the compiled kernel on an RTX 5070 Ti (T152541).
_CTA_SMEM = {256: 51200, 128: 43008}.__getitem__


def test_block_k_keeps_256_where_it_leaves_half_the_sm():
    assert _pick_block_k(233472, _CTA_SMEM) == 256  # H100: 228 KB per SM


def test_block_k_drops_to_128_on_a_100kb_sm():
    assert _pick_block_k(102400, _CTA_SMEM) == 128  # RTX 5070 Ti / 4090 / L4


def test_block_k_boundary_counts_the_reserved_kib():
    # Exactly half free with the driver's 1 KiB per CTA keeps 256; one byte less must not
    # (a rule without the reserve, or with another fraction, fails one side).
    fits = 2 * (51200 + 1024)
    assert _pick_block_k(fits, _CTA_SMEM) == 256
    assert _pick_block_k(fits - 2, _CTA_SMEM) == 128


def test_block_k_on_this_gpu_matches_its_compiled_kernel():
    x, w_down, w_up = _make_inputs(1, torch.bfloat16)
    hc_mix._block_k_cache.clear()
    fused_hc_mix(x, w_down, w_up, HC_COUNT, HIDDEN_SIZE)
    (chosen,) = hc_mix._block_k_cache.values()
    seen = {}
    real = hc_mix._pick_block_k

    def record(smem_per_sm, cta_smem):
        seen.update({b: cta_smem(b) for b in hc_mix._BLOCK_K_CHOICES})
        return real(smem_per_sm, cta_smem)

    hc_mix._block_k_cache.clear()
    hc_mix._pick_block_k = record
    try:
        fused_hc_mix(x, w_down, w_up, HC_COUNT, HIDDEN_SIZE)
    finally:
        hc_mix._pick_block_k = real
    assert seen and all(v > 0 for v in seen.values()), seen
    assert chosen == real(current_arch().smem_per_sm, seen.__getitem__)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
