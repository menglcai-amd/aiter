# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""get_rope YaRN: rope_scaling["truncate"] controls the correction range.

The reference is the HF transformers YaRN formula. The modules are built on the
CPU, so these run without a GPU.
"""

import math

import pytest
from conftest import requires_built_aiter

requires_built_aiter()

import torch

from aiter.rotary_embedding import get_rope

# gpt-oss rope_scaling, without "truncate"
GPT_OSS_YARN = {
    "rope_type": "yarn",
    "factor": 32.0,
    "beta_fast": 32.0,
    "beta_slow": 1.0,
    "original_max_position_embeddings": 4096,
}
HEAD_SIZE = 64
BASE = 150000


def _ref_inv_freq(dim, base, factor, orig_max_pos, beta_fast, beta_slow, truncate):
    def correction_dim(num_rotations):
        return (dim * math.log(orig_max_pos / (num_rotations * 2 * math.pi))) / (
            2 * math.log(base)
        )

    low, high = correction_dim(beta_fast), correction_dim(beta_slow)
    if truncate:
        low, high = math.floor(low), math.ceil(high)
    low, high = max(low, 0), min(high, dim - 1)
    pos_freqs = base ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim)
    ramp = ((torch.arange(dim // 2, dtype=torch.float32) - low) / (high - low)).clamp(
        0, 1
    )
    extrapolation = 1 - ramp
    return (1.0 / (factor * pos_freqs)) * (1 - extrapolation) + (
        1.0 / pos_freqs
    ) * extrapolation


@pytest.mark.parametrize("truncate", [False, True, None])
def test_yarn_truncate(truncate):
    rope_scaling = dict(GPT_OSS_YARN)
    if truncate is not None:
        rope_scaling["truncate"] = truncate
    rope = get_rope(
        HEAD_SIZE, HEAD_SIZE, 131072, BASE, True, rope_scaling, torch.float32
    )
    expected = _ref_inv_freq(
        HEAD_SIZE, BASE, 32.0, 4096, 32.0, 1.0, truncate is not False
    )
    torch.testing.assert_close(
        rope._compute_inv_freq(rope.scaling_factor).cpu(),
        expected,
        rtol=1e-6,
        atol=0,
    )
