# SPDX-License-Identifier: Apache-2.0
"""Host-side encoding of sampling parameters for prepared graphs."""


def graph_top_p(top_p):
    """Encode the smallest nonempty nucleus for a positive-normal FP32 graph input.

    The largest probability is at least 1 / vocabulary_size, so zero and any
    subnormal mass retain exactly the same maximum-probability tokens and ties.
    """
    return max(top_p, float.fromhex("0x1p-126"))
