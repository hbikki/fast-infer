# SPDX-License-Identifier: Apache-2.0
"""fast-infer ops.

For now there is only one op: ``fast_fp8_moe``. This package marker
just exposes it so callers can ``from fast_infer.ops import fast_fp8_moe``.
"""

from fast_infer.ops import fast_fp8_moe


__all__ = ["fast_fp8_moe"]
