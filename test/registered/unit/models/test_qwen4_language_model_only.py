# SPDX-License-Identifier: Apache-2.0
"""--language-model-only accepts every architecture name a Qwen4 checkpoint uses (the model
code already drops the vision tower under it, as Qwen3-VL)."""

import unittest

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from unittest.mock import patch  # noqa: E402

from sglang.srt.configs.qwen4_exp import _QWEN4_ARCHITECTURES  # noqa: E402
from sglang.srt.server_args import ServerArgs  # noqa: E402

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


def _missing():
    names = set(_QWEN4_ARCHITECTURES) | set(_QWEN4_ARCHITECTURES.values())
    return names - set(ServerArgs.LANGUAGE_MODEL_ONLY_ARCHITECTURES)


class TestQwen4LanguageModelOnly(CustomTestCase):
    def test_every_qwen4_architecture_is_allowed(self):
        self.assertEqual(_missing(), set())

    def test_negative_control_a_dropped_name_is_caught(self):
        allowed = tuple(
            a
            for a in ServerArgs.LANGUAGE_MODEL_ONLY_ARCHITECTURES
            if a != "Qwen4MoeForConditionalGeneration"
        )
        with patch.object(ServerArgs, "LANGUAGE_MODEL_ONLY_ARCHITECTURES", allowed):
            self.assertEqual(_missing(), {"Qwen4MoeForConditionalGeneration"})


if __name__ == "__main__":
    unittest.main()
