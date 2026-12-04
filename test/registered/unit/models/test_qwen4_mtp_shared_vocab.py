# SPDX-License-Identifier: Apache-2.0
"""CPU checks that the Qwen4-Exp MTP draft builds its embedding and lm_head as meta
placeholders for the target's (no GPU memory, no checkpoint read) and fails loudly when
the target does not fill them."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch import nn

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import (
    CustomTestCase,
    enter_scope,
    maybe_stub_sgl_kernel,
    published_topology,
)

maybe_stub_sgl_kernel()

from sglang.srt.layers.vocab_parallel_embedding import (  # noqa: E402
    ParallelLMHead,
    VocabParallelEmbedding,
)
from sglang.srt.models import qwen3_5_mtp  # noqa: E402
from sglang.srt.models.qwen4_exp import Qwen4ExpModel  # noqa: E402
from sglang.srt.models.qwen4_exp_mtp import (  # noqa: E402
    Qwen4ExpForCausalLMMTP,
    _Qwen4ExpMTPModel,
)

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

VOCAB, HIDDEN = 16, 8
CONFIG = SimpleNamespace(
    vocab_size=VOCAB, hidden_size=HIDDEN, tie_word_embeddings=False
)


def _decoder(cls):
    model = cls.__new__(cls)
    nn.Module.__init__(model)
    model.pp_group = SimpleNamespace(is_first_rank=True)
    return model


def _draft(*, shares: bool, meta: bool):
    draft = Qwen4ExpForCausalLMMTP.__new__(Qwen4ExpForCausalLMMTP)
    nn.Module.__init__(draft)
    draft.config = CONFIG
    draft.shares_target_vocab = shares
    draft.model = nn.Module()
    with torch.device("meta") if meta else torch.device("cpu"):
        draft.model.embed_tokens = VocabParallelEmbedding(VOCAB, HIDDEN)
        draft.lm_head = ParallelLMHead(VOCAB, HIDDEN)
    return draft


class TestQwen4MTPSharedVocab(CustomTestCase):
    def setUp(self):
        enter_scope(self, published_topology("test", tp_size=1, pp_size=1))

    def test_draft_embedding_is_a_meta_placeholder(self):
        embed = _Qwen4ExpMTPModel._build_embed_tokens(
            _decoder(_Qwen4ExpMTPModel), CONFIG
        )
        self.assertTrue(embed.weight.is_meta)

    def test_negative_control_target_decoder_allocates(self):
        # The same check on the unmodified builder must see a real table.
        embed = Qwen4ExpModel._build_embed_tokens(_decoder(Qwen4ExpModel), CONFIG)
        self.assertFalse(embed.weight.is_meta)

    def _names_loaded(self, draft):
        seen = []

        def fake_load(self, weights, is_mtp=False):
            seen.extend(n for n, _ in weights)

        with patch.object(qwen3_5_mtp.Qwen3_5ForCausalLMMTP, "load_weights", fake_load):
            draft.load_weights(
                [
                    ("model.language_model.embed_tokens.weight", torch.zeros(1)),
                    ("model.embed_tokens.weight", torch.zeros(1)),
                    ("mtp.fc_embedding.weight", torch.zeros(1)),
                ]
            )
        return seen

    def test_shared_draft_skips_the_target_embedding_in_the_checkpoint(self):
        self.assertEqual(
            self._names_loaded(_draft(shares=True, meta=True)),
            ["mtp.fc_embedding.weight"],
        )

    def test_negative_control_unshared_draft_loads_its_embedding(self):
        self.assertEqual(len(self._names_loaded(_draft(shares=False, meta=False))), 3)

    def test_target_tables_replace_the_placeholders(self):
        draft = _draft(shares=True, meta=True)
        embed, head = torch.ones(VOCAB, HIDDEN), torch.ones(VOCAB, HIDDEN)
        with patch.object(qwen3_5_mtp, "current_platform"):
            draft.set_embed_and_head(embed, head)
        self.assertIs(draft.model.embed_tokens.weight, embed)
        self.assertIs(draft.lm_head.weight, head)

    def test_a_missing_target_head_fails_loudly(self):
        draft = _draft(shares=True, meta=True)
        with patch.object(qwen3_5_mtp, "current_platform"):
            with self.assertRaisesRegex(RuntimeError, "lm_head is a placeholder"):
                draft.set_embed_and_head(torch.ones(VOCAB, HIDDEN), None)

    def test_a_missing_target_embedding_fails_loudly(self):
        draft = _draft(shares=True, meta=True)
        with patch.object(qwen3_5_mtp, "current_platform"):
            with self.assertRaisesRegex(RuntimeError, "embed_tokens is a placeholder"):
                draft.set_embed_and_head(None, torch.ones(VOCAB, HIDDEN))


if __name__ == "__main__":
    unittest.main()
