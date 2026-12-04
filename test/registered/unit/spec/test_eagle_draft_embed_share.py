# SPDX-License-Identifier: Apache-2.0
"""CPU checks of when the EAGLE draft worker binds the target's embedding and lm_head:
under embedding replication before the scheduler sizes the KV pool (so the draft's own
full table is freed first), otherwise in ``alloc_memory_pool`` as before."""

import ast
import inspect
import textwrap
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch

from sglang.srt.environ import envs
from sglang.srt.speculative.eagle_worker_v2 import EagleDraftWorker
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def _run(replicate: bool) -> list:
    """The order of the draft worker's calls from the end of ``__init__`` through
    ``alloc_memory_pool``."""
    calls = []
    worker = EagleDraftWorker.__new__(EagleDraftWorker)
    worker.draft_worker = MagicMock()
    worker.draft_worker.alloc_memory_pool.side_effect = lambda **_: calls.append(
        "draft_pool"
    )
    # alloc_memory_pool checks the draft pool's branch tail copy, a no-op at topk 1
    worker.draft_runner = worker.draft_worker.model_runner
    worker.topk = 1
    with (
        envs.SGLANG_ENABLE_EMBED_REPLICATION.override(replicate),
        patch.object(
            EagleDraftWorker, "init_token_map", lambda self: calls.append("token_map")
        ),
        patch.object(
            EagleDraftWorker, "init_lm_head", lambda self: calls.append("lm_head")
        ),
        patch.object(
            EagleDraftWorker, "_init_draft_probs_vocab_scatter", lambda self: None
        ),
        patch(
            "sglang.srt.speculative.eagle_worker_v2.get_spec",
            return_value=SimpleNamespace(speculative_use_rejection_sampling=False),
        ),
        patch(
            "sglang.srt.speculative.eagle_worker_v2.get_schedule",
            return_value=SimpleNamespace(page_size=1),
        ),
    ):
        worker.target_embed_and_head_shared = False
        worker._maybe_share_embed_before_pool_sizing()
        calls.append("target_pool")
        worker.alloc_memory_pool()
    return calls


class TestEagleDraftEmbedShare(CustomTestCase):
    def test_replicated_embedding_is_shared_before_the_pool_is_sized(self):
        self.assertEqual(
            _run(True), ["token_map", "lm_head", "target_pool", "draft_pool"]
        )

    def test_otherwise_it_is_shared_when_the_draft_pool_is_allocated(self):
        self.assertEqual(
            _run(False), ["target_pool", "draft_pool", "token_map", "lm_head"]
        )

    def test_init_shares_once_after_the_draft_runner_exists(self):
        # The tests above call the early share directly, since running __init__ needs
        # a GPU and a model. This guards the call site: __init__ must still make the
        # call, once, after the draft model is built. Its exact position is free.
        tree = ast.parse(textwrap.dedent(inspect.getsource(EagleDraftWorker.__init__)))
        body = [ast.unparse(stmt) for stmt in tree.body[0].body]
        share = [
            i
            for i, s in enumerate(body)
            if s == "self._maybe_share_embed_before_pool_sizing()"
        ]
        runner = [i for i, s in enumerate(body) if s.startswith("self.draft_runner =")]
        self.assertEqual(len(share), 1, "__init__ must call the early share once")
        self.assertEqual(len(runner), 1, "__init__ must set self.draft_runner once")
        self.assertGreater(share[0], runner[0])


def _clone_guard():
    """Fail any clone of a tensor with more rows than the hot set."""
    real = torch.Tensor.clone

    def guarded(t, *a, **k):
        if t.dim() == 2 and t.shape[0] > 3:
            raise AssertionError(f"full-size clone of {tuple(t.shape)}")
        return real(t, *a, **k)

    return patch.object(torch.Tensor, "clone", guarded)


class TestHotTokenHead(CustomTestCase):
    def _init_lm_head(self, hot):
        target_head = torch.arange(32.0).reshape(8, 4)
        worker = EagleDraftWorker.__new__(EagleDraftWorker)
        worker.hot_token_id = hot
        worker.speculative_algorithm = MagicMock(is_eagle3=lambda: False)
        worker.target_worker = MagicMock()
        worker.draft_runner = MagicMock()
        with (
            patch.object(
                EagleDraftWorker,
                "_resolve_shared_embed_and_head",
                lambda self: (None, target_head),
            ),
            _clone_guard(),
        ):
            worker.init_lm_head()
        (_, head), _ = worker.draft_runner.model.set_embed_and_head.call_args
        return target_head, head

    def test_hot_rows_are_gathered_without_a_full_copy(self):
        target_head, head = self._init_lm_head(torch.tensor([6, 1, 3]))
        self.assertTrue(torch.equal(head, target_head[[6, 1, 3]]))
        self.assertTrue(torch.equal(target_head, torch.arange(32.0).reshape(8, 4)))

    def test_negative_control_the_guard_catches_a_full_clone(self):
        with _clone_guard(), self.assertRaisesRegex(AssertionError, "full-size clone"):
            torch.zeros(8, 4).clone()


if __name__ == "__main__":
    unittest.main()
