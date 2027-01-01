# Copyright 2026 The RLinf Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Shared retrieval environment for Search-R1."""

from __future__ import annotations

import re
import string
from typing import TYPE_CHECKING, Annotated, Any, ClassVar

from rlinf.envs.agent.retrieval.service import RetrievalService
from rlinf.envs.agent_env import AgentEnv, tool
from rlinf.envs.env import EvalResult
from rlinf.envs.manifest import cfg_get

if TYPE_CHECKING:
    from rlinf.scheduler.manager.worker_manager import WorkerInfo

_ANSWER_RE = re.compile(r"<answer>(.*?)</answer>", re.DOTALL)
_ARTICLE_RE = re.compile(r"\b(a|an|the)\b")
_PUNCT_TABLE = str.maketrans("", "", string.punctuation)


def _normalize_answer(text: str) -> str:
    lowered = text.lower().translate(_PUNCT_TABLE)
    return " ".join(_ARTICLE_RE.sub(" ", lowered).split())


def _compute_em_score(solution_str: str, ground_truth: str | list[str]) -> float:
    matches = list(_ANSWER_RE.finditer(solution_str))
    if not matches:
        return 0.0
    pred = _normalize_answer(matches[-1].group(1).strip())
    targets = [ground_truth] if isinstance(ground_truth, str) else list(ground_truth)
    if any(_normalize_answer(str(t)) == pred for t in targets):
        if solution_str.count("<answer>") > 10 or solution_str.count("</answer>") > 10:
            return 0.25
        return 1.0
    return 0.0


class SearchR1Env(AgentEnv):
    """Shared Search-R1 retrieval environment exposing the ``search`` tool.

    Accepts an optional ``"qdrant"`` :class:`ContainerSandbox`, a local
    ``corpus_dir`` (managed Qdrant binary or FAISS index), online Serper
    search, or ``dummy_mode``.
    """

    optional_sandboxes: ClassVar[tuple[str, ...]] = ("qdrant",)

    def __init__(
        self,
        cfg: Any = None,
        *,
        worker_info: WorkerInfo | None = None,
    ) -> None:
        self._cfg = cfg
        self._topk: int = max(1, int(cfg_get(cfg, "topk", 3)))
        self._max_doc_chars: int = max(1, int(cfg_get(cfg, "max_doc_chars", 5000)))
        shard_count = worker_info.group_world_size if worker_info is not None else 1
        self._retrieval = RetrievalService.from_cfg(
            cfg, sandboxes=self.sandboxes, shard_count=shard_count
        )

    def setup(self, sample: dict[str, Any]) -> str:
        """No-op setup for shared retrieval."""
        del sample
        return ""

    def evaluate(self, sample: dict[str, Any] | None = None) -> EvalResult:
        """Score a Search-R1 response against ground truth using exact-match grading."""
        if not sample or "response" not in sample or "answer" not in sample:
            return EvalResult(reward=0.0, success=False)
        score = _compute_em_score(str(sample["response"]), sample["answer"])
        return EvalResult(reward=score, success=score > 0.0)

    @tool(
        name="search",
        description="Search the knowledge corpus for passages matching a query.",
    )
    async def search(
        self,
        keyword: Annotated[str, "Search query string."],
    ) -> str:
        """Retrieve top-k passages for ``keyword`` formatted in Search-R1 ``<information>`` tags."""
        hits = (
            []
            if self._retrieval.is_dummy
            else await self._retrieval.search(keyword, topk=self._topk)
        )
        hits = hits[: self._topk]
        if hits:
            body = "\n\n".join(
                f"[Doc {idx}]({hit.url}):\n{hit.contents[: self._max_doc_chars]}"
                for idx, hit in enumerate(hits, start=1)
            )
            text = f"<information>\n{body}\n</information>"
        else:
            text = "<information>\nNo search results are found.\n</information>"
        return f"\n\n{text}\n<think>\n"

    async def close(self) -> None:
        """Shut down the backing retrieval backend and any managed Qdrant process."""
        await self._retrieval.close()
