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

"""Shared search and webpage-access environment for WideSeek-R1."""

from __future__ import annotations

from typing import TYPE_CHECKING, Annotated, Any, ClassVar

from rlinf.envs.agent.retrieval.service import RetrievalService
from rlinf.envs.agent_env import AgentEnv, tool
from rlinf.envs.env import EvalResult
from rlinf.envs.manifest import cfg_get

if TYPE_CHECKING:
    from rlinf.scheduler.manager.worker_manager import WorkerInfo


class WideSeekR1Env(AgentEnv):
    """Shared WideSeek-R1 retrieval environment exposing ``search`` and ``access`` tools.

    Supports online Serper + Jina web search, an optional injected ``"qdrant"``
    :class:`ContainerSandbox`, local ``corpus_dir`` (managed Qdrant binary or
    FAISS + ``wiki_webpages.jsonl``), or ``dummy_mode``.
    """

    optional_sandboxes: ClassVar[tuple[str, ...]] = ("qdrant",)

    def __init__(
        self,
        cfg: Any = None,
        *,
        worker_info: WorkerInfo | None = None,
    ) -> None:
        self._cfg = cfg
        self._topk: int = max(1, int(cfg_get(cfg, "topk", 5)))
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
        """Return a neutral :class:`EvalResult` (WideSeek-R1 grades via LLM judge)."""
        del sample
        return EvalResult(reward=0.0, success=False)

    @tool(
        name="search",
        description="Search the corpus or web and return ranked document snippets.",
    )
    async def search(
        self,
        query: Annotated[str, "Search query string."],
        topk: Annotated[int | None, "Maximum number of documents to return."] = None,
    ) -> str:
        """Retrieve top-k passages for ``query`` formatted as ``[Doc k](url): ...``."""
        if self._retrieval.is_dummy:
            return "No search results are found."
        effective_topk = max(1, int(topk)) if topk is not None else self._topk
        hits = await self._retrieval.search(query, topk=effective_topk)
        if not hits:
            return "No search results are found."
        return "\n\n".join(
            f"[Doc {idx}]({hit.url}):\n{hit.contents[: self._max_doc_chars]}"
            for idx, hit in enumerate(hits[:effective_topk], start=1)
        )

    @tool(
        name="access",
        description="Fetch full webpage text for a URL returned by search.",
    )
    async def access(
        self,
        url: Annotated[str, "URL to retrieve."],
        access_token: Annotated[int, "Maximum characters to return."] = 5000,
        info_to_extract: Annotated[
            str | None, "Optional extraction focus passed by the agent."
        ] = None,
    ) -> str:
        """Return webpage content for ``url`` truncated to ``access_token`` characters."""
        del info_to_extract
        if self._retrieval.is_dummy:
            return "No More Information is Found for this URL."
        page = await self._retrieval.access(url)
        if page is not None and page.strip():
            return page[: int(access_token)]
        return "No More Information is Found for this URL."

    async def close(self) -> None:
        """Shut down the backing retrieval backend and any managed Qdrant process."""
        await self._retrieval.close()
