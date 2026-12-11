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

"""Unit tests for content-addressed SessionServer media URLs and SGLang hash inference."""

import asyncio
import base64
import hashlib
import importlib.util
from types import SimpleNamespace

import pytest
from omegaconf import OmegaConf

from rlinf.config import validate_session_server_cfg
from rlinf.workers.rollout.session_server.media_store import (
    CONTENT_HASH_PREFIX,
    SessionMediaStore,
    decode_base64_image,
    extract_content_hash_from_url,
)

_HAS_FASTAPI = importlib.util.find_spec("fastapi") is not None
_HAS_SGLANG = importlib.util.find_spec("sglang") is not None

# Minimal valid magic-header payloads for MIME sniffing tests.
_PNG_A = b"\x89PNG\r\n\x1a\n" + b"frame-a-pixels"
_PNG_B = b"\x89PNG\r\n\x1a\n" + b"frame-b-pixels"
_PNG_C = b"\x89PNG\r\n\x1a\n" + b"frame-c-pixels"
_JPEG_A = b"\xff\xd8\xff\xe0" + b"jpeg-frame"
_WEBP_A = b"RIFF\x12\x00\x00\x00WEBP" + b"webp-frame"
_GIF_A = b"GIF89a" + b"gif-frame"


def _b64(raw: bytes) -> str:
    return base64.b64encode(raw).decode("ascii")


def _sha256_hex(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


class TestMediaStore:
    def test_decode_mime_sniffing_and_data_uri(self):
        raw, mime = decode_base64_image(_b64(_PNG_A))
        assert raw == _PNG_A and mime == "image/png"

        raw, mime = decode_base64_image(_b64(_JPEG_A))
        assert raw == _JPEG_A and mime == "image/jpeg"

        raw, mime = decode_base64_image(_b64(_WEBP_A))
        assert raw == _WEBP_A and mime == "image/webp"

        raw, mime = decode_base64_image(_b64(_GIF_A))
        assert raw == _GIF_A and mime == "image/gif"

        raw, mime = decode_base64_image(_b64(b"arbitrary-bytes"))
        assert raw == b"arbitrary-bytes" and mime == "application/octet-stream"

        data_uri = f"data:image/jpeg;base64,{_b64(b'custom-jpeg')}"
        raw, mime = decode_base64_image(data_uri)
        assert raw == b"custom-jpeg" and mime == "image/jpeg"

    def test_decode_rejects_invalid_inputs(self):
        with pytest.raises(ValueError):
            decode_base64_image("")
        with pytest.raises(ValueError):
            decode_base64_image("not!valid!base64!!!")
        with pytest.raises(ValueError):
            decode_base64_image("data:image/png;charset=utf-8,abc")
        with pytest.raises(ValueError):
            decode_base64_image("data:image/png;base64")

    def test_dedup_refcounting_and_owner_release(self):
        store = SessionMediaStore()
        base_url = "http://10.0.0.1:8030/"

        # Two sibling trajectories share the exact same Turn-0 reset frame.
        url0_a = store.put_image("7:0", _b64(_PNG_A), base_url=base_url)
        url0_a_dup = store.put_image("7:0", _b64(_PNG_A), base_url=base_url)
        url1_a = store.put_image("7:1", _b64(_PNG_A), base_url=base_url)
        digest_a = _sha256_hex(_PNG_A)

        assert (
            url0_a == url0_a_dup == url1_a == f"http://10.0.0.1:8030/media/{digest_a}"
        )
        assert store.num_items == 1
        assert store.total_bytes == len(_PNG_A)
        assert store.get(digest_a) == (_PNG_A, "image/png")
        assert store.get(digest_a.upper()) == (_PNG_A, "image/png")

        # Trajectory 0 adds a unique Turn-1 frame.
        url0_b = store.put_image("7:0", _b64(_PNG_B), base_url=base_url)
        digest_b = _sha256_hex(_PNG_B)
        assert url0_b == f"http://10.0.0.1:8030/media/{digest_b}"
        assert store.num_items == 2
        assert store.total_bytes == len(_PNG_A) + len(_PNG_B)

        # Releasing traj 0 frees PNG_B immediately while keeping PNG_A for traj 1.
        freed = store.release_owner("7:0")
        assert freed == len(_PNG_B)
        assert store.get(digest_b) is None
        assert store.get(digest_a) == (_PNG_A, "image/png")
        assert store.num_items == 1
        assert store.total_bytes == len(_PNG_A)

        # Releasing the same owner twice is an idempotent no-op.
        assert store.release_owner("7:0") == 0

        # Releasing traj 1 frees PNG_A.
        assert store.release_owner("7:1") == len(_PNG_A)
        assert store.get(digest_a) is None
        assert store.num_items == 0
        assert store.total_bytes == 0

    def test_put_images_is_atomic_and_passes_through_http_urls(self):
        store = SessionMediaStore()
        existing_url = "https://example.com/static.png"
        urls = store.put_images(
            "1:0", [existing_url, _b64(_PNG_A)], base_url="http://127.0.0.1:8030"
        )
        assert urls[0] == existing_url
        assert urls[1] == f"http://127.0.0.1:8030/media/{_sha256_hex(_PNG_A)}"
        assert store.num_items == 1

        # A malformed second item must not insert the valid first item.
        with pytest.raises(ValueError):
            store.put_images(
                "2:0",
                [_b64(_PNG_B), "not-valid-base64!!!"],
                base_url="http://127.0.0.1:8030",
            )
        assert store.get(_sha256_hex(_PNG_B)) is None
        assert store.num_items == 1

        store.clear()
        assert store.num_items == 0
        assert store.total_bytes == 0

    def test_get_rejects_malformed_digests(self):
        store = SessionMediaStore()
        store.put_image("1:0", _b64(_PNG_A), base_url="http://127.0.0.1:8030")
        assert store.get("short") is None
        assert store.get("../etc/passwd") is None
        assert store.get("z" * 64) is None


class TestExtractContentHashFromUrl:
    def test_valid_media_urls(self):
        digest = _sha256_hex(_PNG_A)
        assert (
            extract_content_hash_from_url(f"http://127.0.0.1:8030/media/{digest}")
            == CONTENT_HASH_PREFIX + digest
        )
        assert (
            extract_content_hash_from_url(
                f"https://10.0.0.8:8031/media/{digest.upper()}.png?v=1"
            )
            == CONTENT_HASH_PREFIX + digest
        )
        assert (
            extract_content_hash_from_url(f"http://[::1]:8030/media/{digest}")
            == CONTENT_HASH_PREFIX + digest
        )

    def test_non_matching_inputs_return_none(self):
        digest = _sha256_hex(_PNG_A)
        assert extract_content_hash_from_url(f"/media/{digest}") is None
        assert (
            extract_content_hash_from_url(f"http://127.0.0.1:8030/v1/media/{digest}")
            is None
        )
        assert (
            extract_content_hash_from_url(f"http://127.0.0.1:8030/media/{digest[:-1]}")
            is None
        )
        assert (
            extract_content_hash_from_url(f"http://127.0.0.1:8030/media/{'g' * 64}")
            is None
        )
        assert extract_content_hash_from_url(_b64(_PNG_A)) is None
        assert (
            extract_content_hash_from_url(f"data:image/png;base64,{_b64(_PNG_A)}")
            is None
        )
        assert extract_content_hash_from_url("") is None


class TestSessionServerMediaConfig:
    def test_validate_session_server_cfg_sets_use_media_urls_default(self):
        cfg = OmegaConf.create({"session_server": {"enable": False}})
        validated = validate_session_server_cfg(cfg)
        assert validated.session_server.use_media_urls is True

        cfg_off = OmegaConf.create(
            {"session_server": {"enable": False, "use_media_urls": False}}
        )
        validated_off = validate_session_server_cfg(cfg_off)
        assert validated_off.session_server.use_media_urls is False


@pytest.mark.skipif(
    not (_HAS_FASTAPI and _HAS_SGLANG),
    reason="SessionServerWorker tests require fastapi and sglang",
)
class TestSessionServerStatelessMediaUrls:
    @staticmethod
    def _make_worker(
        *,
        router_client,
        group_size: int = 1,
        use_media_urls: bool = True,
    ):
        from rlinf.workers.rollout.session_server.agentic_entry import AgenticEntry

        entry = AgenticEntry.__new__(AgenticEntry)
        entry._rank = 0
        entry._host = "127.0.0.1"
        entry._port = 8030
        entry._expected_group_size = group_size
        entry._sampling_params = {"temperature": 1.0, "max_new_tokens": 16}
        entry._return_logprob = True
        entry._verify_assembly = False
        entry._use_media_urls = use_media_urls
        entry._topk_log_probs = 0
        entry._discard_record_ttl_s = 600.0
        entry._generate_timeout_s = 60.0
        entry._payload_put_timeout_s = 10.0
        entry._per_task_generate_timeout_s = {}
        entry._groups = {}
        entry._sessions = {}
        entry._select_backend_client = lambda _routing_key=None: router_client
        entry._get_min_loaded_version = lambda: 1
        entry._metrics = {
            "session_server/chat_tool_call_parse_failed": 0,
            "session_server/chat_tool_call_responses": 0,
            "session_server/chat_reasoning_responses": 0,
            "session_server/prefix_continuous": 0,
            "session_server/prefix_underreported": 0,
            "session_server/prefix_rewritten": 0,
            "session_server/forward_count": 0,
            "session_server/forward_time_total_s": 0.0,
            "session_server/payload_write_failed": 0,
        }
        entry._record_forward = lambda elapsed_s, count=1: (
            entry._metrics.__setitem__(
                "session_server/forward_count",
                entry._metrics["session_server/forward_count"] + count,
            ),
            entry._metrics.__setitem__(
                "session_server/forward_time_total_s",
                entry._metrics["session_server/forward_time_total_s"] + elapsed_s,
            ),
        )
        entry._fail_serving = lambda _ctx, _exc: None
        entry._media_store = SessionMediaStore()
        entry._get_media_base_url_fn = lambda: "http://127.0.0.1:8030"
        entry._media_base_url = "http://127.0.0.1:8030"
        entry._retained_history_bytes = 0
        entry._reported_groups = {}
        entry._reported_sessions = {}
        entry._next_payload_shard = 0

        emitted_parts = []

        class _FakeWriter:
            num_shards = 1
            pending_bytes = 0

            async def emit_part(self, shard, part, *, extra_pending_bytes=0):
                del shard, extra_pending_bytes
                emitted_parts.append(part)
                return 64, None

            async def put(self, shard, group_id, item, await_completion, weight=0):
                del shard, group_id, item, await_completion, weight
                return True

            def channel_for(self, shard):
                del shard
                return SimpleNamespace(name="Payload_0")

        class _FakeChannel:
            def put(self, item, async_op=True):
                del item, async_op

                class _Work:
                    async def async_wait(self):
                        return None

                return _Work()

        entry._payload_writer = _FakeWriter()
        entry._agent_output_channel = _FakeChannel()
        return entry, emitted_parts

    def test_stateless_multiturn_sends_media_urls_and_keeps_base64_for_payload(self):
        calls: list[tuple[str, dict, dict]] = []

        class _FakeRouter:
            async def async_post(self, path, body, headers=None, timeout_s=None):
                del timeout_s
                calls.append((path, dict(body), dict(headers or {})))
                turn_no = len(calls)
                return {
                    "text": f"A{turn_no - 1}",
                    "output_ids": [100 + turn_no],
                    "meta_info": {
                        "finish_reason": {"type": "stop"},
                        "weight_version": 2,
                        "prompt_tokens": 10 * turn_no,
                        "cached_tokens": 0 if turn_no == 1 else 10,
                        "output_token_logprobs": [(-0.2, 100 + turn_no)],
                    },
                }

        worker, emitted_parts = self._make_worker(
            router_client=_FakeRouter(), group_size=1, use_media_urls=True
        )
        b64_a, b64_b, b64_c = _b64(_PNG_A), _b64(_PNG_B), _b64(_PNG_C)
        dig_a, dig_b, dig_c = (
            _sha256_hex(_PNG_A),
            _sha256_hex(_PNG_B),
            _sha256_hex(_PNG_C),
        )

        async def _run():
            created = await worker.create_session(
                {
                    "group_id": 5,
                    "traj_index": 0,
                    "group_size": 1,
                    "task_name": "embodied_vlm",
                }
            )
            sid = created.content["session_id"]

            r1 = await worker.generate(
                sid, {"text": "SYS+U0", "image_data": [b64_a, b64_b]}
            )
            assert r1.status_code == 200

            r2 = await worker.generate(sid, {"text": "+U1", "image_data": [b64_c]})
            assert r2.status_code == 200

            # Turn 2 repeats an already-seen frame (A) alongside a brand-new frame.
            # Frame A should reuse its /media/<sha256> URL rather than resending base64.
            r3 = await worker.generate(
                sid, {"text": "+U2", "image_data": [b64_a, b64_b]}
            )
            assert r3.status_code == 200

            # HTTP GET /media/{digest} returns exact raw bytes with safe headers.
            media_resp = worker.get_media(dig_a)
            assert media_resp.status_code == 200
            assert media_resp.content == _PNG_A
            assert media_resp.media_type == "image/png"
            assert media_resp.headers["Connection"] == "close"
            assert "immutable" in media_resp.headers["Cache-Control"]

            assert worker.media_store_bytes == (len(_PNG_A) + len(_PNG_B) + len(_PNG_C))
            # Retained history holds compact URLs, not raw base64 strings.
            assert worker._sessions[sid].all_image_data == [
                f"http://127.0.0.1:8030/media/{dig_a}",
                f"http://127.0.0.1:8030/media/{dig_b}",
                f"http://127.0.0.1:8030/media/{dig_c}",
                f"http://127.0.0.1:8030/media/{dig_a}",
                f"http://127.0.0.1:8030/media/{dig_b}",
            ]

            await worker.close_session(
                sid, {"kept_lens": {0: 1, 1: 1, 2: 1}, "is_end": {2: True}}
            )
            assert worker.get_media(dig_a).status_code == 404
            assert worker.media_store_bytes == 0

        asyncio.run(_run())

        assert len(calls) == 3
        assert all(path == "/generate" for path, _, _ in calls)
        assert calls[0][2]["X-SMG-Routing-Key"] == "5"
        assert "session_params" not in calls[0][1]
        assert calls[0][1]["sampling_params"]["no_stop_trim"] is True
        assert calls[0][1]["sampling_params"]["skip_special_tokens"] is False
        assert calls[0][1]["sampling_params"]["spaces_between_special_tokens"] is False
        assert calls[0][1]["text"] == "SYS+U0"
        # Turn 0 sends brand-new frames inline (zero reverse HTTP GET callback).
        assert calls[0][1]["image_data"] == [b64_a, b64_b]
        assert calls[1][1]["text"] == "SYS+U0A0+U1"
        # Turn 1 sends prior turns as /media/<sha256> URLs and the new frame inline.
        assert calls[1][1]["image_data"] == [
            f"http://127.0.0.1:8030/media/{dig_a}",
            f"http://127.0.0.1:8030/media/{dig_b}",
            b64_c,
        ]
        # Turn 2 reuses /media/<sha256> URLs for frames already seen on earlier turns.
        assert calls[2][1]["image_data"] == [
            f"http://127.0.0.1:8030/media/{dig_a}",
            f"http://127.0.0.1:8030/media/{dig_b}",
            f"http://127.0.0.1:8030/media/{dig_c}",
            f"http://127.0.0.1:8030/media/{dig_a}",
            f"http://127.0.0.1:8030/media/{dig_b}",
        ]
        # Actor training payload parts retain original base64 unchanged.
        assert emitted_parts[0].image_data == [b64_a, b64_b]
        assert emitted_parts[1].image_data == [b64_c]
        assert emitted_parts[2].image_data == [b64_a, b64_b]

    def test_fastapi_media_route_roundtrip(self):
        from fastapi.testclient import TestClient

        from rlinf.workers.rollout.session_server.http_server import build_http_server

        class _NoopRouter:
            async def async_post(self, path, body, headers=None, timeout_s=None):
                del path, body, headers, timeout_s
                raise AssertionError("not called")

        worker, _ = self._make_worker(router_client=_NoopRouter())
        url = worker._media_store.put_image(
            "9:0", _b64(_PNG_A), base_url="http://127.0.0.1:8030"
        )
        digest = url.rsplit("/", 1)[-1]

        http_server = build_http_server(
            worker, server_index=0, host="127.0.0.1", port=8030, keep_alive_s=5
        )
        client = TestClient(http_server.config.app)
        resp = client.get(f"/media/{digest}")
        assert resp.status_code == 200
        assert resp.content == _PNG_A
        assert resp.headers["content-type"].startswith("image/png")
        assert resp.headers["connection"] == "close"

        worker._media_store.release_owner("9:0")
        assert client.get(f"/media/{digest}").status_code == 404

    def test_void_keeps_inflight_sibling_media_until_generate_exits(self):
        entered_t1 = asyncio.Event()
        release_t1 = asyncio.Event()

        class _BlockingRouter:
            async def async_post(self, path, body, headers=None, timeout_s=None):
                del path, headers, timeout_s
                if "T1_WAIT" in body["text"]:
                    entered_t1.set()
                    await release_t1.wait()
                return {
                    "text": "ok",
                    "output_ids": [7],
                    "meta_info": {
                        "finish_reason": {"type": "stop"},
                        "weight_version": 2,
                        "prompt_tokens": 5,
                        "output_token_logprobs": [(-0.1, 7)],
                    },
                }

        worker, _ = self._make_worker(router_client=_BlockingRouter(), group_size=2)
        dig_shared = _sha256_hex(_PNG_A)
        dig_t0 = _sha256_hex(_PNG_B)
        dig_t1 = _sha256_hex(_PNG_C)

        async def _run():
            c0 = await worker.create_session(
                {
                    "group_id": 8,
                    "traj_index": 0,
                    "group_size": 2,
                    "task_name": "embodied_vlm",
                }
            )
            c1 = await worker.create_session(
                {
                    "group_id": 8,
                    "traj_index": 1,
                    "group_size": 2,
                    "task_name": "embodied_vlm",
                }
            )
            sid0 = c0.content["session_id"]
            sid1 = c1.content["session_id"]

            await worker.generate(
                sid0, {"text": "T0", "image_data": [_b64(_PNG_A), _b64(_PNG_B)]}
            )
            t1_task = asyncio.create_task(
                worker.generate(
                    sid1,
                    {"text": "T1_WAIT", "image_data": [_b64(_PNG_A), _b64(_PNG_C)]},
                )
            )
            await entered_t1.wait()

            # Group aborts while traj 1 is still in flight.
            await worker._void_group(8, "aborted")
            # Idle traj 0's unique image is freed immediately.
            assert worker.get_media(dig_t0).status_code == 404
            # In-flight traj 1's shared and unique images stay available for SGLang fetch.
            assert worker.get_media(dig_shared).status_code == 200
            assert worker.get_media(dig_t1).status_code == 200

            release_t1.set()
            resp_t1 = await t1_task
            assert resp_t1.status_code == 410
            # Once traj 1 exits inflight, all group media is freed.
            assert worker.get_media(dig_shared).status_code == 404
            assert worker.get_media(dig_t1).status_code == 404
            assert worker.media_store_bytes == 0

        asyncio.run(_run())

    def test_use_media_urls_false_and_invalid_base64_handling(self):
        received: list[dict] = []

        class _FakeRouter:
            async def async_post(self, path, body, headers=None, timeout_s=None):
                del path, headers, timeout_s
                received.append(dict(body))
                return {
                    "text": "ok",
                    "output_ids": [1],
                    "meta_info": {
                        "finish_reason": {"type": "stop"},
                        "weight_version": 2,
                        "prompt_tokens": 5,
                        "output_token_logprobs": [(-0.1, 1)],
                    },
                }

        worker_raw, _ = self._make_worker(
            router_client=_FakeRouter(), use_media_urls=False
        )
        worker_url, _ = self._make_worker(
            router_client=_FakeRouter(), use_media_urls=True
        )

        async def _run():
            c_raw = await worker_raw.create_session(
                {
                    "group_id": 1,
                    "traj_index": 0,
                    "group_size": 1,
                    "task_name": "embodied_vlm",
                }
            )
            sid_raw = c_raw.content["session_id"]
            r_raw = await worker_raw.generate(
                sid_raw, {"text": "U0", "image_data": [_b64(_PNG_A)]}
            )
            assert r_raw.status_code == 200
            assert received[0]["image_data"] == [_b64(_PNG_A)]
            assert worker_raw._media_store.total_bytes == 0

            c_url = await worker_url.create_session(
                {
                    "group_id": 2,
                    "traj_index": 0,
                    "group_size": 1,
                    "task_name": "embodied_vlm",
                }
            )
            sid_url = c_url.content["session_id"]
            r_bad = await worker_url.generate(
                sid_url, {"text": "U0", "image_data": ["not-valid-base64!!!"]}
            )
            assert r_bad.status_code == 400
            assert worker_url._media_store.total_bytes == 0

        asyncio.run(_run())

    def test_validate_session_server_cfg_rejects_removed_engine_session_keys(self):
        from omegaconf import OmegaConf

        from rlinf.config import validate_session_server_cfg

        for removed_key, val in (
            ("engine_session", True),
            ("engine_streaming_session", True),
            ("keep_sessions_on_weight_sync", True),
            ("engine_session_capacity", 1_000_000),
        ):
            cfg = OmegaConf.create(
                {
                    "session_server": {
                        "enable": False,
                        removed_key: val,
                    }
                }
            )
            with pytest.raises(ValueError, match=removed_key):
                validate_session_server_cfg(cfg)

    def test_vlm_agent_loop_converts_transient_5xx_to_group_discarded(self):
        from rlinf.agents.embodied.protocol import (
            LIBERO_SCHEMA,
            cameras_for_schema,
            chat_template_kwargs,
        )
        from rlinf.agents.embodied.vlm_agent_loop import EmbodiedVLMAgentLoopWorker
        from rlinf.agents.tool_call.schema import ToolChannelResponse
        from rlinf.utils.http_client import HTTPStatusError
        from rlinf.workers.agent.agent_loop import GroupDiscarded, SessionBinding

        class _DummyTokenizer:
            eos_token_id = 2

            def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
                prefix = [99] if add_special_tokens else []
                return prefix + [ord(ch) for ch in text[:4]]

        recorded_calls: list[dict] = []

        class _DummyProcessor:
            tokenizer = _DummyTokenizer()

            def apply_chat_template(self, messages, **_kwargs):
                return f"PROMPT({len(messages)})"

        def _make_agent(status_code: int):
            agent = EmbodiedVLMAgentLoopWorker.__new__(EmbodiedVLMAgentLoopWorker)
            agent._schema = LIBERO_SCHEMA
            agent._cameras = cameras_for_schema(LIBERO_SCHEMA)
            agent._reasoning_effort = "medium"
            agent._template_kwargs = chat_template_kwargs("medium")
            agent._response_budget = 1024
            agent._max_turns = 4
            agent._max_turn_new_tokens = 128
            agent._tokens_per_image_estimate = 16
            agent._enable_milestone_verifier = False
            agent._processor = _DummyProcessor()
            agent.tokenizer = _DummyTokenizer()
            agent.log_warning = lambda _msg: None

            async def _fake_call_env_tool(_sid, tool_name, *_args, **_kwargs):
                del _sid, _args, _kwargs
                if tool_name == "session_start":
                    return ToolChannelResponse(
                        success=True,
                        result={
                            "instruction": "pick bowl",
                            "state": {},
                            "image_data": [_b64(_PNG_A), _b64(_PNG_B)],
                        },
                    )
                return ToolChannelResponse(success=True, result={})

            class _FailingClient:
                async def generate_multimodal(self, *args, **kwargs):
                    del args
                    recorded_calls.append(dict(kwargs))
                    raise HTTPStatusError(
                        f"POST /sessions/s0/generate failed with HTTP {status_code}",
                        status_code,
                        f"upstream {status_code}",
                    )

            agent._call_env_tool = _fake_call_env_tool
            agent.session_proxy = _FailingClient()
            return agent

        binding = SessionBinding(group_id=12, traj_index=0, session_id="s0")

        # 500 and 503 become GroupDiscarded so only this group is dropped.
        for code in (500, 503):
            with pytest.raises(GroupDiscarded, match=f"generate_http_{code}"):
                asyncio.run(_make_agent(code).run_session_trajectory(binding, [], {}))

        # Turn 0 passes pre-tokenized delta input_ids with add_special_tokens=True.
        assert recorded_calls
        assert recorded_calls[0]["input_ids"] == [
            99,
            ord("P"),
            ord("R"),
            ord("O"),
            ord("M"),
        ]

        # 4xx client/protocol errors still raise loudly.
        with pytest.raises(HTTPStatusError) as exc_info:
            asyncio.run(_make_agent(400).run_session_trajectory(binding, [], {}))
        assert exc_info.value.status == 400

    def test_stateless_tito_multiturn_sends_input_ids_without_text_and_clears_history(
        self,
    ):
        calls: list[tuple[str, dict, dict]] = []
        # Turn 0 returns a BPE-drifted pair [30, 1590] ("?", "):") whose
        # string form "?):" would re-tokenize into a single merged token if
        # resent as text; TITO must preserve [30, 1590] bit-for-bit on Turn 1.
        turn_outputs = [
            ("?):", [30, 1590]),
            ("ok", [77, 78]),
        ]

        class _FakeRouter:
            async def async_post(self, path, body, headers=None, timeout_s=None):
                del timeout_s
                calls.append((path, dict(body), dict(headers or {})))
                idx = len(calls) - 1
                out_text, out_ids = turn_outputs[idx]
                return {
                    "text": out_text,
                    "output_ids": list(out_ids),
                    "meta_info": {
                        "finish_reason": {"type": "stop"},
                        "weight_version": 2,
                        "prompt_tokens": 100 * (idx + 1),
                        "cached_tokens": 0 if idx == 0 else 100,
                        "output_token_logprobs": [[-0.2] for _ in out_ids],
                    },
                }

        worker, emitted_parts = self._make_worker(
            router_client=_FakeRouter(), group_size=1, use_media_urls=True
        )
        b64_a = _b64(_PNG_A)
        b64_b = _b64(_PNG_B)
        url_a = f"http://127.0.0.1:8030/media/{_sha256_hex(_PNG_A)}"

        async def _run():
            created = await worker.create_session(
                {
                    "group_id": 51,
                    "traj_index": 0,
                    "group_size": 1,
                    "task_name": "embodied_vlm",
                }
            )
            assert created.status_code == 200
            sid = created.content["session_id"]

            # Invalid non-int input_ids rejected with 400.
            bad_tok = await worker.generate(
                sid,
                {"text": "SYS+U0", "input_ids": [1, True], "image_data": [b64_a]},
            )
            assert bad_tok.status_code == 400

            r0 = await worker.generate(
                sid,
                {
                    "text": "SYS+U0",
                    "input_ids": [1, 2, 248053, 248056, 248054],
                    "image_data": [b64_a],
                },
            )
            assert r0.status_code == 200
            assert len(calls) == 1
            assert "text" not in calls[0][1]
            assert calls[0][1]["input_ids"] == [1, 2, 248053, 248056, 248054]
            assert calls[0][1]["image_data"] == [b64_a]

            # Mixing text-only mode on a TITO session is rejected with 400.
            mixed = await worker.generate(sid, {"text": "+U1", "image_data": [b64_b]})
            assert mixed.status_code == 400

            r1 = await worker.generate(
                sid,
                {
                    "text": "+U1",
                    "input_ids": [9, 248053, 248056, 248054],
                    "image_data": [b64_b],
                },
            )
            assert r1.status_code == 200
            assert len(calls) == 2
            assert "text" not in calls[1][1]
            # Exact Turn-0 delta + exact Turn-0 output_ids [30, 1590] + Turn-1 delta.
            assert calls[1][1]["input_ids"] == [
                1,
                2,
                248053,
                248056,
                248054,
                30,
                1590,
                9,
                248053,
                248056,
                248054,
            ]
            # Prior frame uses /media/<sha256> URL; new Turn-1 frame stays inline.
            assert calls[1][1]["image_data"] == [url_a, b64_b]

            # PayloadParts stay in multimodal assembly contract (delta_text + empty input_ids).
            assert len(emitted_parts) == 2
            assert emitted_parts[0].input_ids == []
            assert emitted_parts[0].delta_text == "SYS+U0"
            assert emitted_parts[0].image_data == [b64_a]
            assert emitted_parts[1].input_ids == []
            assert emitted_parts[1].delta_text == "+U1"
            assert emitted_parts[1].image_data == [b64_b]

            assert worker._retained_history_bytes > 0
            assert worker._media_store.total_bytes == len(_PNG_A) + len(_PNG_B)

            closed = await worker.close_session(
                sid, {"kept_lens": {0: 2, 1: 2}, "is_end": {1: True}}
            )
            assert closed.status_code == 200
            assert worker._retained_history_bytes == 0
            assert worker._media_store.total_bytes == 0

        asyncio.run(_run())


@pytest.mark.skipif(not _HAS_SGLANG, reason="requires sglang")
class TestSGLangContentHashHook:
    def test_tokenizer_manager_infers_mm_content_hashes_and_matches_sglang_digest(self):
        from rlinf.hybrid_engines.sglang.common.tokenizer_manager import (
            TokenizerManager,
        )

        dig_a = _sha256_hex(_PNG_A)
        dig_b = _sha256_hex(_PNG_B)
        url_a = f"http://10.0.0.2:8030/media/{dig_a}"
        url_b = f"http://10.0.0.2:8030/media/{dig_b}"

        # Case 1: all RLinf /media/<sha256> URLs -> inferred cleanly via both
        # classmethod and instance dispatch (including after Patcher.apply()).
        req = SimpleNamespace(image_data=[url_a, url_b], mm_content_hashes=None)
        TokenizerManager._normalize_mm_content_hashes(req)
        assert req.mm_content_hashes == [f"sha256:{dig_a}", f"sha256:{dig_b}"]

        req_inst = SimpleNamespace(image_data=[url_a], mm_content_hashes=None)
        TokenizerManager.__new__(TokenizerManager)._normalize_mm_content_hashes(
            req_inst
        )
        assert req_inst.mm_content_hashes == [f"sha256:{dig_a}"]

        # Case 2: mixed RLinf URL and unrelated URL -> partial list preserved.
        req_mixed = SimpleNamespace(
            image_data=[url_a, "https://example.com/other.png"],
            mm_content_hashes=None,
        )
        TokenizerManager._normalize_mm_content_hashes(req_mixed)
        assert req_mixed.mm_content_hashes == [f"sha256:{dig_a}", None]

        # Case 3: explicit mm_content_hashes is never overwritten.
        explicit = [f"sha256:{dig_b}", f"sha256:{dig_a}"]
        req_explicit = SimpleNamespace(
            image_data=[url_a, url_b],
            mm_content_hashes=list(explicit),
        )
        TokenizerManager._normalize_mm_content_hashes(req_explicit)
        assert req_explicit.mm_content_hashes == explicit

        # Case 4: non-media inputs leave mm_content_hashes as None.
        req_plain = SimpleNamespace(
            image_data=["https://example.com/other.png"],
            mm_content_hashes=None,
        )
        TokenizerManager._normalize_mm_content_hashes(req_plain)
        assert req_plain.mm_content_hashes is None

        # Cross-check exact digest format against SGLang 0.5.22+ when present.
        try:
            from sglang.srt.multimodal.cache.identity import (
                _digest_bytes,
                parse_content_hash,
            )
        except ImportError:
            return
        expected_sglang_digest = _digest_bytes(_PNG_A)
        assert req.mm_content_hashes[0] == expected_sglang_digest
        assert parse_content_hash(req.mm_content_hashes[0]) == expected_sglang_digest

    def test_server_args_passthrough_accepts_mm_preprocess_cache_fields(self):
        from sglang.srt.server_args import ServerArgs

        from rlinf.workers.rollout.sglang_server_args import (
            build_server_args,
            get_server_args_fields,
        )

        valid_fields = get_server_args_fields(ServerArgs)
        if "mm_preprocess_cache_size_mb" not in valid_fields:
            pytest.skip("installed sglang lacks mm_preprocess_cache_size_mb")

        merged = build_server_args(
            base_args={"model_path": "dummy", "dtype": "bfloat16"},
            cuda_graph_max_bs=32,
            version_dependent_defaults={"trust_mm_content_hashes": True},
            sglang_cfg={
                "backend_type": "server",
                "mm_preprocess_cache_size_mb": 8192,
            },
            valid_fields=valid_fields,
            sync_mtp=False,
            is_rl_weight_sync=True,
        )
        assert merged["mm_preprocess_cache_size_mb"] == 8192
        assert merged["trust_mm_content_hashes"] is True

        # Explicit False overrides the version-dependent default.
        merged_override = build_server_args(
            base_args={"model_path": "dummy", "dtype": "bfloat16"},
            cuda_graph_max_bs=32,
            version_dependent_defaults={"trust_mm_content_hashes": True},
            sglang_cfg={
                "backend_type": "server",
                "mm_preprocess_cache_size_mb": 8192,
                "trust_mm_content_hashes": False,
            },
            valid_fields=valid_fields,
            sync_mtp=False,
            is_rl_weight_sync=True,
        )
        assert merged_override["trust_mm_content_hashes"] is False


def test_non_multimodal_assembly_preserves_topk_without_return_logprobs():
    from rlinf.workers.rollout.session_server.assembly import assemble_group_payload
    from rlinf.workers.rollout.session_server.payload import GroupPayload, PayloadPart

    payload = GroupPayload(
        group_id=7,
        parts=[
            PayloadPart(
                group_id=7,
                traj_index=0,
                turn_index=0,
                input_ids=[1, 2],
                output_ids=[3, 4, 5],
                logprobs=None,
                version_start=0,
                weight_version=0,
                finish_reason={"type": "stop"},
                topk_ids=[[3, 6], [4, 7], [5, 8]],
                topk_logprobs=[[-0.2, -1.5], [-0.3, -1.4], [-0.4, -1.3]],
            ),
            PayloadPart(
                group_id=7,
                traj_index=0,
                turn_index=1,
                input_ids=[],
                output_ids=[],
                logprobs=None,
                version_start=0,
                weight_version=0,
                finish_reason={},
                last=True,
                rewards=[1.0],
                verdicts={
                    0: {
                        "kept_lens": {0: 2},
                        "continues_prev": {0: False},
                        "is_end": {0: True},
                    }
                },
            ),
        ],
    )
    res = assemble_group_payload(payload, return_logprobs=False)
    assert res.rollout_logprobs is None
    assert res.rollout_topk_ids == [[[3, 6], [4, 7]]]
    assert res.rollout_topk_logprobs == [[[-0.2, -1.5], [-0.3, -1.4]]]


def test_vlm_agent_loop_cancel_during_session_start_closes_env_and_removes_key():
    from rlinf.agents.embodied.env_tool_worker import EmbodiedEnvToolWorker
    from rlinf.agents.embodied.vlm_agent_loop import EmbodiedVLMAgentLoopWorker
    from rlinf.agents.tool_call.schema import ToolChannelResponse
    from rlinf.workers.agent.agent_loop import SessionBinding

    async def _run():
        start_entered = asyncio.Event()
        release_start = asyncio.Event()
        tool_requests: list[tuple[str, str | None]] = []
        removed_keys: list[str] = []

        class _Done:
            def __init__(self, value=None):
                self._value = value

            async def async_wait(self):
                return self._value

        class _FakeInputChannel:
            def put(self, req, **kwargs):
                tool_requests.append((req.request_type, kwargs.get("key")))
                return _Done()

        class _FakeOutputChannel:
            def __init__(self):
                self._calls = 0

            def get(self, key, **_kwargs):
                del key
                self._calls += 1
                call_idx = self._calls

                class _Waiter:
                    async def async_wait(self):
                        if call_idx == 1:
                            start_entered.set()
                            await release_start.wait()
                            return ToolChannelResponse(
                                success=True,
                                result={
                                    "worker_route_key": "worker-0",
                                    "instruction": "pick up bowl",
                                    "state": {},
                                    "image_data": [],
                                    "done": False,
                                },
                            )
                        return ToolChannelResponse(
                            success=True, result={"closed": True}
                        )

                return _Waiter()

            def remove_key(self, key, **_kwargs):
                removed_keys.append(key)
                return _Done()

        agent = EmbodiedVLMAgentLoopWorker.__new__(EmbodiedVLMAgentLoopWorker)
        agent.session_proxy = object()
        agent.tokenizer = type("Tok", (), {"eos_token_id": 2})()
        agent.tool_name_map = {EmbodiedEnvToolWorker.TOOL_NAME: "embodied_env"}
        agent.tool_channel_info_map = {
            "embodied_env": type("Info", (), {"input_channel": _FakeInputChannel()})()
        }
        agent.tool_worker_output_channel = _FakeOutputChannel()
        agent.log_warning = lambda *_a, **_kw: None

        binding = SessionBinding(
            group_id=1,
            traj_index=0,
            session_id="sess-cancel-1",
        )
        task = asyncio.create_task(agent.run_session_trajectory(binding, [], {}))
        await start_entered.wait()
        task.cancel()
        await asyncio.sleep(0)
        release_start.set()
        with pytest.raises(asyncio.CancelledError):
            await task

        assert tool_requests == [
            ("session_start", None),
            ("session_end", "worker-0"),
        ]
        assert len(removed_keys) == 1
        assert removed_keys[0].startswith("sess-cancel-1-")

    asyncio.run(_run())
