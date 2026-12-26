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

"""Unit tests for the SGLang router worker's HTTP client bookkeeping."""

import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from rlinf.scheduler import TransportError
from rlinf.workers.rollout.sglang.router_worker import SGLangRouterWorker


@pytest.mark.parametrize("retry_status", [200, 404])
def test_unregister_server_retains_worker_id_for_retry(retry_status):
    paths = []
    statuses = iter([503, retry_status])

    class Router(BaseHTTPRequestHandler):
        def do_DELETE(self):
            paths.append(self.path)
            self.send_response(next(statuses))
            self.end_headers()

    server_url = "http://server.invalid"
    with HTTPServer(("127.0.0.1", 0), Router) as router:
        worker = object.__new__(SGLangRouterWorker)
        worker._router_url = f"http://127.0.0.1:{router.server_port}"
        worker._http_client = None
        worker._registered = {server_url: "worker-1"}
        worker.log_info = lambda message: None
        thread = threading.Thread(target=router.serve_forever)
        thread.start()
        try:
            with pytest.raises(TransportError, match="HTTP 503"):
                worker.unregister_server(server_url)
            assert worker._registered[server_url] == "worker-1"

            assert worker.unregister_server(server_url) == {}
            assert server_url not in worker._registered
            assert paths == ["/workers/worker-1"] * 2
        finally:
            router.shutdown()
            thread.join()
            if worker._http_client is not None:
                worker._http_client.close()
