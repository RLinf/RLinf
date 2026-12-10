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

"""A ROS2 node spun on a background thread, shared-safely across parts.

Several parts of one robot -- the two arms of a Tianji Marvin -- may each
open a ROS2 node in the same process. ``rclpy`` has one global
context, so the first part to connect initialises it and the last one to
disconnect shuts it down; a part disconnecting early must not tear down the
context its siblings are still using.
"""

import threading
import time
from typing import Any, Optional

_context_lock = threading.Lock()
_context_users = 0
_context_inited_here = False


def _acquire_rclpy() -> None:
    """Initialise ``rclpy`` on first use, counting users."""
    global _context_users, _context_inited_here
    import rclpy

    with _context_lock:
        if _context_users == 0 and not rclpy.ok():
            rclpy.init()
            _context_inited_here = True
        _context_users += 1


def _release_rclpy() -> None:
    """Shut ``rclpy`` down when the last user that needed it leaves."""
    global _context_users, _context_inited_here
    import rclpy

    with _context_lock:
        _context_users = max(0, _context_users - 1)
        if _context_users == 0 and _context_inited_here:
            _context_inited_here = False
            if rclpy.ok():
                rclpy.shutdown()


class ROS2NodeSession:
    """One ``rclpy`` node with its own executor thread.

    Args:
        node_name: Name of the ROS2 node to create.
    """

    def __init__(self, node_name: str) -> None:
        self._node_name = node_name
        self.node: Any = None
        self._executor: Any = None
        self._thread: Optional[threading.Thread] = None
        self._acquired = False

    def open(self) -> Any:
        """Create the node and start spinning it; returns the node."""
        from rclpy.executors import SingleThreadedExecutor
        from rclpy.node import Node

        _acquire_rclpy()
        self._acquired = True
        self.node = Node(self._node_name)
        self._executor = SingleThreadedExecutor()
        self._executor.add_node(self.node)
        self._thread = threading.Thread(target=self._executor.spin, daemon=True)
        self._thread.start()
        return self.node

    def close(self) -> None:
        """Stop spinning and destroy the node; safe after a partial open."""
        try:
            if self._executor is not None:
                self._executor.shutdown()
        finally:
            try:
                if self._thread is not None:
                    self._thread.join(timeout=2.0)
            finally:
                try:
                    if self.node is not None:
                        self.node.destroy_node()
                finally:
                    self.node = None
                    self._executor = None
                    self._thread = None
                    if self._acquired:
                        self._acquired = False
                        _release_rclpy()

    @staticmethod
    def wait(future: Any, timeout: float) -> bool:
        """Wait for a future the background executor is driving."""
        deadline = time.monotonic() + timeout
        while not future.done() and time.monotonic() < deadline:
            time.sleep(0.02)
        return future.done()
