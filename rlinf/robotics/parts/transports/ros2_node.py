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

"""A ROS2 node spun on a background thread, in a context of its own.

Each session initialises and shuts down a private ``rclpy`` context, never
the process-wide default one, so disconnecting it cannot stop ROS for
anything else in the process -- the other Tianji arm, or an R2 that
initialised the default context itself.
"""

import threading
import time
from typing import Any, Optional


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
        self._context: Any = None

    def open(self) -> Any:
        """Create the node and start spinning it; returns the node."""
        import rclpy
        from rclpy.context import Context
        from rclpy.executors import SingleThreadedExecutor
        from rclpy.node import Node

        context = Context()
        rclpy.init(context=context)
        self._context = context
        self.node = Node(self._node_name, context=context)
        self._executor = SingleThreadedExecutor(context=context)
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
                    if self._context is not None:
                        context, self._context = self._context, None
                        context.try_shutdown()

    @staticmethod
    def wait(future: Any, timeout: float) -> bool:
        """Wait for a future the background executor is driving."""
        deadline = time.monotonic() + timeout
        while not future.done() and time.monotonic() < deadline:
            time.sleep(0.02)
        return future.done()
