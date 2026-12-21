"""导入节点的通用协议。"""
from abc import ABC, abstractmethod
import time

class ImportNode(ABC):
    name = "node"
    @abstractmethod
    async def run(self, state): ...
    async def execute(self, state):
        # 统一记录当前节点和耗时，供任务状态页面及日志查看。
        state.current_node = self.name
        started = time.perf_counter()
        result = await self.run(state)
        state.metadata.setdefault("node_ms", {})[self.name] = round((time.perf_counter() - started) * 1000, 2)
        return result or state

def validate_node_output(state):
    if not hasattr(state, "status"):
        raise TypeError("节点必须返回包含 status 的 State")
    return state
