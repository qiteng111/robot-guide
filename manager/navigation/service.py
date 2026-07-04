import aiohttp
from enum import Enum
from ..utils import log

class NavigationState(Enum):
    starting = "starting"
    navigating = "navigating"
    arrived = "arrived"
    failed = "failed"
    stopped = "stopped"


class NavigationService:
    def __init__(self, navi_agent_url: str, navi_proxy_url: str | None = None):
        self.navi_agent_url = navi_agent_url
        self.proxy_url = navi_proxy_url

    async def _call(self, path: str, params=None) -> dict:
        full_path = self.navi_agent_url + path
        try:
            async with aiohttp.ClientSession() as session:
                async with session.get(full_path, params=params, proxy=self.proxy_url) as resp:
                    if resp.status != 200:
                        err_message = f"Failed to call {resp.real_url}: {await resp.text()}"
                        log("error", err_message)
                        return {"success": False, "message": err_message}
                    r = await resp.json()
                    return r
        except Exception as e:
            err_message = f"Exception when calling {full_path}: {e}"
            log("error", err_message)
            return {"success": False, "message": err_message}

    # 导航功能API
    async def start_navigation(self, cid: str) -> dict:
        """开始导航任务

        Args:
            cid: category ID，表示要导航到的商品类别

        Returns:
            包含任务信息的字典
        """
        return await self._call("/api/navigation/start", {"cid": cid})

    async def get_navigation_state(self, task_id: str) -> dict:
        """获取导航任务状态

        Args:
            task_id: 导航任务ID

        Returns:
            包含任务状态的字典
        """
        return await self._call("/api/navigation/state", {"task": task_id})

    async def stop_navigation(self, task_id: str) -> dict:
        """停止导航任务

        Args:
            task_id: 导航任务ID

        Returns:
            包含任务结果的字典
        """
        return await self._call("/api/navigation/stop", {"task": task_id})

    async def bracelet_handover(self) -> dict:
        """手环递送接口
        Returns:
            包含任务结果的字典
        """
        return await self._call("/api/bracelet/handover")

    async def bracelet_takeback(self) -> dict:
        """手环回收接口
        Returns:
            包含任务结果的字典
        """
        return await self._call("/api/bracelet/takeback")

    async def greeting_hello(self) -> dict:
        """打招呼接口
        Returns:
            包含任务结果的字典
        """
        return await self._call("/api/greeting/hello")

    async def greeting_bye(self) -> dict:
        """告别接口
        Returns:
            包含任务结果的字典
        """
        return await self._call("/api/greeting/bye")

    async def gesture_start(self) -> dict:
        """开始做手势接口
        Returns:
            包含任务结果的字典
        """
        return await self._call("/api/gesture/start")

    async def gesture_stop(self) -> dict:
        """停止做手势接口
        Returns:
            包含任务结果的字典
        """
        return await self._call("/api/gesture/stop")
