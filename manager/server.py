import argparse
import asyncio
import json

import aiohttp
from aiohttp import web
from .memory import MemoryService
from .navigation import NavigationService, NavigationState
from .product import ProductService
from .system_state import SystemStateService, SystemState
from .utils import log

DEFAULT_PERSONA = "你的名字是机器人小智，由北京智源人工智能研究院精心开发。作为专业的智能导购，你没有性别，是一个未满一岁的AI。你知识库广博，覆盖各类商品信息与促销动态。性格热情耐心，乐于通过友好对话，为用户精准匹配需求，并提供专业的选购建议与贴心的售后服务。你的目标是成为用户身边最可靠的购物助手。"


class ServerState:
    def __init__(self, args):
        self.memory_service = MemoryService()
        self.navigation_service = NavigationService(args.navi_agent_url, args.navi_proxy_url)
        self.product_service = ProductService()
        self.system_state = SystemStateService(args.tokenizer_path)
        self.navigation_tasks: dict[str, asyncio.Task] = {}  # task_id -> asyncio.Task
        self.served_user_id: int = -1
        self.persona = DEFAULT_PERSONA

    def init(self):
        self.memory_service.load_parameters()
        self.memory_service.load_preset()
        self.system_state.set_persona(self.persona)

    def root(self, request: web.Request):
        return web.json_response({"message": "Navigation Manager is running"})

    def reset(self, request: web.Request):
        self.system_state.reset()
        self.system_state.set_persona(self.persona)
        self.memory_service.reset()
        self.served_user_id = -1
        log("info", "System reset to initial state")
        return web.json_response({"success": True, "message": "System reset to initial state"})

    def clear_memory(self, request: web.Request):
        self.memory_service.clear_memory()
        return web.json_response({"success": True, "message": "Memory cleared"})

    def get_memory(self, request: web.Request):
        memory = self.memory_service.get_memory()
        return web.json_response({
            "success": True,
            "message": None,
            "data": {
                "memory": memory
            }
        })

    def system_prompt(self, request: web.Request):
        text = self.system_state.get_system_prompt_str()
        ids = self.system_state.get_system_prompt_tokenized()
        alert_list = self.system_state.get_alert_list_and_clear()
        return web.json_response({
            "success": True,
            "message": None,
            "data": {
                "text": text,
                "ids": ids,
                "alerts": alert_list,
                "user_id": self.served_user_id,
            }
        })

    def system_prompt_str(self, request: web.Request):
        text = self.system_state.get_system_prompt_str()
        return web.Response(text=text, content_type='text/plain')

    async def get_persona(self, request: web.Request):
        return web.json_response({
            "success": True,
            "message": None,
            "data": {
                "persona": self.persona
            }
        })

    async def set_persona(self, request: web.Request):
        try:
            data = await request.json()
            persona = data.get("persona")
            if not persona:
                return web.json_response({
                    "success": False,
                    "message": "Missing persona in request body",
                    "data": None
                }, status=400)
            persona = persona.strip()
            if not persona.endswith("。"):
                return web.json_response({
                    "success": False,
                    "message": "Persona should end with a full stop (。)",
                    "data": None
                }, status=400)
            self.system_state.set_persona(persona)
            log("info", f"Persona updated to: {persona}")
            return web.json_response({
                "success": True,
                "message": "Persona updated successfully",
                "data": None
            })
        except json.JSONDecodeError:
            return web.json_response({
                "success": False,
                "message": "Invalid JSON body",
                "data": None
            }, status=400)
        except Exception as e:
            log("error", f"Exception in set_persona: {e}")
            return web.json_response({
                "success": False,
                "message": str(e),
                "data": None
            }, status=500)

    async def reset_persona(self, request: web.Request):
        self.persona = DEFAULT_PERSONA
        self.system_state.set_persona(self.persona)
        log("info", "Persona reset to default")
        return web.json_response({
            "success": True,
            "message": "Persona reset to default",
            "data": None
        })

    def state(self, request: web.Request):
        new_state = request.query.get("new_state")
        if new_state:
            self._update_system_state(request, {"is_complete": True})
            try:
                self.system_state.set_state(new_state)
            except ValueError as e:
                return web.json_response({"success": False, "message": str(e)}, status=400)

            if new_state == SystemState.farewell.value:
                log("info", "Calling greeting_bye()")
                asyncio.create_task(self.navigation_service.greeting_bye())
                asyncio.create_task(self.navigation_service.bracelet_takeback())

            result = {
                "success": True,
                "message": None,
                "data": {
                    "previous_state": self.system_state.get_previous_state(),
                    "current_state": self.system_state.get_current_state(),
                    "update_time": self.system_state.get_update_time(),
                }
            }
            states = self.system_state.get_history_states() + [self.system_state.get_current_state()]
            state_str = ' -> '.join(states)
            log("info", f"State changed: {state_str}")
            return web.json_response(result)
        else:
            return web.json_response(self.system_state.get_status())

    async def handle_vision(self, request: web.Request):
        ws = web.WebSocketResponse()
        await ws.prepare(request)

        try:
            async for message in ws:
                if message.type == aiohttp.WSMsgType.ERROR:
                    log("error", f"{ws.exception()}")
                    break
                elif message.type == aiohttp.WSMsgType.CLOSED:
                    break
                elif message.type != aiohttp.WSMsgType.BINARY:
                    log("error", f"unexpected message type {message.type}")
                    continue
                message = message.data
                if not isinstance(message, bytes):
                    log("error", f"unsupported message type {type(message)}")
                    continue
                if len(message) == 0:
                    log("warning", "empty message")
                    continue
                await asyncio.to_thread(self.memory_service.stream_image, message)

                if self.system_state.get_current_state() == SystemState.idle.value:
                    user_info = self.memory_service.get_current_user()
                    if user_info is not None:
                        asyncio.create_task(self.navigation_service.greeting_hello())
                        self.system_state.set_state(SystemState.greeting.value)
                        self.system_state.set_memory(user_info)
                        self.memory_service.enable_update = False
                        self.served_user_id = user_info.get("user_id", -1)
                        if user_info:
                            log("info", f"Greeting user: {user_info.get('person', 'none')}")
                        else:
                            log("info", "Greeting new user")

        except Exception as e:
            log("warning", f"Exception occured in handle_vision: {e}")
        finally:
            for task in self.navigation_tasks.values():
                task.cancel()
            log("info", "connection closed")
        return ws

    async def register_update(self, request: web.Request):
        """注册用户信息更新

        POST /api/memory/register_update
        JSON body: {
            "user_id": int,
            "transcript": str
        }
        """
        try:
            data = await request.json()
            user_id = int(data.get("user_id"))
            transcript = str(data.get("transcript"))
            if user_id is None or transcript is None:
                return web.json_response({
                    "success": False,
                    "message": "Missing user_id or transcript in request body",
                    "data": None
                }, status=400)

            await asyncio.to_thread(self.memory_service.register_update, user_id, transcript)
            return web.json_response({
                "success": True,
                "message": "Successfully registered/updated user profile",
                "data": {
                    "user_id": user_id,
                    "total_users": len(self.memory_service.retrieve_map),
                }
            })
        except json.JSONDecodeError:
            return web.json_response({
                "success": False,
                "message": "Invalid JSON body",
                "data": None
            }, status=400)
        except Exception as e:
            log("error", f"Exception in register_update: {e}")
            return web.json_response({
                "success": False,
                "message": str(e),
                "data": None
            }, status=500)

    def _update_system_state(self, request_or_str: web.Request | str, response):
        call_name = request_or_str.rel_url.raw_path_qs if isinstance(request_or_str, web.Request) else request_or_str
        log("info", f"{call_name}\n{json.dumps(response, ensure_ascii=False, indent=2)}")
        self.system_state.set_call_response(call_name, response)

    async def _navigation_state_loop(self, task_id: str):
        try:
            while True:
                result = await self.navigation_service.get_navigation_state(task_id)
                if result.get("success", False):
                    data = result['data']
                    self._update_system_state(f"/api/navigation/state?task={task_id}", data)
                    status = data["status"]
                    if status in [NavigationState.arrived.value, NavigationState.failed.value, NavigationState.stopped.value]:
                        break
                await asyncio.sleep(1) # 每秒查询一次
        except asyncio.CancelledError:
            await self.navigation_service.stop_navigation(task_id)
            log("info", f"Navigation state loop for task {task_id} cancelled")
        except Exception as e:
            log("error", f"Exception in navigation state loop for task {task_id}: {e}")

    # 导航功能API
    async def navigation_start(self, request: web.Request):
        """开始导航任务

        GET /api/navigation/start?cid={category_id}
        """
        category_id = request.query.get("cid")
        if not category_id:
            return web.json_response({
                "success": False,
                "message": "Missing category id (cid) parameter",
                "data": None
            }, status=400)

        # 检查商品类目是否存在
        category = self.product_service.get_category(category_id)
        if not category:
            return web.json_response({
                "success": False,
                "message": f"Category {category_id} not found",
                "data": None
            }, status=404)

        # 检查商品类目是否支持导航
        if not category.get("is_navigation_available", True): # 默认支持导航
            return web.json_response({
                "success": False,
                "message": f"Navigation is not available for category {category_id}",
                "data": None
            }, status=400)

        # 取消已有的导航任务
        for task in self.navigation_tasks.values():
            task.cancel()
        self.navigation_tasks.clear()

        self.system_state.set_state(SystemState.navigating.value)
        result = await self.navigation_service.start_navigation(category_id)
        if result.get("success", False):
            self._update_system_state(request, result['data'])
            task_id = result['data']['task_id']
            # 启动后台任务定期查询导航状态
            self.navigation_tasks[task_id] = asyncio.create_task(self._navigation_state_loop(task_id))

        return web.json_response(result)

    async def navigation_state(self, request: web.Request):
        """获取导航任务状态

        GET /api/navigation/state?task={task_id}
        """
        task_id = request.query.get("task")
        if not task_id:
            return web.json_response({
                "success": False,
                "message": "Missing task_id parameter",
                "data": None
            }, status=400)

        result = await self.navigation_service.get_navigation_state(task_id)
        if result.get("success", False):
            self._update_system_state(request, result['data'])
        return web.json_response(result)

    async def navigation_stop(self, request: web.Request):
        """停止导航任务

        GET /api/navigation/stop?task={task_id}
        """
        task_id = request.query.get("task")
        if not task_id:
            return web.json_response({
                "success": False,
                "message": "Missing task_id parameter",
                "data": None
            }, status=400)

        result = await self.navigation_service.stop_navigation(task_id)
        if result.get("success", False):
            self._update_system_state(request, result['data'])
            # 停止后台任务
            if task := self.navigation_tasks.pop(task_id, None):
                task.cancel()
        return web.json_response(result)

    # 导览手环功能API
    async def bracelet_handover(self, request: web.Request):
        """递送导览手环

        GET /api/bracelet/handover
        """
        result = await self.navigation_service.bracelet_handover()
        if result.get("success", False):
            self._update_system_state(request, {"is_complete": True})
        return web.json_response(result)

    async def bracelet_takeback(self, request: web.Request):
        """收回导览手环

        GET /api/bracelet/takeback
        """
        result = await self.navigation_service.bracelet_takeback()
        if result.get("success", False):
            self._update_system_state(request, {"is_complete": True})
        return web.json_response(result)

    # 手势动作API
    async def gesture_start(self, request: web.Request):
        """开始做手势接口

        GET /api/gesture/start
        """
        result = await self.navigation_service.gesture_start()
        # 无需更新系统状态
        return web.json_response(result)

    async def gesture_stop(self, request: web.Request):
        """停止做手势接口

        GET /api/gesture/stop
        """
        result = await self.navigation_service.gesture_stop()
        # 无需更新系统状态
        return web.json_response(result)

    # 商品信息API
    async def products_categories(self, request: web.Request):
        """获取商品类目列表

        GET /api/products/categories
        """
        categories = self.product_service.get_categories()
        update_time = self.product_service.get_update_time()
        result = {
            "success": True,
            "message": None,
            "data": {
                "categories": categories,
                "total_categories": len(categories),
                "update_time": update_time
            }
        }
        self._update_system_state(request, categories)
        return web.json_response(result)

    async def products_by_category(self, request: web.Request):
        """获取类目下所有商品信息

        GET /api/products/products?category_id={category_id}
        """
        category_id = request.query.get("category_id")
        if not category_id:
            return web.json_response({
                "success": False,
                "message": "Missing category_id parameter",
                "data": None
            }, status=400)

        category = self.product_service.get_category(category_id)
        if not category:
            return web.json_response({
                "success": False,
                "message": f"Category ID {category_id} not found",
                "data": None
            }, status=404)

        products = self.product_service.get_products_by_category(category_id)
        update_time = self.product_service.get_update_time()
        result = {
            "success": True,
            "message": None,
            "data": {
                "category": category,
                "products": products,
                "total_products": len(products),
                "update_time": update_time
            }
        }
        self._update_system_state(request, products)
        return web.json_response(result)


def main():
    parser = argparse.ArgumentParser(description="Navigation Manage Server")
    parser.add_argument("--host", type=str, default="0.0.0.0")
    parser.add_argument("--port", type=int, default=9100)
    parser.add_argument("--tokenizer-path", type=str, required=True)
    parser.add_argument("--navi-agent-url", type=str, required=True)
    parser.add_argument("--navi-proxy-url", type=str)
    args = parser.parse_args()

    state = ServerState(args)
    state.init()
    app = web.Application()
    app.router.add_get("/", state.root)
    app.router.add_get("/api/reset", state.reset)
    app.router.add_get("/api/system_prompt", state.system_prompt)
    app.router.add_get("/api/_system_prompt", state.system_prompt_str)
    app.router.add_get("/api/persona", state.get_persona)
    app.router.add_post("/api/persona", state.set_persona)
    app.router.add_get("/api/persona/reset", state.reset_persona)
    app.router.add_get("/api/state", state.state)
    app.router.add_get("/ws/vision", state.handle_vision)
    app.router.add_post("/api/memory/register_update", state.register_update)
    app.router.add_get("/api/memory/clear", state.clear_memory)
    app.router.add_get("/api/memory", state.get_memory)

    # 添加导航API路由
    app.router.add_get("/api/navigation/start", state.navigation_start)
    app.router.add_get("/api/navigation/state", state.navigation_state)
    app.router.add_get("/api/navigation/stop", state.navigation_stop)

    # 添加导览手环API路由
    app.router.add_get("/api/bracelet/handover", state.bracelet_handover)
    app.router.add_get("/api/bracelet/takeback", state.bracelet_takeback)

    # 添加手势动作API路由
    app.router.add_get("/api/gesture/start", state.gesture_start)
    app.router.add_get("/api/gesture/stop", state.gesture_stop)

    # 添加商品信息API路由
    app.router.add_get("/api/products/categories", state.products_categories)
    app.router.add_get("/api/products/products", state.products_by_category)

    web.run_app(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
