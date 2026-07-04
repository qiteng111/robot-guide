# Copyright (c) Kyutai, all rights reserved.
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import argparse
import asyncio
from enum import Enum, auto
import json
import random
from pathlib import Path
import queue
import tarfile
import time

import aiohttp
from aiohttp import web
from huggingface_hub import hf_hub_download
import numpy as np
import sphn
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, AsyncTextIteratorStreamer

from .utils.client_utils import log
from .moshi.models import MimiModel
from .echo import loaders, LMGen, EchoVProcessor
from .echo.lifelong import MemoryWriter


def seed_all(seed):
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)  # for multi-GPU setups
    random.seed(seed)
    np.random.seed(seed)
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = False


class ChatStatus(Enum):
    IDLE = auto()
    STREAM = auto()


class ServerState:
    def __init__(self, args):
        self.args = args
        self.mimi = self.load_mimi(args)
        self.lm, self.tokenizer = self.load_echo(args)
        visual_args = argparse.Namespace(
            voice_pad_value=2048, acoustic_shift=2, device=args.device
        )
        self.visual_processor = EchoVProcessor(visual_args, self.tokenizer)
        self.lm_gen = LMGen(self.lm)
        self.memory_writer = MemoryWriter()

        self.device = args.device
        self.frame_size = int(
            self.mimi.sample_rate / self.mimi.frame_rate
        )  # 24000/12.5 = 1920

        self.lock = asyncio.Lock()
        self.status = ChatStatus.IDLE

        self.input_queue = queue.Queue()
        self.alert_queue = queue.Queue()

        self.system_prompt_text = ""
        self.system_prompt_ids = []
        self.alerts = []
        self.user_id = -1

        self.mimi.streaming_forever(1)
        self.lm_gen.streaming_forever(1)

        self.settings = {}

        self.snapshot_system_prompt_text = ""
        self.snapshot_base_dir = Path("snapshots")

    def load_mimi(self, args) -> MimiModel:
        log("info", "loading mimi")
        mimi = loaders.get_mimi(args.mimi_path, args.device)
        log("info", "mimi loaded")
        return mimi

    def load_echo(self, args):
        log("info", "loading echo")
        lm = AutoModelForCausalLM.from_pretrained(
            args.echov_path,
            trust_remote_code=True,
            device_map=args.device,
            torch_dtype=torch.bfloat16,
            low_cpu_mem_usage=True,
        )
        tokenizer = AutoTokenizer.from_pretrained(
            args.echov_path,
            trust_remote_code=True
        )
        log("info", "echo loaded")
        return lm, tokenizer

    # warmup的几个step会进入kvcache成为上下文，这里是放进去了4帧（合0.32秒）的白噪声，震动区间[-0.001, +0.001]
    def warmup(self):
        for chunk in range(4):
            chunk = (
                np.random.rand(1, 1, self.frame_size).astype(np.float32) - 0.5
            ) * 0.002
            chunk = torch.from_numpy(chunk).to(device=self.device)
            # chunk = torch.zeros(1, 1, self.frame_size, dtype=torch.float32, device=self.device)
            codes = self.mimi.encode(chunk)
            for c in range(codes.shape[-1]):
                tokens = self.lm_gen.step(codes[:, :, c : c + 1])
                if tokens is None:
                    continue
                _ = self.mimi.decode(tokens[:, 1:])
        torch.cuda.synchronize()

    async def on_shutdown(self, app):
        log("info", "shutting down...")
        self.memory_writer.close()

    def add_alert(self, alert_dict: dict):
        text = alert_dict["text"]
        path = alert_dict["path"]
        alert_text = f"{text} {path}"
        log("info", alert_text)
        asyncio.create_task(self.send_info(alert_text))
        alert_token_ids = self.tokenizer.encode(text, add_special_tokens=False)
        self.alert_queue.put(alert_token_ids, block=False)

    async def call_manager(self, path: str, method: str = "GET", payload: dict | None = None) -> dict | None:
        try:
            async with aiohttp.ClientSession() as session:
                async with session.request(method, self.args.manager_url + path, json=payload) as resp:
                    if resp.status != 200:
                        log("error", f"Failed to call {path}: {await resp.text()}")
                        return None
                    r = await resp.json()
                    return r
        except Exception as e:
            log("error", f"Failed to call {path}: {e}")
            return None

    async def get_system_prompt(self) -> dict | None:
        r = await self.call_manager("/api/system_prompt")
        if r:
            data = r.get('data', {})
            text = data.get('text', '')
            ids = data.get('ids', [])
            alerts = data.get('alerts', [])
            if alerts:
                for alert in alerts:
                    if alert not in self.alerts:
                        self.alerts.append(alert)
            self.user_id = data.get('user_id', -1)
            return {"text": text, "ids": ids}
        return None

    async def get_system_state(self) -> str:
        r = await self.call_manager("/api/state")
        if r:
            state = r.get('current_state', 'idle')
            return state
        return 'idle'

    async def reset_system_state(self) -> bool:
        r = await self.call_manager("/api/reset")
        if r:
            return r.get('success', False)
        return False

    async def update_user_info(self) -> dict:
        try:
            if self.user_id < 0:
                return {"success": False, "message": "invalid user id"}
            transcript = await asyncio.to_thread(self.memory_writer.get_transcript)
            self.memory_writer.init_buffer()
            if len(transcript) == 0:
                return {"success": False, "message": "empty transcript"}
            payload = {
                "user_id": self.user_id,
                "transcript": transcript,
            }
            return await self.call_manager("/api/memory/register_update", method="POST", payload=payload)
        except Exception as e:
            return {"success": False, "message": str(e)}

    async def gesture_start(self):
        await self.call_manager("/api/gesture/start")

    async def gesture_stop(self):
        await self.call_manager("/api/gesture/stop")

    async def detect_toolcall(self, text: str):
        while True:
            start_idx = text.find("<tool_call>")
            end_idx = text.find("</tool_call>")
            if start_idx != -1 and end_idx != -1 and end_idx > start_idx:
                tool_call_str = text[start_idx + len("<tool_call>"):end_idx].strip()
                log("info", f"[tool call] {tool_call_str}")
                asyncio.create_task(self.call_manager(tool_call_str))
                text = text[end_idx + len("</tool_call>"):]
            else:
                # No complete tool call found, exit the loop
                break
        return None

    async def save_snapshot(self):
        self.snapshot_base_dir.mkdir(parents=True, exist_ok=True)
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        snapshot_file = self.snapshot_base_dir / f"snapshot_{timestamp}.json"
        snapshot = self.lm_gen.get_snapshot()
        snapshot['system_prompt_text'] = self.snapshot_system_prompt_text
        await asyncio.to_thread(snapshot_file.write_text, json.dumps(snapshot, ensure_ascii=False))
        log("info", f"snapshot saved to {snapshot_file}")

    async def send_bytes(self, data: bytes):
        ws: web.WebSocketResponse | None = globals().get("ws")
        if ws and not ws.closed:
            await ws.send_bytes(data)

    async def send_info(self, info_text: str):
        await self.send_bytes(b'\x03' + info_text.encode('utf-8'))

    async def handle_chat(self, request: web.Request):
        global ws
        ws = web.WebSocketResponse()
        await ws.prepare(request)

        async def recv_loop():
            nonlocal close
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
                    kind = message[0]
                    if kind == 1:  # audio
                        payload = message[1:]
                        opus_reader.append_bytes(payload)
                        if self.status != ChatStatus.STREAM:
                            # 消耗掉此时的音频避免lag
                            opus_reader.read_pcm()
                    elif kind == 3: # method call
                        payload = message[1:]
                        payload = payload.decode('utf-8')
                        if hasattr(self, payload) and callable(getattr(self, payload)):
                            method = getattr(self, payload)
                            log("info", f"calling method {payload}...")
                            asyncio.create_task(method())
                        else:
                            log("warning", f"unknown method call {payload}")
                    else:
                        log("warning", f"unknown message kind {kind}")
            finally:
                log("info", "closing the connection...")
                close = True
                if len(text_streamer.token_cache) > 0:
                    text_streamer.end()
                task = asyncio.create_task(self.update_user_info())
                task.add_done_callback(lambda t: log("info", f"user info updated: {t.result()}"))
                log("info", "connection closed")

        async def opus_loop():
            self.status = ChatStatus.IDLE
            await self.reset_system_state()
            log("info", "waiting for customer...")
            await self.send_info("waiting for customer...")
            while not close and await self.get_system_state() == 'idle':
                await asyncio.sleep(0.5)
            while not (prompt_dict := await self.get_system_prompt()):
                await asyncio.sleep(0.5)
            self.system_prompt_text = prompt_dict["text"]
            self.system_prompt_ids = prompt_dict["ids"]
            log("info", f"got system prompt: {self.system_prompt_text}")
            await self.send_info("start streaming...")
            self.status = ChatStatus.STREAM

            pcm_buffer = np.zeros((0,), dtype=np.float32)
            while not close:
                await asyncio.sleep(0.001)
                pcm = opus_reader.read_pcm()

                if pcm is None:
                    continue

                pcm_buffer = np.concatenate((pcm_buffer, pcm))
                while pcm_buffer.shape[-1] >= self.frame_size:
                    self.input_queue.put(pcm_buffer[: self.frame_size])
                    pcm_buffer = pcm_buffer[self.frame_size :]

        @torch.no_grad()
        def decode_thread():
            last_system_prompt_ids = None
            while not close:
                try:
                    chunk = self.input_queue.get(timeout=0.01)
                    size = self.input_queue.qsize()
                except queue.Empty:
                    continue

                if self.system_prompt_ids and self.system_prompt_ids != last_system_prompt_ids:
                    system_prompt_step(self.system_prompt_ids)
                    last_system_prompt_ids = self.system_prompt_ids
                    self.snapshot_system_prompt_text = self.system_prompt_text # save for snapshot

                be = time.perf_counter()
                decode_result = decode_step(chunk)
                for output_pcm, text_token in decode_result:
                    opus_writer.append_pcm(output_pcm)
                    text_token_id = text_token[0][0].item()
                    if text_token_id not in (0, 3):
                        if text_token_id != self.lm_gen.lm_model.config.mm_token_info.text_wait_token_id:
                            running_loop.call_soon_threadsafe(text_streamer.put, text_token)
                        elif len(text_streamer.token_cache) > 0:
                            running_loop.call_soon_threadsafe(text_streamer.end)
                log("info", f"frame handled in {1000 * (time.perf_counter() - be):.1f}ms, buffer size {size}")

        def system_prompt_step(system_prompt_ids: list):
            be = time.perf_counter()
            self.lm_gen.update_system_prompt_ids_step(system_prompt_ids)
            log("info", f"system prompt updated in {1000 * (time.perf_counter() - be):.1f}ms")

        def decode_step(chunk):
            output_list = []
            self.memory_writer.add_listen_pcm(chunk)
            chunk = torch.from_numpy(chunk).to(torch.float32)
            chunk = chunk.to(device=self.device)[None, None]

            codes = self.mimi.encode(chunk)
            for c in range(codes.shape[-1]):
                try:
                    alert_tokens = self.alert_queue.get(block=False)
                except queue.Empty:
                    alert_tokens = None
                tokens = self.lm_gen.step(codes[:, :, c : c + 1], alert_tokens)

                if tokens is None:
                    self.memory_writer.add_speak_pcm(np.zeros((1920,), dtype=np.float32))
                    continue
                assert tokens.shape[1] == 9  # self.lm_gen.lm_model.dep_q + 1
                main_pcm = self.mimi.decode(tokens[:, 1:])
                main_pcm = main_pcm.cpu()
                output_pcm = main_pcm[0, 0].numpy()
                text_token = tokens[:, 0]
                output_list.append((output_pcm, text_token))
                self.memory_writer.add_speak_pcm(output_pcm)

            return output_list

        async def audio_loop():
            while not close:
                await asyncio.sleep(0.001)
                msg = opus_writer.read_bytes()
                if len(msg) > 0:
                    await self.send_bytes(b"\x01" + msg)

        async def text_loop():
            while not close:
                await asyncio.sleep(0.001)
                if len(text_streamer.token_cache) == 0:
                    continue
                async for text in text_streamer:
                    if text != "":
                        self.memory_writer.set_writing(True)
                        await self.detect_toolcall(text)
                        msg = b"\x02" + bytes(text, encoding="utf8")
                        log("info", f"text token {repr(text)}")
                        await self.send_bytes(msg)
                await self.send_bytes(b"\x02\n")

        async def prompt_loop():
            while not close:
                if self.system_prompt_text:
                    prompt_dict = await self.get_system_prompt()
                    if self.memory_writer.is_speaking or self.memory_writer.is_writing:
                        # 说话时不切换prompt
                        prompt_dict = None
                    else:
                        # 空闲时开始add alerts
                        alerts = self.alerts[:]
                        self.alerts = []
                        for alert in alerts:
                            self.add_alert(alert)
                    if prompt_dict and prompt_dict["text"] != self.system_prompt_text:
                        self.system_prompt_text = prompt_dict["text"]
                        self.system_prompt_ids = prompt_dict["ids"]
                        log("info", "system prompt change detected")
                await asyncio.sleep(2.0)

        async def gesture_loop():
            bot_is_speaking = False
            while not close:
                if not bot_is_speaking and self.memory_writer.bot_is_speaking:
                    bot_is_speaking = True
                    await self.gesture_start()
                elif bot_is_speaking and not self.memory_writer.bot_is_speaking:
                    bot_is_speaking = False
                    await self.gesture_stop()
                await asyncio.sleep(1.0)

        log("info", "accepted connection")
        close = False
        async with self.lock:
            opus_writer = sphn.OpusStreamWriter(self.mimi.sample_rate)
            opus_reader = sphn.OpusStreamReader(self.mimi.sample_rate)
            text_streamer = AsyncTextIteratorStreamer(self.tokenizer)
            self.mimi.reset_streaming()
            self.lm_gen.reset_streaming()
            self.memory_writer.init_buffer()
            self.input_queue.queue.clear()
            self.alert_queue.queue.clear()
            self.system_prompt_text = ""
            self.system_prompt_ids = []
            self.alerts = []
            running_loop = asyncio.get_running_loop()
            decode_loop = asyncio.to_thread(decode_thread)
            # Send the handshake.
            await self.send_bytes(b"\x00")
            await asyncio.gather(
                decode_loop,
                opus_loop(),
                recv_loop(),
                audio_loop(),
                text_loop(),
                prompt_loop(),
                gesture_loop(),
            )
        log("info", "done with connection")
        return ws


    async def handle_settings(self, request: web.Request):
        try:
            settings = await request.json()
        except json.JSONDecodeError:
            return web.json_response({"error": "Invalid JSON"}, status=400)

        if self.lock.locked():
            return web.json_response({"error": "Server is busy, please try again later."}, status=503)

        self.settings = settings
        print("-->")
        print(json.dumps(settings, ensure_ascii=False, indent=2))
        for key, value in settings.items():
            if key == "use_video":
                continue
            try:
                self.lm_gen.__setattr__(key, value)
            except Exception as e:
                print(e)
        print("<--")
        return web.json_response({"status": "success"})

    async def handle_info(self, request: web.Request):
        return web.json_response({"echov_path": self.args.echov_path})


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="0.0.0.0", type=str)
    parser.add_argument("--port", default=9099, type=int)
    parser.add_argument("--static", type=str)
    parser.add_argument(
        "--device",
        type=str,
        default="cuda",
        help="Device on which to run, defaults to 'cuda'.",
    )
    parser.add_argument(
        "--ssl",
        type=str,
        help=(
            "use https instead of http, this flag should point to a directory "
            "that contains valid key.pem and cert.pem files"
        ),
    )
    parser.add_argument(
        "--mimi-path",
        type=str,
        default="ckpts/mimi",
        help=(
            "the model path of mimi, default is ckpts/mimi"
        ),
    )
    parser.add_argument(
        "--echov-path",
        type=str,
        required=True,
        help=(
            "the HF model path of echo-v"
        ),
    )
    parser.add_argument(
        "--manager-url",
        type=str,
        default="http://localhost:9100",
        help=(
            "the URL of the manager server"
        ),
    )

    args = parser.parse_args()
    seed_all(42)

    state = ServerState(args)
    log("info", "warming up the model")
    state.warmup()

    app = web.Application()
    app.on_shutdown.append(state.on_shutdown)

    app.router.add_get("/api/chat", state.handle_chat)
    app.router.add_get("/api/info", state.handle_info)
    app.router.add_post("/api/settings", state.handle_settings)

    static_path: Path | None = None
    if args.static is None:
        log("info", "retrieving the static content")
        dist_tgz = hf_hub_download("kyutai/moshi-artifacts", "dist.tgz")
        dist_tgz = Path(dist_tgz)
        dist = dist_tgz.parent / "dist"
        if not dist.exists():
            with tarfile.open(dist_tgz, "r:gz") as tar:
                tar.extractall(path=dist_tgz.parent)
        static_path = Path(dist)
    elif args.static != "none":
        # When set to the "none" string, we don't serve any static content.
        static_path = Path(args.static)

    if static_path is not None:
        async def handle_root(_):
            return web.FileResponse(static_path / "index.html")

        log("info", f"serving static content from {static_path}")
        app.router.add_get("/", handle_root)
        app.router.add_static(
            "/", path=static_path, follow_symlinks=True, name="static"
        )

    protocol = "http"
    ssl_context = None
    if args.ssl is not None:
        import ssl
        ssl_path = Path(args.ssl)

        ssl_context = ssl.create_default_context(ssl.Purpose.CLIENT_AUTH)
        cert_file = ssl_path / "cert.pem"
        key_file = ssl_path / "key.pem"
        ssl_context.load_cert_chain(certfile=cert_file, keyfile=key_file)
        protocol = "https"

    log("info", f"Access the Web UI directly at {protocol}://{args.host}:{args.port}")
    web.run_app(app, host=args.host, port=args.port, ssl_context=ssl_context)


if __name__ == "__main__":
    main()
