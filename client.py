# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "aiohttp",
#     "numpy",
#     "opencv-python-headless",
#     "requests",
#     "sounddevice",
#     "sphn<0.2.0",
#     "sshkeyboard",
#     "websockets",
# ]
# ///

# Copyright (c) FLM Team, all rights reserved.
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
"""Client for the Echo server."""
import aiohttp
import argparse
import asyncio
import base64
import queue
import sys
import time

import cv2
import numpy as np
import requests
import sphn
import sounddevice as sd

from numpy.typing import NDArray
from sshkeyboard import listen_keyboard, stop_listening
from websockets.asyncio.client import connect, ClientConnection

from inference.utils.camera import video_capture_cv2
from inference.utils.client_utils import log

VIDEO_FPS = 1


class Connection:
    def __init__(
        self,
        ws_uri: str,
        vision_uri: str,
        camera_id: int = 0,
        sample_rate: float = 24000,
        channels: int = 1,
        frame_size: int = 1920,
    ) -> None:
        self.ws_uri = ws_uri
        self.vision_uri = vision_uri
        self.camera_id = camera_id
        self.sample_rate = sample_rate
        self.frame_size = frame_size
        self.channels = channels

        self._done = False

        self._detector = Detector()

        self._in_stream = sd.InputStream(
            samplerate=self.sample_rate,
            channels=self.channels,
            blocksize=self.frame_size,
            callback=self._on_audio_input,
        )

        self._out_stream = sd.OutputStream(
            samplerate=self.sample_rate,
            channels=self.channels,
            blocksize=self.frame_size,
            callback=self._on_audio_output,
        )

        self._opus_writer = sphn.OpusStreamWriter(self.sample_rate)
        self._opus_reader = sphn.OpusStreamReader(self.sample_rate)
        self._output_queue = queue.Queue()
        self._video_queue = queue.Queue()

    def _video_capture_thread(self):
        with video_capture_cv2(self.camera_id) as cap:
            last_time = 0.0
            while not self._done:
                ok, frame = cap.read()
                if not ok:
                    time.sleep(0.1)
                    continue
                now = time.time()
                if now - last_time >= 1 / VIDEO_FPS:
                    last_time = now
                    _, buf = cv2.imencode(".jpg", frame)
                    data = buf.tobytes()
                    self._video_queue.put(data)

    def _video_capture_thread2(self):
        last_time = 0.0
        while not self._done:
            if time.time() - last_time < 1 / VIDEO_FPS:
                time.sleep(0.01)
                continue

            r = requests.get("http://localhost:8000/api/rs/rgb")
            rgb = r.json().get("rgb")
            frame = base64.b64decode(rgb)
            self._video_queue.put(frame)
            last_time = time.time()

    async def _update_settings(self) -> None:
        settings = {
                "use_sampling": True,
                "temp_audio": 0.3,
                "temp_text": 0.001,
                "top_k_audio": 0,
                "top_k_text": 0,
                "top_p_audio": 0.9,
                "top_p_text": 1.0,
                "repetition_penalty_audio": 1.2,
                "repetition_penalty_text": 1.1,
                "repetition_penalty_window_audio": 50,
                "repetition_penalty_window_text": 50,
            }
        async with aiohttp.ClientSession() as session:
            async with session.post(
                    self.ws_uri.replace('ws', 'http', 1).replace('chat', 'settings'),
                    json=settings
                ) as resp:
                if resp.status != 200:
                    log("error", f"Failed to update settings: {resp.status}, {await resp.text()}")
                else:
                    log("info", "Updated settings on server")

    async def _video_send_loop(self, ws: ClientConnection) -> None:
        try:
            while not self._done:
                await asyncio.sleep(0.001)
                try:
                    data = self._video_queue.get(block=False)
                except queue.Empty:
                    await asyncio.sleep(0.1)
                    continue
                await ws.send(data)
        except Exception as e:
            log("error", f"error in _video_send_loop: {e}")
            self._lost_connection()
            return

    async def _send_loop(self, ws: ClientConnection) -> None:
        try:
            while not self._done:
                await asyncio.sleep(0.001)
                msg = self._opus_writer.read_bytes()
                if len(msg) > 0:
                    await ws.send(b"\x01" + msg)
        except Exception as e:
            log("error", f"error in _send_loop: {e}")
            self._lost_connection()
            return

    async def _opus_loop(self) -> None:
        pcm_buffer = np.zeros((0,), dtype=np.float32)
        while not self._done:
            await asyncio.sleep(0.001)
            pcm = self._opus_reader.read_pcm()
            if pcm is None:
                continue
            pcm_buffer = np.concatenate((pcm_buffer, pcm))
            while pcm_buffer.shape[-1] >= self.frame_size:
                self._output_queue.put(pcm_buffer[: self.frame_size])
                pcm_buffer = np.array(pcm_buffer[self.frame_size :])

    async def _recv_loop(self, ws: ClientConnection) -> None:
        try:
            while not self._done:
                await asyncio.sleep(0.001)
                message = await ws.recv()
                if not isinstance(message, bytes):
                    log("warning", f"unsupported message type {type(message)}")
                    continue
                if len(message) == 0:
                    log("warning", "empty message")
                    continue
                kind = message[0]
                if kind == 1:  # audio
                    payload = message[1:]
                    self._opus_reader.append_bytes(payload)
                elif kind == 2:  # text
                    payload = message[1:]
                    payload = payload.decode()
                    print(payload, flush=True, end='')
                elif kind == 3: # info
                    payload = message[1:]
                    payload = payload.decode()
                    log("info", f"{payload}")

        except Exception as e:
            log("error", f"error in _recv_loop: {e}")
            self._lost_connection()
            return

    def _lost_connection(self) -> None:
        if not self._done:
            log("error", "Lost connection with the server!")
            self._done = True

    def _on_audio_input(self, in_data, frames, time_, status) -> None:
        assert in_data.shape == (self.frame_size, self.channels), in_data.shape
        self._opus_writer.append_pcm(in_data[:, 0])

    def _on_audio_output(self, out_data, frames, time_, status) -> None:
        assert out_data.shape == (self.frame_size, self.channels), out_data.shape
        try:
            pcm_data = self._output_queue.get(block=False)
            self._detector.update(pcm_data)
            assert pcm_data.shape == (self.frame_size,), pcm_data.shape
            out_data[:, 0] = pcm_data
        except queue.Empty:
            out_data.fill(0)

    async def run(self) -> None:
        self._detector.reset()

        await self._update_settings()
        with self._in_stream, self._out_stream:
            async with connect(self.ws_uri, proxy=None) as ws, \
                       connect(self.vision_uri, proxy=None) as vision_ws:
                log("info", f"Connected to {self.ws_uri}, vision {self.vision_uri}")
                setattr(self, "ws", ws)
                if self.camera_id >= 0:
                    _video_capture_loop = asyncio.to_thread(self._video_capture_thread)
                else:
                    _video_capture_loop = asyncio.to_thread(self._video_capture_thread2)
                await asyncio.gather(
                    self._opus_loop(),
                    self._recv_loop(ws),
                    self._send_loop(ws),
                    self._video_send_loop(vision_ws),
                    _video_capture_loop,
                )
        log("info", f"Disconnected from the server")

    async def save_snapshot(self) -> None:
        ws: ClientConnection | None = getattr(self, "ws", None)
        if ws:
            await ws.send(b"\x03save_snapshot")


class Detector:
    def __init__(self):
        self._speaking = False
        self._silent_count = 0
        self._speak_count = 0

    def reset(self):
        self._speaking = False
        self._silent_count = 0
        self._speak_count = 0

    def update(self, pcm_data: NDArray):
        energy = np.abs(pcm_data * 32768).mean()
        if energy > 10:
            self._speak_count += 1
            self._silent_count = 0
        else:
            self._silent_count += 1
            self._speak_count = 0
        if not self._speaking and self._speak_count > 8:
            self._speaking = True
        elif self._speaking and self._silent_count > 8:
            self._speaking = False

    @property
    def speaking(self) -> bool:
        return self._speaking


class Client:
    def __init__(self, args):
        self.ws_uri = self._get_uri(args.url, '/api/chat')
        self.vision_uri = self._get_uri(args.vision_url, '/ws/vision')
        self.camera_id = args.camera_id
        self.connection = None

    def _get_uri(self, url: str, path: str) -> str:
        proto = "ws"
        if '://' in url:
            proto, without_proto = url.split('://', 1)
            if proto in ['ws', 'http']:
                proto = "ws"
            elif proto in ['wss', 'https']:
                proto = "wss"
            else:
                log("error", f"The provided URL {url} seems to contain a protocol but it is unknown.")
                sys.exit(1)
        else:
            without_proto = url
        return f"{proto}://{without_proto}{path}"

    async def _on_key_press(self, key: str) -> None:
        if not self.connection and (key == "pagedown" or key == "down"):
            log("info", "Starting session...")
            asyncio.create_task(self._connect())
        elif self.connection and (key == "pageup" or key == "up"):
            log("warning", "Stop current session")
            self.disconnect()
        elif self.connection and key == "s":
            log("info", "Saving snapshot...")
            await self.connection.save_snapshot()
        elif key == "esc" or key == "q":
            self.disconnect()
            stop_listening()

    async def _connect(self):
        try:
            self.connection = Connection(self.ws_uri, self.vision_uri, self.camera_id)
            await self.connection.run()
        except Exception as e:
            log("error", f"Connection error: {e}")
            self.disconnect()

    def disconnect(self):
        if self.connection:
            self.connection._done = True
        self.connection = None

    def run(self) -> None:
        log("info", "Press '↓' to start new session")
        log("info", "Press '↑' to stop the session")
        log("info", "Press 'ESC' to quit")
        log("info", "Press 's' to save snapshot")
        listen_keyboard(self._on_key_press, until=None)


def main():
    parser = argparse.ArgumentParser("client_opus")
    parser.add_argument("--url", type=str, help='URL to moshi server.')
    parser.add_argument("--vision-url", type=str, help='URL to vision server.')
    parser.add_argument("--camera-id", type=int, default=0, help='Camera ID to use.')
    args = parser.parse_args()
    client = Client(args)
    try:
        client.run()
    except KeyboardInterrupt:
        log("warning", "Interrupting, exiting connection.")
        client.disconnect()
    log("info", "All done!")


if __name__ == "__main__":
    main()
