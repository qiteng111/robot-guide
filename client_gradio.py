# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "fastrtc==0.0.21",
#     "gradio==5.45.0",
#     "opencv-python-headless",
#     "sphn<0.2.0",
# ]
# ///
import argparse
import asyncio
import time
import os
from pathlib import Path
from typing import Literal, cast

import cv2
import numpy as np
import requests
import sphn
from numpy.typing import NDArray

try:
    import gradio as gr
    from websockets.asyncio.client import connect
    from fastrtc import AdditionalOutputs, AsyncAudioVideoStreamHandler, WebRTC, wait_for_item
except ImportError:
    raise ImportError("Please install fastrtc>=0.0.21 to run this script.")

# See https://fastrtc.org/deployment/ for instructions on how to set the rtc_configuration
# variable for deployment on cloud platforms like Heroku, Spaces, etc.
"""
Usage:
python client_gradio_visualchat.py --url=http://10.3.3.117:8992 --time-limit 300 --use-turn-server --port 50000
"""


VIDEO_FPS = 2

rtc_configuration = None


def encode_image(image: NDArray) -> bytes:
    _, buffer = cv2.imencode('.jpg', image)
    return buffer.tobytes()


class EchoHandler(AsyncAudioVideoStreamHandler):
    def __init__(
        self,
        url: str,
        vision_url: str,
        expected_layout: Literal["mono", "stereo"] = "mono",
        output_sample_rate: int = 24000,
        output_frame_size: int = 480,
    ) -> None:
        self.url = url
        self.vision_url = vision_url
        proto, without_proto = self.url.split("://", 1)
        _, vision_without_proto = self.vision_url.split("://", 1)
        if proto in ["ws", "http"]:
            proto = "ws"
        elif proto in ["wss", "https"]:
            proto = "wss"

        self.output_chunk_size = 1920
        self.ws = None
        self.ws_url = f"{proto}://{without_proto}/api/chat"
        self.ws_vision = None
        self.ws_vision_url = f"{proto}://{vision_without_proto}/ws/vision"
        self.stream_reader = sphn.OpusStreamReader(output_sample_rate)
        self.stream_writer = sphn.OpusStreamWriter(output_sample_rate)
        self.output_queue = asyncio.Queue()
        self.output_buffer = None

        self.video_queue = asyncio.Queue()
        self.last_frame = np.zeros((480, 640, 3), dtype=np.uint8)
        self.last_frame_time = 0
        self.video_frame_count = 0
        super().__init__(
            expected_layout,
            output_sample_rate,
            output_frame_size,
            input_sample_rate=24000,
        )

    async def receive(self, frame: tuple[int, NDArray]) -> None:
        if not self.ws:
            return
        _, array = frame
        array = array.squeeze().astype(np.float32) / 32768.0
        self.stream_writer.append_pcm(array)
        bytes = b"\x01" + self.stream_writer.read_bytes()
        await self.ws.send(bytes)

    async def emit(self) -> tuple[int, NDArray] | AdditionalOutputs | None:
        return await wait_for_item(self.output_queue)

    async def video_receive(self, frame: NDArray) -> None:
        self.video_queue.put_nowait(frame)
        if (
            self.ws_vision
            and time.time() - self.last_frame_time >= 1
        ):
            self.last_frame_time = time.time()
            await self.ws_vision.send(encode_image(frame))
            self.video_frame_count += 1

    async def video_emit(self):
        try:
            frame = self.video_queue.get_nowait()
            self.last_frame = frame
            return frame
        except asyncio.QueueEmpty:
            return self.last_frame

    def copy(self) -> AsyncAudioVideoStreamHandler:
        return EchoHandler(
            self.url,
            self.vision_url,
            self.expected_layout,  # type: ignore
            self.output_sample_rate,
            self.output_frame_size,
        )

    async def start_up(self):
        self.ws = await connect(self.ws_url, proxy=None)
        self.ws_vision = await connect(self.ws_vision_url, proxy=None)
        async for message in self.ws:
            if len(message) == 0:
                continue
            kind = message[0]
            if kind == 1: # audio
                payload = message[1:]
                self.stream_reader.append_bytes(payload)
                pcm = self.stream_reader.read_pcm()
                if self.output_buffer is None:
                    self.output_buffer = pcm
                else:
                    self.output_buffer = np.concatenate((self.output_buffer, pcm))
                while self.output_buffer.shape[-1] >= self.output_chunk_size:
                    self.output_queue.put_nowait((
                        self.output_sample_rate,
                        self.output_buffer[: self.output_chunk_size].reshape(1, -1),
                    ))
                    self.output_buffer = np.array(
                        self.output_buffer[self.output_chunk_size :]
                    )
            elif kind == 2: # text
                payload = cast(bytes, message[1:])
                payload = payload.decode()
                print(payload, flush=True, end='')
            elif kind == 3: # user_info
                payload = cast(bytes, message[1:])
                payload = payload.decode()
                print(f"[Info]: {payload}", flush=True)
                self.output_queue.put_nowait(AdditionalOutputs(payload))

    async def shutdown(self) -> None:
        if self.ws:
            await self.ws.close()
            self.ws = None
        if self.ws_vision:
            await self.ws_vision.close()
            self.ws_vision = None


def main():
    parser = argparse.ArgumentParser("client_gradio")
    parser.add_argument("--url", type=str, help="URL to moshi server.")
    parser.add_argument("--vision-url", type=str, help="URL to vision server.")
    parser.add_argument(
        "--use-turn-server", action="store_true", help="whether to use turn server."
    )
    parser.add_argument(
        "--time-limit", type=int, default=180, help="conversation time limit"
    )
    parser.add_argument(
        "--host", type=str, default="0.0.0.0", help="serving host"
    )
    parser.add_argument(
        "--port", type=int, default=50000, help="serving port"
    )
    parser.add_argument(
        "--ssl_certfile", type=str, default='./ssl/public.crt', help="ssl certfile path"
    )
    parser.add_argument(
        "--ssl_keyfile", type=str, default='./ssl/privatekey.pem', help="ssl keyfile path"
    )
    args = parser.parse_args()
    if args.use_turn_server:
        global rtc_configuration
        rtc_configuration = {
            "iceServers": [
                {
                    "urls": "turn:115.190.107.191:3478",
                    "username": "cofe",
                    "credential": "EAw0rZ1GW0bQUj6m",
                }
            ]
        }

    http_url = args.url
    if http_url.startswith("ws"):
        http_url = http_url.replace("ws", "http", 1)

    def get_model_path():
        try:
            response = requests.get(f"{http_url}/api/info")
            if response.status_code == 200:
                model_path = response.json()["echov_path"]
                return model_path
            else:
                return f"获取模型路径失败：{response.text}"
        except Exception as e:
            return f"获取模型路径出错：{str(e)}"

    with gr.Blocks() as demo:
        gr.HTML(
            f"""
        <div style='text-align: center'>
            <h1>
                Talk To Echo (Powered by FastRTC ⚡️)
            </h1>
            <p>
                Each conversation is limited to {args.time_limit} seconds. Once the time limit is up you can rejoin the conversation.
            </p>
        </div>
        """
        )

        gr.Textbox(get_model_path, label="Model Path")
        user_info = gr.Textbox(label="User Info")

        webrtc = WebRTC(
            label="Video Chat",
            modality="audio-video",
            mode="send-receive",
            rtc_configuration=rtc_configuration,
        )

        with gr.Accordion("Generation Settings", open=False):
            with gr.Row():
                use_sampling = gr.Checkbox(label="Use Sampling", value=True)

            with gr.Row():
                with gr.Column():
                    gr.Markdown("### Audio Settings")
                    temp_audio = gr.Slider(
                        minimum=0, maximum=2, value=0.1, label="Temperature"
                    )
                    top_k_audio = gr.Slider(
                        minimum=0, maximum=1000, step=1, value=0, label="Top K"
                    )
                    top_p_audio = gr.Slider(
                        minimum=0, maximum=1, value=0.9, label="Top P"
                    )
                    repetition_penalty_audio = gr.Slider(
                        minimum=0, maximum=2, value=1.2, label="Repetition Penalty"
                    )
                    repetition_penalty_window_audio = gr.Slider(
                        minimum=-1, maximum=100, step=1, value=50, label="Repetition Penalty Window"
                    )

                with gr.Column():
                    gr.Markdown("### Text Settings")
                    temp_text = gr.Slider(
                        minimum=0, maximum=2, value=0.01, label="Temperature"
                    )
                    top_k_text = gr.Slider(
                        minimum=0, maximum=100, step=1, value=0, label="Top K"
                    )
                    top_p_text = gr.Slider(
                        minimum=0, maximum=1, value=1.0, label="Top P"
                    )
                    repetition_penalty_text = gr.Slider(
                        minimum=0, maximum=2, value=1.1, label="Repetition Penalty"
                    )
                    repetition_penalty_window_text = gr.Slider(
                        minimum=-1, maximum=100, step=1, value=50, label="Repetition Penalty Window"
                    )

        def update_settings(*args):
            return {
                "use_sampling": args[0],
                "temp_audio": args[1],
                "temp_text": args[2],
                "top_k_audio": args[3],
                "top_k_text": args[4],
                "top_p_audio": args[5],
                "top_p_text": args[6],
                "repetition_penalty_audio": args[7],
                "repetition_penalty_text": args[8],
                "repetition_penalty_window_audio": args[9],
                "repetition_penalty_window_text": args[10],
            }

        def on_settings_change(settings):
            try:
                response = requests.post(f"{http_url}/api/settings", json=settings)
                if response.status_code == 200:
                    print("设置已更新为:", settings)
                else:
                    print(f"设置更新失败：{response.text}")
            except Exception as e:
                print(f"设置更新出错：{str(e)}")
            return None

        settings = gr.State({})

        settings.change(
            fn=on_settings_change,
            inputs=[settings],
            outputs=None,
        )

        all_inputs = [
            use_sampling,
            temp_audio,
            temp_text,
            top_k_audio,
            top_k_text,
            top_p_audio,
            top_p_text,
            repetition_penalty_audio,
            repetition_penalty_text,
            repetition_penalty_window_audio,
            repetition_penalty_window_text,
        ]

        demo.load(
            fn=update_settings,
            inputs=all_inputs,
            outputs=settings,
        )

        for input_component in all_inputs:
            input_component.change(
                fn=update_settings,
                inputs=all_inputs,
                outputs=settings,
            )

        webrtc.stream(
            EchoHandler(args.url, args.vision_url),
            inputs=[webrtc],
            outputs=[webrtc],
            time_limit=args.time_limit,
        )

        webrtc.on_additional_outputs(
            fn=lambda x: x,
            outputs=[user_info],
        )

        if os.path.exists(args.ssl_certfile) and os.path.exists(args.ssl_keyfile):
            demo.launch(
                server_name=args.host,
                server_port=args.port,
                ssl_certfile=args.ssl_certfile,
                ssl_keyfile=args.ssl_keyfile,
                ssl_verify=False,
            )
        else:
            demo.launch(
                server_name=args.host,
                server_port=args.port,
            )


if __name__ == "__main__":
    main()
