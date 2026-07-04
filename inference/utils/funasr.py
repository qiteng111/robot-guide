import json
import queue
import ssl
import threading
from websockets.sync.client import connect
from .client_utils import log


class FunasrClient:
    def __init__(self, host="127.0.0.1", port=10095):
        self.host = host
        self.port = port
        self._done = False
        self._prepared = False
        ssl_ctx = ssl.create_default_context()
        ssl_ctx.check_hostname = False
        ssl_ctx.verify_mode = ssl.CERT_NONE
        self.websocket = connect(f"wss://{host}:{port}", ssl=ssl_ctx, proxy=None)
        self.msg_queue = queue.Queue()
        self.msg_thread = threading.Thread(target=self._send_thread)
        self.msg_thread.start()


    def prepare(self, audio_fs=24000):
        message = {
            "mode": "offline",
            "wav_name": "default",
            "wav_format": "pcm",
            "audio_fs": audio_fs,
            "is_speaking": True,
            "itn": True
        }
        self.websocket.send(json.dumps(message))
        self._prepared = True

    def _send_thread(self):
        try:
            while not self._done:
                try:
                    msg = self.msg_queue.get(timeout=0.01)
                except queue.Empty:
                    continue
                self.websocket.send(msg)
        except Exception as e:
            log("warning", str(e))

    def add_chunk(self, chunk: bytes):
        if not self._prepared:
            raise RuntimeError("FunasrClient not prepared. Call prepare() before add_chunk().")
        self.msg_queue.put(chunk)

    def get(self) -> dict:
        if not self._prepared:
            raise RuntimeError("FunasrClient not prepared. Call prepare() before get().")
        self.websocket.send(json.dumps({"is_speaking": False}))
        msg = self.websocket.recv()
        self._prepared = False
        msg = json.loads(msg)
        return msg

    def get_text(self) -> str:
        return self.get()["text"]

    def close(self):
        self._done = True
        self.msg_thread.join()
        self.websocket.close()
