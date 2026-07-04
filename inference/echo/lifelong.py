import time
import soundfile as sf
import numpy as np
from numpy.typing import NDArray
from io import BytesIO

from shared.config import FUNASR_SERVER_HOST, FUNASR_SERVER_PORT
from ..utils.funasr import FunasrClient

SILENCE_THRESHOLD = 500
SILENCE_CHANGE_FRAMES = 13
SPEAK_CHANGE_FRAMES = 3
WRITE_TIME_THRESHOLD = 0.5

class MemoryWriter:
    def __init__(self, audio_fs: int = 24000, frame_size: int = 1920):
        self.audio_fs = audio_fs
        self.frame_size = frame_size
        self.funasr = FunasrClient(FUNASR_SERVER_HOST, FUNASR_SERVER_PORT)
        self.speak_pcm = np.array([], dtype=np.int16)
        self.listen_pcm = np.array([], dtype=np.int16)

        self._bot_speak_detector = SpeakDetector()
        self._user_speak_detector = SpeakDetector()
        self._writing = False
        self._writing_update_time = 0

    def init_buffer(self):
        self.speak_pcm = np.array([], dtype=np.int16)
        self.listen_pcm = np.array([], dtype=np.int16)
        self.funasr.prepare(self.audio_fs)

    @property
    def is_speaking(self) -> bool:
        return self.bot_is_speaking or self.user_is_speaking

    @property
    def bot_is_speaking(self) -> bool:
        return self._bot_speak_detector.speaking

    @property
    def user_is_speaking(self) -> bool:
        return self._user_speak_detector.speaking

    @property
    def is_writing(self) -> bool:
        if time.time() - self._writing_update_time < WRITE_TIME_THRESHOLD:
            return self._writing
        return False

    def set_writing(self, writing: bool):
        self._writing = writing
        self._writing_update_time = time.time()

    def _handle_task(self):
        listen_len = len(self.listen_pcm)
        speak_len = len(self.speak_pcm)
        if listen_len < self.frame_size or speak_len < self.frame_size or listen_len != speak_len:
            return

        listen_pcm = self.listen_pcm[-self.frame_size:]
        speak_pcm = self.speak_pcm[-self.frame_size:]
        mixed_pcm = listen_pcm + speak_pcm
        self._bot_speak_detector.update(speak_pcm)
        self._user_speak_detector.update(listen_pcm)
        self.funasr.add_chunk(mixed_pcm.tobytes())

    def add_listen_pcm(self, pcm_chunk: NDArray[np.float32]):
        pcm_int16 = np.int16(pcm_chunk * 32767)
        self.listen_pcm = np.concatenate((self.listen_pcm, pcm_int16))
        self._handle_task()

    def add_speak_pcm(self, pcm_chunk: NDArray[np.float32]):
        pcm_int16 = np.int16(pcm_chunk * 32767)
        self.speak_pcm = np.concatenate((self.speak_pcm, pcm_int16))
        self._handle_task()

    def get_audio(self) -> bytes:
        min_len = min(self.speak_pcm.size, self.listen_pcm.size)
        if min_len < self.frame_size: # 不足一帧
            return b''
        mixed_pcm = self.speak_pcm[:min_len] + self.listen_pcm[:min_len]
        buffer = BytesIO()
        sf.write(buffer, mixed_pcm, self.audio_fs, format="WAV")
        return buffer.getvalue()

    # def _process_stamp_sents(self, role, stamp_sents):
    #     processed = []
    #     for item in stamp_sents:
    #         start = item["start"]
    #         text_seg = item["text_seg"]
    #         punc = item.get("punc", "")
    #         text = text_seg.strip().replace(" ", "") + punc
    #         processed.append((start, role, text))
    #     return processed

    # def get_transcript(self) -> str:
    #     stamp_sents = []
    #     stamp_sents += self._process_stamp_sents("用户", self.listen_asr.get()["stamp_sents"])
    #     stamp_sents += self._process_stamp_sents("AI", self.speak_asr.get()["stamp_sents"])
    #     stamp_sents.sort(key=lambda x: x[0])
    #     # 将连续的文本合并
    #     merged = []
    #     for item in stamp_sents:
    #         if len(merged) == 0:
    #             merged.append(item)
    #         else:
    #             last = merged[-1]
    #             if last[1] == item[1]: # 同一角色
    #                 merged[-1] = (last[0], last[1], last[2] + item[2])
    #             else:
    #                 merged.append(item)
    #     transcript = "\n".join([f"{role}: {text}" for _, role, text in merged])
    #     return transcript

    def get_transcript(self) -> str:
        return self.funasr.get_text()

    def close(self):
        self.funasr.close()


class SpeakDetector:
    def __init__(self):
        self._speaking = False
        self._silent_count = 0
        self._speak_count = 0

    def reset(self):
        self._speaking = False
        self._silent_count = 0
        self._speak_count = 0

    def update(self, pcm_data: NDArray[np.int16]):
        energy = np.abs(pcm_data).mean()
        if energy > SILENCE_THRESHOLD:
            self._speak_count += 1
            self._silent_count = 0
        else:
            self._silent_count += 1
            self._speak_count = 0
        if not self._speaking and self._speak_count > SPEAK_CHANGE_FRAMES:
            self._speaking = True
        elif self._speaking and self._silent_count > SILENCE_CHANGE_FRAMES:
            self._speaking = False

    @property
    def speaking(self) -> bool:
        return self._speaking
