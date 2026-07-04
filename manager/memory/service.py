import json
import time
import re
from datetime import datetime
from pathlib import Path

import faiss
import numpy as np
import requests

from shared.config import LLM_API_KEY, LLM_BASE_URL, LLM_MODEL, DEEPFACE_BASE_URL
from ..utils import log, b64encode_image
from .utils import OpenAIClient, gpt_summarize_transcript, gpt_shopping_preference_analysis, gpt_extract_username


DEFAULT_FACE_PARAMS = {
    'model_name': 'Facenet512',
    'detector_backend': 'centerface',
    'enforce_detection': False,
    'align': True
}


def deepface_represent(img: bytes):
    data = {
        'img': b64encode_image(img)
    }
    data.update(DEFAULT_FACE_PARAMS)
    r = requests.post(DEEPFACE_BASE_URL + '/represent', json=data)
    return r.json().get('results', [])


class MemoryService:
    def __init__(self, device='cuda'):
        self.device = device
        self.face_emb_dim = 512
        self.face_similarity_threshold = 0.65
        self.face_confidence_threshold = 0.8

        self.openai_client = OpenAIClient(api_key=LLM_API_KEY, base_url=LLM_BASE_URL)

        self.personality_list = Path('resources/personality.txt').read_text().strip().split('\n')

        self.face_index = faiss.IndexFlatIP(self.face_emb_dim) # 人脸检索索引
        self.retrieve_map: dict[str, dict] = {}
        self.current_face_id = -1
        self.current_update_time = 0
        self.change_count = 0
        self.enable_update = True

    def reset(self):
        self.current_face_id = -1
        self.current_update_time = 0
        self.change_count = 0
        self.enable_update = True

    def load_parameters(self):
        db_path = Path('resources/db')
        retrieve_map_path = db_path / 'retrieve_map.json'
        if retrieve_map_path.exists():
            log('info', 'loading retrieve_map')
            self.retrieve_map = json.loads(retrieve_map_path.read_text())

        face_index_path = db_path / 'face_index.faiss'
        if face_index_path.exists():
            log('info', 'loading face_index')
            self.face_index = faiss.read_index(str(face_index_path))

    def save_parameters(self):
        db_path = Path('resources/db')
        db_path.mkdir(parents=True, exist_ok=True)
        retrieve_map_path = db_path / 'retrieve_map.json'
        retrieve_map_path.write_text(json.dumps(self.retrieve_map, ensure_ascii=False, indent=2))

        face_index_path = db_path / 'face_index.faiss'
        faiss.write_index(self.face_index, str(face_index_path))
        log('info', 'parameters saved')

    def clear_memory(self):
        self.face_index = faiss.IndexFlatIP(self.face_emb_dim)
        self.retrieve_map = {}
        self.save_parameters()
        log('info', 'memory cleared')

    def get_memory(self):
        return self.retrieve_map

    def load_preset(self):
        preset_path = Path('resources/person_fact_1000_v1_w_preference.json')
        preset_list = json.loads(preset_path.read_text())
        preset_dict = {item['person']: item for item in preset_list}
        users_dir = Path('resources/users')
        users_dir.mkdir(parents=True, exist_ok=True)
        for user_photo in list(users_dir.glob('*.jpg')) + list(users_dir.glob('*.png')):
            user_name = user_photo.stem
            if user_name in preset_dict:
                log('info', f'loading preset for {user_name}')
                img_bytes = user_photo.read_bytes()
                results = deepface_represent(img_bytes)
                result = results[0]
                if result['face_confidence'] < self.face_confidence_threshold:
                    log('warning', f'face_confidence={result["face_confidence"]:<.2f} no face detected in {user_photo}')
                    continue
                embedding = np.array(result['embedding'], dtype=np.float32)
                embedding = embedding / np.linalg.norm(embedding)
                _, idx = self.retrieve_face(embedding)
                if idx == -1: # new face
                    self.face_index.add(embedding.reshape(1, -1))
                    id_new = len(self.retrieve_map)
                    info = preset_dict[user_name]
                    info['user_id'] = id_new
                    info['face_confidence'] = result['face_confidence']
                    self.retrieve_map[str(id_new)] = info
                    log('info', f'new face {id_new} for {user_name} added')
                    self.save_parameters()
            else:
                log('warning', f'preset not found for {user_name}')

    def warmup(self):
        log('info', 'warming up the model')
        elon_img = Path('resources/elon1.png').read_bytes()
        deepface_represent(elon_img)

    def log(self, level: str, message: str):
        face_id_str = str(self.current_face_id) if self.current_face_id >= -1 else "None"
        log(level, f'[{face_id_str}] ' + message)

    def retrieve_face(self, face_emb) -> tuple[float, int]:
        '''
            以face_emb作为query进行人脸检索: 寻找所有key中相似度最大的id，大于threshold则返回id，否则返回-1
            face_emb: np.array, dim=512
        '''
        D, I = self.face_index.search(face_emb.reshape(1, -1).astype(np.float32), k=1)
        sim = float(D[0][0])
        idx = int(I[0][0])
        if sim >= self.face_similarity_threshold:
            # 命中
            return sim, idx
        else:
            # 新人脸
            return -1.0, -1

    def stream_image(self, img_input: bytes):
        results = deepface_represent(img_input)
        result = results[0]
        if result['face_confidence'] < self.face_confidence_threshold:
            self.current_face_id = -1
            self.change_count = 0
            self.log('info', f'face_confidence={result["face_confidence"]:<.2f} no face detected')
            return

        embedding = np.array(result['embedding'], dtype=np.float32)
        embedding = embedding / np.linalg.norm(embedding)

        sim, idx = self.retrieve_face(embedding)
        self.log('info', f'face_confidence={result["face_confidence"]:<.2f}, sim={sim:<.2f}, idx={idx}')
        self.current_update_time = time.time()

        if self.current_face_id != idx or idx == -1:
            self.change_count += 1
        else:
            self.change_count = 0

        if self.change_count >= 3:
            if idx == -1 and self.enable_update: # new face
                self.face_index.add(embedding.reshape(1, -1))
                id_new = len(self.retrieve_map)
                info = {
                    'user_id': id_new,
                    'face_confidence': result['face_confidence'],
                }
                self.retrieve_map[str(id_new)] = info
                idx = id_new
                self.log('info', f'new face {id_new} added')

            self.current_face_id = idx
            self.change_count = 0

            if idx == -1:
                self.log('info', f'New face detected, not recognized')
                return
            user_info = self.retrieve_map[str(idx)]
            user_name = user_info.get('person', 'none')
            self.log('info', f'User(id={idx}, name={user_name}) recognized')

    def register_update(self, user_id: int, transcript: str):
        assert str(user_id) in self.retrieve_map, f"user_id {user_id} not found in retrieve_map"
        last_user_profile = self.retrieve_map[str(user_id)]
        self.log('info', f'user_id {user_id} transcript: {transcript}')
        if len(transcript) >= 50:
            self.retrieve_map[str(user_id)] = self.update_user_profile(transcript, last_user_profile)
            self.save_parameters()
            self.log('info', f'user_id {user_id} profile updated')
        else:
            self.log('info', f'user_id {user_id} transcript too short, profile not updated')

    def get_current_user(self) -> dict | None:
        if self.current_face_id < 0 or (time.time() - self.current_update_time) > 60:
            return None
        current_user_profile = self.retrieve_map[str(self.current_face_id)]
        return current_user_profile

    def update_user_profile(self, transcript: str, old_profile: dict | None = None):
        if old_profile:
            person = old_profile.get("person", "none")
            person_summary_str = old_profile.get("person_summary", None)
            person_summary = person_summary_str.split("\n") if person_summary_str else []
            shopping_preference = old_profile.get("shopping_preference", None)
        else:
            person = "none"
            person_summary = []
            shopping_preference = None
        if person == "none":
            extracted_name = gpt_extract_username(transcript, self.openai_client, LLM_MODEL)
            if extracted_name.lower() != "none":
                person = extracted_name
        timestamp = datetime.now().strftime("%Y年%m月%d日%H时%M分")
        summary = gpt_summarize_transcript(transcript, self.openai_client, LLM_MODEL)
        if summary:
            person_summary.append(f"{timestamp}: {summary}")

        new_shopping_preference = gpt_shopping_preference_analysis(transcript, self.openai_client, LLM_MODEL, shopping_preference, with_timestamp=False)
        shopping_preference = new_shopping_preference if new_shopping_preference else shopping_preference
        normalized_shopping_preference = self.normalize_shopping_preference(shopping_preference)
        shopping_preference = normalized_shopping_preference if normalized_shopping_preference else shopping_preference

        new_profile = old_profile.copy() if old_profile else {}

        new_profile.update({
            "person": person,
            "person_summary": "\n".join(person_summary) if person_summary else None,
            "shopping_preference": shopping_preference,
        })
        return new_profile

    def normalize_shopping_preference(self, shopping_preference_str: str) -> str:
        result = []
        for personality in self.personality_list:
            pattern = personality + r".{1,2}(高|中|低)"
            match = re.search(pattern, shopping_preference_str)
            if match:
                result.append(f"{personality}：{match.group(1)}")
        return "\n".join(result)
