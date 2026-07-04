from datetime import datetime
from enum import Enum
from pathlib import Path

from transformers import AutoTokenizer
from .system_prompt import SystemPrompt

class SystemState(Enum):
    idle = "idle"
    greeting = "greeting"
    navigating = "navigating"
    showing_product = "showing_product"
    checkout = "checkout"
    farewell = "farewell"


class SystemStateService:
    def __init__(self, tokenizer_path: str):
        self._current_state: SystemState = SystemState.idle
        self._history_states: list[SystemState] = []
        tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)
        self._system_prompt = SystemPrompt(tokenizer, state=SystemState.idle.value)
        self._state_start_time = datetime.now()
        self._alert_list = []

        self._memory_template = '\n当前客户：{name}\n客户资料：\n{person_facts}\n\n会话历史：\n{person_summary}\n\n购物偏好：\n{shopping_preference}\n'

    def reset(self):
        self._current_state = SystemState.idle
        self._history_states = []
        self._system_prompt = SystemPrompt(self._system_prompt.tokenizer, state=SystemState.idle.value)
        self._state_start_time = datetime.now()
        self._alert_list = []

    def set_state(self, new_state_str: str):
        try:
            new_state = SystemState(new_state_str)
        except ValueError:
            raise ValueError(f"Invalid state: {new_state_str}")
        if self.state_can_change(new_state):
            self._system_prompt.set_state(new_state.value)
            self._history_states.append(self._current_state)
            self._current_state = new_state
            if new_state != SystemState.greeting:
                alert = {
                    'text': f'<ALERT>state={new_state.value}</ALERT>',
                    'path': '/api/state?new_state=' + new_state.value,
                    'resp': {"is_complete": True},
                }
                self._alert_list.append(alert)
            self._state_start_time = datetime.now()
        else:
            raise ValueError(f"Cannot change state from {self._current_state.value} to {new_state.value}")

    def state_can_change(self, new_state: SystemState) -> bool:
        # 定义允许的状态转换规则
        allowed_transitions = {
            SystemState.idle: [SystemState.greeting],
            SystemState.greeting: [SystemState.navigating],
            SystemState.navigating: [SystemState.showing_product, SystemState.navigating, SystemState.farewell],
            SystemState.showing_product: [SystemState.navigating, SystemState.farewell],
            SystemState.farewell: [SystemState.idle]
        }
        return new_state in allowed_transitions.get(self._current_state, [])

    def get_current_state(self) -> str:
        return self._current_state.value

    def get_previous_state(self) -> str | None:
        return self._history_states[-1].value if self._history_states else None

    def get_history_states(self) -> list[str]:
        return [state.value for state in self._history_states]

    def get_update_time(self) -> str:
        return self._state_start_time.isoformat()

    def get_status(self) -> dict:
        return {
            "current_state": self.get_current_state(),
            "previous_state": self.get_previous_state(),
            "history_states": [state.value for state in self._history_states],
            "state_start_time": self._state_start_time.isoformat(),
            "state_duration": int((datetime.now() - self._state_start_time).total_seconds())
        }

    def get_system_prompt_str(self) -> str:
        return self._system_prompt.get_system_prompt_str()

    def get_system_prompt_tokenized(self) -> list[int]:
        return self._system_prompt.get_system_prompt_tokenized()

    def get_alert_list_and_clear(self) -> list[dict]:
        alerts = self._alert_list[:]
        self._alert_list = []
        return alerts

    def set_call_response(self, call_name: str, response_content: dict):
        if call_name.startswith('/api/products'):
            _, _, key_index = self._system_prompt.set_static_call_response(call_name, response_content)
            alert_text = f'<ALERT>API RESPONSE 固定部分[{key_index}]</ALERT>'
        else:
            _, _, key_index = self._system_prompt.set_call_response(call_name, response_content)
            alert_text = f'<ALERT>API RESPONSE 队列部分[{key_index}]</ALERT>'
        alert = {
            'text': alert_text,
            'path': call_name,
            'resp': response_content,
        }
        if alert not in self._alert_list:
            self._alert_list.append(alert)

    def set_memory(self, mem_dict: dict | None):
        if not mem_dict or 'person' not in mem_dict:
            self._system_prompt.set_memory('陌生客户')
            return
        mem_str = self._memory_template.format(
            name=mem_dict.get('person', '陌生客户'),
            person_facts='\n'.join(mem_dict['person_fact']) if 'person_fact' in mem_dict else '无',
            # person_profile=mem_dict.get('person_profile', '无'),
            person_summary=mem_dict.get('person_summary', '无'),
            shopping_preference=mem_dict.get('shopping_preference', '无')
        )
        self._system_prompt.set_memory(mem_str)

    def set_persona(self, persona: str):
        api_doc = Path('resources/apis.txt').read_text()
        persona = persona.strip()
        meta_info=f'{persona}你能调用的API如下：\n{api_doc}'
        self._system_prompt.set_meta_info(meta_info)
