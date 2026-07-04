import json
from collections import OrderedDict
from .fifo_dict import FIFODict


class SystemPrompt(object):
    def __init__(self, tokenizer, meta_info=None, state=None, memory=None,
                state_max_length=None, memory_max_length=None, meta_info_max_length=None, call_response_max_length=None):
        self.tokenizer = tokenizer

        self.state_max_length = state_max_length
        self.memory_max_length = memory_max_length
        self.meta_info_max_length = meta_info_max_length
        self.call_response_max_length = call_response_max_length
        self.call_response = FIFODict(maxsize=5) #暂定
        self.static_call_response = OrderedDict()

        r, c = self.set_meta_info(meta_info)
        if not r:
            raise ValueError(f'meta_info 长度不符合要求: {c}>{self.meta_info_max_length}')

        self.state=[]
        if state is not None:
            r, c = self.set_state(state)
        if not r:
            raise ValueError(f'state 长度不符合要求: {c}>{self.state_max_length}')

        r, c = self.set_memory(memory)
        if not r:
            raise ValueError(f'memory 长度不符合要求: {c}>{self.memory_max_length}')



        # 使用命名占位符，明确指定使用哪些属性
        self.template = '''
# META INFO
"""
{meta_info}
"""

# CURRENT STATE
"""
{state}
"""

# MEMORY INFO
"""
{memory}
"""

# API RESPONSE

## 固定部分
"""
{static_call_response}
"""

## 队列部分
"""
{call_response}
"""

'''


    def get_system_prompt_str(self):
        """生成完整的系统提示字符串"""
        # 处理可能的None值
        meta_str = str(self.meta_info) if self.meta_info is not None else "暂无信息"
        state_str = '->'.join(self.state) if self.state is not None else "初始化状态"
        memory_str = str(self.memory) if self.memory is not None else "暂无记忆"

        # 使用命名参数进行格式化
        return self.template.format(
            meta_info=meta_str,
            state=state_str,
            memory=memory_str,
            static_call_response=self.get_static_call_response_str(),
            call_response=self.get_call_response_str()
        )

    def get_str_token_count(self, text) -> int:
        """获取文本的token数量"""
        if not text:
            return 0
        return len(self.tokenizer.encode(str(text), add_special_tokens=False))


    def get_system_prompt_tokenized(self):
        string = self.get_system_prompt_str()
        tokenized = self.tokenizer.encode(string) + [self.tokenizer.pad_token_id]
        return tokenized

    def set_memory(self, memory):
        token_count = self.get_str_token_count(memory)
        if self.memory_max_length and token_count > self.memory_max_length:
            return False, token_count
        self.memory = memory
        return True, token_count

    def set_meta_info(self, meta_info):
        token_count = self.get_str_token_count(meta_info)
        if self.meta_info_max_length and  token_count> self.meta_info_max_length:
            return False, token_count
        self.meta_info = meta_info
        return True, token_count

    def set_state(self, state):
        token_count = self.get_str_token_count(state)
        if self.state_max_length and token_count > self.state_max_length:
            return False, token_count
        self.state.append(state)
        # print(f'self.state={self.state}')
        return True, token_count

    def set_call_response(self, call_name, response_content):
        self.call_response[call_name] = response_content
        # ori_value = self.call_response.get(call_name, None)
        # self.call_response[call_name] = response_content
        token_count = self.get_str_token_count(self.get_call_response_str())
        if self.call_response_max_length and token_count > self.call_response_max_length:
            return False, token_count, -1
        key_index = list(self.call_response.keys()).index(call_name)
        return True, token_count, key_index

    def set_static_call_response(self, call_name, response_content):
        call_name_stem = call_name.split('?')[0]
        keys_to_delete = []
        for k in self.static_call_response:
            if k.startswith(call_name_stem):
                keys_to_delete.append(k)
        for k in keys_to_delete:
            del self.static_call_response[k]
        self.static_call_response[call_name] = response_content
        token_count = self.get_str_token_count(self.get_static_call_response_str())
        if self.call_response_max_length and token_count > self.call_response_max_length:
            return False, token_count, -1
        key_index = list(self.static_call_response.keys()).index(call_name)
        return True, token_count, key_index


    def get_call_response_str(self):
        return '\n\n---\n\n'.join([f'{i}. [{key}]\n{json.dumps(value, ensure_ascii=False, indent=2)}' for i, (key, value) in enumerate(self.call_response.items())])
    def get_static_call_response_str(self):
        return '\n\n---\n\n'.join([f'{i}. [{key}]\n{json.dumps(value, ensure_ascii=False, indent=2)}' for i, (key, value) in enumerate(self.static_call_response.items())])


if __name__=='__main__':
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained('/share/project/jiangxin/models/pretrained_models/Qwen2.5-VL-3B-Instruct/')
    sp = SystemPrompt(tokenizer, meta_info='\n%'*10, state='\n%'*10, memory='\n%'*12,
            state_max_length=20, memory_max_length=50, meta_info_max_length=20)
    print(sp.get_system_prompt_str())