# Copyright (c) Kyutai, all rights reserved.
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

from dataclasses import dataclass, field
from threading import Lock
from typing import Callable

import torch
from transformers import DynamicCache

from ..moshi.utils.sampling import sample_token
from ..moshi.utils.compile import CUDAGraphed
from ..moshi.modules.streaming import StreamingModule
from ..utils.client_utils import log


@dataclass
class _LMGenState:
    cache: torch.Tensor
    forward_text: Callable
    depformer_step: Callable
    past_key_values: DynamicCache = field(default_factory=DynamicCache)
    offset: int = 0
    text_tokens_cache: list = field(default_factory=list)
    audio_speak_tokens_cache: list = field(default_factory=list)

    def reset(self):
        self.cache.zero_()
        self.offset = 0
        self.past_key_values = DynamicCache()
        self.audio_speak_tokens_cache = []
        self.text_tokens_cache = []

    def print_cache(self, max_seq=5):
        print(f'>>>>>>>>cache>>>>>>>>')
        cache_list = self.cache.detach().to('cpu').transpose(1,2).tolist() # B, seq, 17
        for seq in range(min(max_seq, len(cache_list[0]))):
            line = ''.join([f"{i:>6}" for i in cache_list[0][seq]])
            print(f'cache[{seq}]:\t{line}')

class LMGen(StreamingModule[_LMGenState]):
    def __init__(
        self,
        lm_model, #: EchoMForConditionalGeneration,
        use_sampling: bool = True, # 文本和音频统一控制
        temp_audio: float = 0.5,   # 音频温度
        temp_text: float = 0.01,    # 文本温度
        top_k_audio: int = 1,    # 音频top_k
        top_k_text: int = 1,      # 文本top_k
        top_p_audio: float = 0.9,    # 音频top_p
        top_p_text: float = 0.9,      # 文本top_p
        repetition_penalty_audio: float = 1.2, # 音频重复惩罚
        repetition_penalty_text: float = 1.03,  # 文本重复惩罚
        repetition_penalty_window_audio: int = 50,
        repetition_penalty_window_text: int = 50,
        check: bool = False,
    ):
        # assert not lm_model.training, "generation shouldn't be used in training mode."
        super().__init__()

        self.lm_model = lm_model # 改为echom huggingface model

        self.use_sampling = use_sampling
        self.temp_audio = temp_audio
        self.temp_text = temp_text
        self.top_k_audio = top_k_audio
        self.top_k_text = top_k_text
        self.top_p_audio = top_p_audio
        self.top_p_text = top_p_text
        self.repetition_penalty_audio = repetition_penalty_audio
        self.repetition_penalty_text = repetition_penalty_text
        self.repetition_penalty_window_audio = repetition_penalty_window_audio
        self.repetition_penalty_window_text = repetition_penalty_window_text
        self.delays = [0, 0, 1, 1, 1, 1, 1, 1, 1, 0, 1, 1, 1, 1, 1, 1, 1] # TODO 偏移量的可配置
        self.max_delay = max( # 每个轨道上的偏移量的最大值
            self.delays
        )  # with delays, we need to generate a few more time steps.
        self.delays_cuda = torch.tensor(
            self.delays, device=lm_model.device, dtype=torch.long
        )
        self.max_step = 8192
        self.lock = Lock()

    def _init_streaming_state(self, batch_size: int) -> _LMGenState:
        lm_model = self.lm_model
        cache = torch.full( # shape:(1, 17, 3)
            (batch_size, 17, self.max_delay + self.max_step),   # [B, 17(channel), seq?] 听、说、文都在cache中管理，共17轨
            # lm_model.ungenerated_token_id,
            0,
            device=lm_model.device,
            dtype=torch.long,
        )
        # 填充初始token，其中listen[0]在后续step函数中会被外部输入的listen轨数据覆盖
        cache[:, :, 0:1] = lm_model._get_initial_token() # [text_wait] + [2048] x 16

        # disable = lm_model.device.type != 'cuda'
        # graphed_main = CUDAGraphed(lm_model.forward_text, disable=disable)  # TODO 先不管加速的事情，直接用原生的函数
        # graphed_depth = CUDAGraphed(self.depformer_step, disable=disable)

        return _LMGenState(cache, lm_model.forward, self.depformer_step)

    @torch.no_grad()
    def step(self, input_tokens: torch.Tensor, alert_tokens: list[int] | None = None) -> torch.Tensor | None:
        with self.lock:
            return self._step(input_tokens, alert_tokens)

    def _step(self, input_tokens: torch.Tensor, alert_tokens: list[int] | None = None) -> torch.Tensor | None:
        '''
            这里的逻辑参考： https://jwolpxeehx.feishu.cn/sheets/VNUEsnFujhV7HTtiFH9cGAEmnve?sheet=R2ZkY0&rangeId=R2ZkY0_rSFWujrq4H&rangeVer=1
        '''
        state = self._streaming_state
        # print(f'----------step{state.offset}-----------')
        # state.print_cache()
        # print(f'kvcache: {DynamicCache.from_legacy_cache(state.past_key_values).get_seq_length()}')
        if state is None:
            raise RuntimeError(
                "You should wrap those calls with a `with lm_gen.streaming(): ...`."
            )
        lm_model = self.lm_model

        assert input_tokens.dim() == 3, "Shape should be [B, K, T]." # input_tokens只包含listen_ids, 8轨
        B, Ki, S = input_tokens.shape
        assert S == 1, "Only support being given steps one by one." # 原版是每次只forward一步，当我们要集成视觉后，这里需要支持一次性进来“多步”
        # needed_tokens = lm_model.num_codebooks - lm_model.dep_q - 1     # 17-8-1
        needed_tokens = lm_model.config.aud_channel     # listen轨的频道数
        assert (
            Ki == needed_tokens
        ), f"We expect {needed_tokens} tokens from the user stream, got {Ki}." # 外部（server侧）维护并输入过来的只有listen这一个轨；text和speak轨在state.cache维护

        CT = state.cache.shape[2] # cache: [B, 17(channel), seq]

        # 0. 如果有alert_tokens，则将alert_tokens放入文本轨，对应的listen和speak轨填2048
        if alert_tokens is not None:
            alert_length = len(alert_tokens)
            state.cache[:, 0, state.offset:state.offset + alert_length] = torch.tensor(alert_tokens, dtype=torch.long, device=state.cache.device)
            state.cache[:, 1:, state.offset:state.offset + alert_length] = 2048 # speak + listen

        # 1. 把输入的一个step的listen_ids填入cache的9-16轨
        ''' offset                  0       1
            --
            listen [1-7]        |  2048  in[1-7]
            listen [0]          |  in[0]
            speak  [1-7]        |  2048
            speak  [0]          |  slnc
            text   [0]          |  wait
                                    ↑
                                    第一步foward
        '''
        alert_offset = len(alert_tokens) - 1 if alert_tokens is not None else 0
        for q_other in range(input_tokens.shape[1]): # 对listen轨的每个通道
            # k = lm_model.dep_q + 1 + q_other # 这一轨在总共17轨中的第几轨，顺序是: 0 -> text  1-8 -> speak   9-16 -> listen
            k = 1 + lm_model.config.aud_channel + q_other # TODO 改为可配置
            delay = self.delays[k] # 获取这一轨的delay量
            write_position = (state.offset + alert_offset + delay) % CT # 计算出在时间序上的写入位置
            # [B, 轨道index, 序列位置]
            state.cache[:, k, write_position : write_position + 1] = input_tokens[
                :, q_other  # [B, 轨道index]
            ]
        # print('input listen ids update to cache')
        # state.print_cache()

        position = state.offset % CT
        input_ = state.cache[:, :, position : position + alert_offset + 1] # cache: [B, 17(channel), seq]
        # input_ = state.cache[:, :, : position + 1] # cache: [B, 17(channel), seq]
        # input_ : [1(batch), 17(1+8+8)(channel), 1(seq)]
        input_ = input_.permute(0, 2, 1).contiguous()
        # print(f'forward input: {input_.tolist()}')
        model_input = {
            'input_ids': input_[:, :, 0], # text
            'speak_ids': input_[:, :, 1:9], # speak
            'listen_ids': input_[:, :, 9:], # listen
            'past_key_values': state.past_key_values,
            'use_cache': True,
        }
        batch_size, seq_len = input_.shape[:2]
        # kwargs only for the `uni-modal` model:
        # TODO we do not need the visual inputs in the decode loop, it's cached in `past_key_values`.
        model_input["image_ids"] = torch.zeros(batch_size, seq_len, 2, device=input_.device, dtype=torch.long).fill_(value=lm_model.config.mm_token_info.img_emp_token_id)
        model_input["video_ids"] = torch.zeros(batch_size, seq_len, 2, device=input_.device, dtype=torch.long).fill_(value=lm_model.config.mm_token_info.vid_emp_token_id)

        """先不做
        if self.check:
            # Check that we are not feeding in any value that is not generated yet.
            assert not (input_ == lm_model.ungenerated_token_id).any(), (
                state.offset,
                input_,
            )
            assert (input_[:, lm_model.audio_offset :] <= lm_model.card).all(), input_
            assert (input_[:, :1] <= lm_model.text_card).all()
        """

        lm_outputs = state.forward_text(**model_input) # 应该参考generate函数，更新kvcache等
        state.past_key_values = lm_outputs.past_key_values
        last_text_token_logits = lm_outputs.logits[:, -1:, :]
        last_hidden_states = lm_outputs.hidden_states[:, -1, :]
        # 先解码出next text token
        if len(state.text_tokens_cache) == 0:
            rep_window_input_ids = None
        else:
            rep_window_input_ids = torch.concat(state.text_tokens_cache, dim=0).to(dtype=torch.long, device=last_hidden_states.device).unsqueeze(dim=0)
        sampled_text_token = sample_token(
            last_text_token_logits.squeeze(1),
            use_sampling=self.use_sampling,
            temp=self.temp_text,
            top_p=self.top_p_text,
            top_k=self.top_k_text,
            repetition_penalty=self.repetition_penalty_text if rep_window_input_ids is not None else 1.0,
            input_ids=rep_window_input_ids, # [B, S]
            # penalty=[(151666, 10000)] # text wait 惩罚
        )

        state.text_tokens_cache.append(sampled_text_token)
        if len(state.text_tokens_cache) > self.repetition_penalty_window_text:
            state.text_tokens_cache.pop(0)

        sampled_text_token = sampled_text_token[0]  # shape is [B]

        audio_tokens = state.depformer_step(last_hidden_states)

        # ensure we don't overwrite prompt tokens, we only write over ungenerated tokens
        state.offset += (alert_offset + 1)
        position = state.offset % CT

        state.cache[:, 0, position] = sampled_text_token
        state.cache[:, 1 : 9, position] = audio_tokens
        # print(f'decoded audio tokens: {audio_tokens.tolist()}')

        if state.offset <= self.max_delay or alert_tokens is not None:
            return None
        B = state.cache.shape[0]
        gen_delays_cuda = self.delays_cuda[: 8+1]
        index = (
            ((state.offset - self.max_delay + gen_delays_cuda) % CT)
            .view(1, -1, 1)
            .expand(B, -1, 1)
        )
        out = state.cache.gather(dim=2, index=index)
        return out

    def depformer_step(
        self,
        last_hidden_states: torch.Tensor,
    ):
        state = self._streaming_state
        decoded_audio_tokens = torch.empty((1, 0), dtype=torch.long, device=last_hidden_states.device) # [B, 0]

        if len(state.audio_speak_tokens_cache) == 0:
            rep_window_input_ids = None
        else:
            rep_window_input_ids = torch.concat(state.audio_speak_tokens_cache, dim=0).unsqueeze(0).permute(0, 2, 1).to(dtype=torch.long, device=last_hidden_states.device)
        for i in range(self.lm_model.config.aud_channel):
            audio_logits = self.lm_model.forward_audio(
                transformer_output_states=last_hidden_states,
                audio_input_ids=decoded_audio_tokens
            ) # [B, K, vocab_size+1 ]
            current_aud_logit = audio_logits[:, -1:, :]

            sampled_audio_token = sample_token(
                current_aud_logit.squeeze(1), # [B, 1, vocab_size+1 ]
                use_sampling=self.use_sampling,
                temp=self.temp_audio,
                top_p=self.top_p_audio,
                top_k=self.top_k_audio,
                repetition_penalty=self.repetition_penalty_audio if i<=3 and rep_window_input_ids is not None else 1.0,
                # repetition_penalty=self.repetition_penalty_audio if rep_window_input_ids is not None else 1.0,
                input_ids=rep_window_input_ids[:, i] if rep_window_input_ids is not None else None
                ).unsqueeze(1)   # [B, 1, 1(k)]   ->[B, 1(k)]
            decoded_audio_tokens = torch.concat([decoded_audio_tokens, sampled_audio_token], dim=1)   # [B, 0] [B, 1(k)]

        state.audio_speak_tokens_cache.append(decoded_audio_tokens)

        if len(state.audio_speak_tokens_cache) > self.repetition_penalty_window_audio:
            state.audio_speak_tokens_cache.pop(0)
        return decoded_audio_tokens

    @torch.no_grad()
    def visual_step(self, visual_prompt):
        state = self._streaming_state
        for k,v in visual_prompt.items():
            try:
                visual_prompt[k] = v.to(self.lm_model.device)
            except:
                pass
        visual_prompt.update({
            'speak_ids': torch.ones(1, 2, 8,  device=self.lm_model.device, dtype=torch.int32)*2048, # speak
            'listen_ids': torch.ones(1, 2, 8, device=self.lm_model.device, dtype=torch.int32)*2048, # listen
            'past_key_values': state.past_key_values,
            'use_cache': True,
        })
        lm_outputs = state.forward_text(**visual_prompt)
        state.past_key_values = lm_outputs.past_key_values
        log('info', f'visual data forward DONE, kv cache: {DynamicCache.from_legacy_cache(state.past_key_values).get_seq_length()}')
        return None

    def _text_step(self, input_ids: torch.Tensor):
        state = self._streaming_state
        n = input_ids.shape[1]
        input_ids = input_ids.to(self.lm_model.device)
        model_input = {
            "input_ids": input_ids,
            'speak_ids': torch.ones(1, n, 8, device=self.lm_model.device, dtype=torch.int32) * 2048, # speak
            'listen_ids': torch.ones(1, n, 8, device=self.lm_model.device, dtype=torch.int32) * 2048, # listen
            'past_key_values': state.past_key_values,
            'use_cache': True,
        }
        lm_outputs = state.forward_text(**model_input)
        state.past_key_values = lm_outputs.past_key_values
        log('info', f'text {n} tokens forward DONE, kv cache: {DynamicCache.from_legacy_cache(state.past_key_values).get_seq_length()}')

    def _audio_replay_step(self):
        state = self._streaming_state
        lm_model = self.lm_model
        input_ = state.cache[:, :, :state.offset]
        input_ = input_.permute(0, 2, 1).contiguous()

        model_input = {
            'input_ids': input_[:, :, 0], # text
            'speak_ids': input_[:, :, 1:9], # speak
            'listen_ids': input_[:, :, 9:], # listen
            'past_key_values': state.past_key_values,
            'use_cache': True,
        }
        batch_size, seq_len = input_.shape[:2]
        model_input["image_ids"] = torch.zeros(batch_size, seq_len, 2, device=input_.device, dtype=torch.long).fill_(value=lm_model.config.mm_token_info.img_emp_token_id)
        model_input["video_ids"] = torch.zeros(batch_size, seq_len, 2, device=input_.device, dtype=torch.long).fill_(value=lm_model.config.mm_token_info.vid_emp_token_id)

        lm_outputs = state.forward_text(**model_input)
        state.past_key_values = lm_outputs.past_key_values
        log('info', f'audio {seq_len} tokens forward DONE, kv cache: {DynamicCache.from_legacy_cache(state.past_key_values).get_seq_length()}')

    @torch.no_grad()
    def update_system_prompt_ids_step(self, token_ids: list[int]):
        state = self._streaming_state
        state.past_key_values = DynamicCache() # 清空kvcache
        input_ids = torch.tensor(token_ids, dtype=torch.long, device=self.lm_model.device).unsqueeze(0) # [1, L]
        self._text_step(input_ids)

        if state.offset > 0:
            self._audio_replay_step()

    def get_snapshot(self) -> dict:
        with self.lock:
            state = self._streaming_state
            snapshot = {
                'cache': state.cache[:, :, : state.offset].permute(0, 2, 1).tolist(),
                'offset': state.offset,
            }
            return snapshot
