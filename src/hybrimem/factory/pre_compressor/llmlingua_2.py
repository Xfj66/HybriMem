from typing import Dict, Optional, List, Union, Any
import numpy as np
from transformers import PreTrainedTokenizerBase
from hybrimem.configs.pre_compressor.llmlingua_2 import LlmLingua2Config
import re


class LlmLingua2Compressor:
    def __init__(self, config: Optional[LlmLingua2Config] = None):
        self.config = config
        try:
            import importlib
            importlib.import_module('llmlingua')
            from llmlingua import PromptCompressor

            if config.llmlingua_config['use_llmlingua2'] is True:
                self._compressor = PromptCompressor(
                    model_name=config.llmlingua_config['model_name'],
                    device_map=config.llmlingua_config['device_map'],
                    use_llmlingua2=config.llmlingua_config['use_llmlingua2'],
                    llmlingua2_config=config.llmlingua2_config
                )
            else:
                self._compressor = PromptCompressor(
                    model_name=config.llmlingua_config['model_name'],
                    device_map=config.llmlingua_config['device_map']
                )
        except Exception as e:
            raise RuntimeError(f"Failed to initialize LlmLingua2Compressor: {str(e)}")

    def _calculate_dynamic_rate(self, content: str) -> float:
        """
        动态感知：基于文本长度与实体密度（数字、大写字母、时间标记）平滑计算
        """
        word_count = len(content.split())

        # 统计文本中的大写实体、日期、数字密度
        entity_matches = re.findall(r'[A-Z][a-z]+|\d+', content)# r'[A-Z][a-zA-Z]*|\d+|[^\w\s]'
        entity_density = len(entity_matches) / max(word_count, 1)

        # 核心逻辑：实体密度越高，越需要保护（提高保留率）
        base_rate = 0.65

        if word_count < 50:
            base_rate = 0.85  # 短文本极大概率全是关键信息，强力保护
        elif word_count < 150:
            base_rate = 0.75
        elif word_count > 400:
            base_rate = 0.55  # 超长文本允许适当多压一些

        # 根据实体密度向上微调（最多提升 0.15）
        dynamic_rate = min(0.9, base_rate + (entity_density * 0.3))
        return round(dynamic_rate, 2)

    def compress(
            self,
            messages: List[Dict[str, str]],
            tokenizer: Union[PreTrainedTokenizerBase, Any, None],
    ) -> List[Dict[str, str]]:

        for mes in messages:
            content = mes.get('content', '')
            if not content or not content.strip():
                continue

            current_rate = self.config.compress_config.get('rate', 0.65)

            if current_rate == "dynamic":
                target_rate = self._calculate_dynamic_rate(content)
            else:
                target_rate = float(current_rate)

            compress_config = {
                'context': [content],
                **self.config.compress_config,
                'rate': target_rate
            }

            try:
                comp_result = self._compressor.compress_prompt(**compress_config)
                comp_content = comp_result['compressed_prompt']
            except Exception as e:
                print(f"compress error, skip this message: {e}")
                comp_content = content

            # 【修复致命伤】：废除暴力的 while 循环折半压缩。
            # 如果依然超过 512，只进行一次温和的降级压缩（rate: 0.6），绝不反复碾压数据
            if tokenizer is not None:
                try:  # while
                    if len(tokenizer.encode(comp_content)) >= 512 and comp_content.strip():
                        new_compress_config = {
                            'context': comp_content,
                            **self.config.compress_config,
                            'rate': 0.6
                        }
                        comp_content = self._compressor.compress_prompt(**new_compress_config)['compressed_prompt']
                except Exception as e:
                    pass

            if comp_content.strip():
                mes['content'] = comp_content.strip()

        return messages

    @property
    def inner_compressor(self):
        return self._compressor