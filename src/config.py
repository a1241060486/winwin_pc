from transformers import AutoModelForSequenceClassification, AutoTokenizer
import torch
from typing import Dict, Any

class ModelConfig:
    """模型参数设置"""

    # 模型
    model = AutoModelForSequenceClassification.from_pretrained("bin6218/winwin_production_classification")
    
    # 分词器
    tokenizer = AutoTokenizer.from_pretrained("bin6218/winwin_production_classification")
    
    # 类别
    label_list = ['即饮奶茶', '即饮茶', '硬糖', '牙膏', '非冷藏即饮果汁', '冷藏即饮果汁', '白酒', '方便面', '软糖', '口香糖']


    @classmethod
    def from_dict(cls, config_dict:Dict[str, Any]) -> 'ModelConfig':
        return cls(**config_dict)
    
    def to_dict(self):
        return {
            "model":self.model,
            "tokenizer":self.tokenizer,
            "label_list":self.label_list
        }

# 默认实例配置
DEFAULT_CONFIG = ModelConfig()
