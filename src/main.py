import torch
from config import DEFAULT_CONFIG, ModelConfig

class ProductionClassificationSystem():
    """
    初始化配置
    """
    def __init__(self, config:ModelConfig = None) -> None:
        self.config = config or DEFAULT_CONFIG
        self.model = self.config.model
        self.tokenizer = self.config.tokenizer
        self.label_list = self.config.label_list

    def run(self):
        print("🎇您好！欢迎使用智能商品分类系统\n")
        print("我们会对您输入的商品信息，进行一个分类类别主要有如下十种：")
        print(f"{' '.join(self.label_list)}\n")
        print("若您想要退出系统，请输入以下任意指令：\nexit,quit,退出")

        self.model.eval()
        while True:
            try:
                print("="*60)
                input_user = input("请输入商品信息:\n").strip()
                if input_user in ["exit", "quit", "退出"]:
                    break
                tokenized_input = self.tokenizer(input_user, max_length=50, truncation=True, return_tensors="pt")
                with torch.inference_mode():
                    logits = self.model(**tokenized_input).logits
                label = self.label_list[logits.argmax(axis=-1).item()]
                print(f"该商品为:\n{label}")
            except KeyboardInterrupt:
                break
            except Exception as e:
                print(f"处理问题时出错: {e}")
        print("="*60)
        print("感谢您使用本系统，期待您的下次使用！")

def main():
    try:
        print("🚀正在初始化商品分类系统中...")

        print("初始化模型配置和商品类别...")
        sys = ProductionClassificationSystem()
        print("✅初始化系统完成")

        sys.run()

    except Exception as e:
        print("系统错误：{e}")

if __name__ == '__main__':
    main()
    