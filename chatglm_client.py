import os
from zhipuai import ZhipuAI
from dotenv import load_dotenv#找到env文件，
import logging
# 自动读取 .env 文件里的 API_KEY
load_dotenv()#找到env文件，把里面的内容读取到环境变量中
API_KEY = os.getenv("ZHIPU_API_KEY")

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
class ChatGLMClient:
    def __init__(self, api_key=API_KEY, model="glm-4"):
        if not api_key:
            logging.error("No API key provided")
            raise ValueError("❌ 没有找到 API Key，请检查 .env 文件")
        self.client = ZhipuAI(api_key=api_key)
        self.model = model
        self.history = []  # 用于保存对话历史

    def ask(self, user_input: str,role:str = '你是一个AI助手') -> str:
        """向 ChatGLM 提问，并返回答案"""
        try:
            self.history.append({"role": "user", "content": user_input})#将用户输入添加进history列表里
            logging.info(f"用户输入：{user_input}")
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "system", "content": role}] + self.history
            )
            print(response)

            answer = response.choices[0].message.content
            logging.info(f"AI输出：{answer}")
            self.history.append({"role": "assistant", "content": answer})#将ai返回的消息存入history
            return answer
        except ValueError:
            print("错误类型：值错误")
        except KeyError:
            print("错误类型：键错误")
        except Exception as e:
            print(type(e),e)
