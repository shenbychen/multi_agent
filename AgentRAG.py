import os
import time
import json#将文本块保存为json格式
import pickle#将文本块保存为pickle格式
import numpy as np
import faiss
from zhipuai import ZhipuAI
import pdfplumber#从pdf文件中提取数据
import logging

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")#初始化日志，设置日志等级+日志输出格式

class AgentRAG:
    def __init__(self, api_key: str, model_chat="glm-4", model_embedding="embedding-3"):
        self.client = ZhipuAI(api_key=api_key)
        self.model_chat = model_chat
        self.model_embedding = model_embedding
        self.conversation_history = []
        self.chunks = []          # 文本块
        self.embeddings = None    # 文本块向量
        self.index = None         # FAISS 索引

    # --------- 文本读取 ---------
    def read_txt(self, file_path):
        with open(file_path, "r", encoding="utf-8") as f:
            return f.read()

    def read_pdf(self, file_path):
        text = ""
        with pdfplumber.open(file_path) as pdf:
            for page in pdf.pages:
                page_text = page.extract_text()
                if page_text:
                    text += page_text + "\n"
        return text

    # --------- 文本切分 ---------
    def split_text(self, text, chunk_size=500):
        self.chunks = [text[i:i+chunk_size] for i in range(0, len(text), chunk_size)]
        logging.info(f"文本切分成 {len(self.chunks)} 块")
        return self.chunks

    # --------- 保存 / 读取 ---------
    def save_chunks(self, path=r"D:\PythonProject\Py_8.7\ZhipuAI\chunks.json"):
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.chunks, f, ensure_ascii=False, indent=2)

    def load_chunks(self, path=r"D:\PythonProject\Py_8.7\ZhipuAI\chunks.json"):
        with open(path, "r", encoding="utf-8") as f:
            self.chunks = json.load(f)
        logging.info(f"加载了 {len(self.chunks)} 个文本块")
        return self.chunks#返回的是json格式的文本块

    def save_embeddings(self, path=r"D:\PythonProject\Py_8.7\ZhipuAI\embeddings.pkl"):#保存向量
        with open(path, "wb") as f:
            pickle.dump(self.embeddings, f)

    def load_embeddings(self, path=r"D:\PythonProject\Py_8.7\ZhipuAI\embeddings.pkl"):
        with open(path, "rb") as f:
            self.embeddings = pickle.load(f)
        logging.info(f"加载了 {len(self.embeddings)} 个向量")
        return self.embeddings

    # --------- 生成向量 ---------
    # def generate_embeddings(self):
    #     self.embeddings = []#向量是一个列表
    #     for i, text in enumerate(self.chunks):#在遍历的同时给每一个文本块赋予一个索引
    #         for attempt in range(3):  # 重试 3 次
    #             try:#调用api，将每一个文本块转化成向量
    #                 response = self.client.embeddings.create(model=self.model_embedding, input=text)
    #                 emb = np.array(response.embedding)#将向量结果转化为numpy数组
    #                 self.embeddings.append(emb)#把每一个向量都添加进向量列表
    #                 break
    #             except Exception as e:
    #                 logging.warning(f"向量生成失败，重试 {attempt+1}/3: {e}")
    #                 time.sleep(1)
    #     self.embeddings = np.array(self.embeddings).astype("float32")#把向量列表强制转化为numpy数组，提高性能
    #     logging.info(f"生成 {len(self.embeddings)} 个向量")
    #     return self.embeddings#返回向量列表，至此向量转化完成
    # --------- 生成向量 ---------
    def generate_embeddings(self):
        if not self.chunks:
            logging.error("没有文本块，请先调用 split_text()")
            return None

        self.embeddings = []  # 向量列表
        for i, text in enumerate(self.chunks):
            for attempt in range(3):  # 重试 3 次
                try:
                    # 新版 API 用 input= 而不是 text=
                    response = self.client.embeddings.create(model=self.model_embedding, input=text)
                    # embedding 存在于 response.data[0].embedding
                    emb = np.array(response.data[0].embedding)
                    self.embeddings.append(emb)
                    break
                except Exception as e:
                    logging.warning(f"文本块 {i + 1} 向量生成失败，重试 {attempt + 1}/3: {e}")
                    time.sleep(1)
            else:
                logging.error(f"文本块 {i + 1} 向量生成失败，跳过该块")

        if not self.embeddings:
            logging.error("所有文本块向量生成失败，无法建立 FAISS 索引")
            return None

        self.embeddings = np.array(self.embeddings).astype("float32")
        logging.info(f"生成 {len(self.embeddings)} 个向量")
        return self.embeddings
    # --------- 建立 FAISS 索引 ---------
    # def build_faiss_index(self):
    #     dim = self.embeddings.shape[1]#获取向量维度
    #     self.index = faiss.IndexFlatL2(dim)#通过向量维度来创建一个 FAISS 索引对象，加速查找向量间的距离这一过程
    #     self.index.add(self.embeddings)#把所有向量添加进索引里
    #     logging.info(f"FAISS 索引已建立，共 {self.index.ntotal} 条向量")

    def build_faiss_index(self):
        """
        根据 self.embeddings 建立 FAISS 索引
        """
        if self.embeddings is None or len(self.embeddings) == 0:
            logging.error("没有向量可建索引，请先调用 generate_embeddings()")
            return None

        dim = self.embeddings.shape[1]
        self.index = faiss.IndexFlatL2(dim)
        self.index.add(self.embeddings)
        logging.info(f"FAISS 索引已建立，共 {self.index.ntotal} 条向量")
        return self.index
    # --------- 检索 ---------
    def retrieve(self, query, top_k=3):#query是用户输入
        for attempt in range(3):
            try:
                response = self.client.embeddings.create(model=self.model_embedding, input=query)#将输入向量化
                query_vec = np.array(response.data[0].embedding).astype("float32").reshape(1, -1)#将输入向量转化成可FAISS查询的形式
                distances, indices = self.index.search(query_vec, top_k)
                # print("这是向量距离：",distances)
                # print("这是近的索引：", indices)
                results = [self.chunks[i] for i in indices[0]]#在chunks文本块中找到对应inidces中索引的文本
                return results
            except Exception as e:
                logging.warning(f"检索失败，重试 {attempt+1}/3: {e}")
                time.sleep(1)
        return []

    # --------- 多轮对话 ---------
    def chat(self, user_input):
        self.conversation_history.append({"role": "user", "content": user_input})
        for attempt in range(3):
            try:
                response = self.client.chat.completions.create(
                    model=self.model_chat,
                    messages=self.conversation_history
                )
                ai_reply = response.choices[0].message.content
                self.conversation_history.append({"role": "assistant", "content": ai_reply})
                return ai_reply
            except Exception as e:
                logging.warning(f"聊天失败，重试 {attempt+1}/3: {e}")
                time.sleep(1)
        return "抱歉，模型暂时无法回答"

    # --------- RAG 回答 ---------
    def rag_answer(self, query, top_k=3):
        try:
            retrieved_texts = self.retrieve(query, top_k)
            if not retrieved_texts:
                return "抱歉，没有找到相关向量"
            # print("这是检索出来的文本：",retrieved_texts)
            prompt = "根据以下内容回答问题：\n"
            for i, t in enumerate(retrieved_texts):
                prompt += f"[文档块{i+1}]\n{t}\n"
            prompt += f"\n问题：{query}\n答案："
            self.conversation_history.append({"role": "user", "content": prompt})#以字典形式增加到记忆列表里，方便多轮对话
            return self.chat(prompt)
        except Exception as e:
            logging.warning("rag失败")
# ----------------- 使用示例 -----------------
if __name__ == "__main__":
    API_KEY = "730785cc4317479184470bdcd48d4f6e.MGOqmtyii4xeCJQn"
    agent = AgentRAG(API_KEY)

    # 1. 读取文本
    text = agent.read_pdf(r"C:\Users\ikun\Desktop\陈俊亚 -本科 -实施工程师.pdf")  # 或 read_pdf("sample.pdf")

    # 2. 切分
    agent.split_text(text)
    agent.save_chunks(path=r"D:\PythonProject\Py_8.7\ZhipuAI\chunks.json")
    # 3. 生成向量 + 建立索引
    agent.generate_embeddings()
    agent.build_faiss_index()

    agent.save_embeddings(path=r"D:\PythonProject\Py_8.7\ZhipuAI\embeddings.pkl")
    agent.save_embeddings(path=r"D:\PythonProject\Py_8.7\ZhipuAI\embeddings.pkl")
    # 4. 测试 RAG 回答
    questions = ["陈俊亚的教育背景是什么？","陈俊亚的籍贯是什么？"]
    for question in questions:
        ai_reply = agent.rag_answer(question)
        print(f"问题{question}:")
        print(f"回答:{ai_reply}")

    # # 5. 多轮对话测试
    # reply = agent.chat("陈俊亚是什么专业的")
    # print("🤖 多轮对话：", reply)
