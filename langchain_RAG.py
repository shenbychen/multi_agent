from langchain.embeddings.base import Embeddings
import numpy as np
from zhipuai import ZhipuAI

class ZhipuEmbeddings(Embeddings):
    def __init__(self, api_key, model="embedding-3"):
        self.client = ZhipuAI(api_key=api_key)
        self.model = model

    def embed_documents(self, texts):
        """文本列表 -> 向量列表"""
        vectors = []
        for text in texts:
            resp = self.client.embeddings.create(model=self.model, input=text)
            vector = np.array(resp.data[0].embedding, dtype="float32")
            vectors.append(vector)
        return vectors

    def embed_query(self, text):
        """单条查询文本 -> 向量"""
        resp = self.client.embeddings.create(model=self.model, input=text)
        return np.array(resp.data[0].embedding, dtype="float32")
from langchain_community.vectorstores import FAISS
from langchain.text_splitter import CharacterTextSplitter

text = "Agent 工程师负责将大语言模型应用到企业场景。\n\n初级工程师主要做 API 调用、Prompt 优化；\n\n中级工程师需要能做 RAG、Web Demo、简单的多 Agent 协作；\n\n高级工程师要能设计 Orchestration、大规模系统化落地。"

splitter = CharacterTextSplitter(chunk_size=40, chunk_overlap=2)
docs = splitter.split_text(text)
print(len(docs))
embeddings = ZhipuEmbeddings(api_key="730785cc4317479184470bdcd48d4f6e.MGOqmtyii4xeCJQn")
db = FAISS.from_texts(docs, embeddings)

query = "agent工程师负责的是什么"
result = db.similarity_search(query, k=3)

for i, doc in enumerate(result):
    print(f"第{i+1}条检索结果:\n{doc.page_content}")
