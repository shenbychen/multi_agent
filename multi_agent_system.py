# multi_agent_web_demo.py
import streamlit as st
from zhipuai import ZhipuAI
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

API_KEY = "730785cc4317479184470bdcd48d4f6e.MGOqmtyii4xeCJQn"

# ---------------------- Agent 定义 ----------------------
class RetrievalAgent:
    """检索 Agent，负责从文本库或文档中检索相关信息"""
    def __init__(self, api_key):
        self.client = ZhipuAI(api_key=api_key)
        # 测试用文本库，可替换为自己的文档向量库
        self.docs = [
            "RAG 是 Retrieval-Augmented Generation 的缩写",
            "RAG 系统可以结合检索和生成模型回答问题",
            "多 Agent 系统可以实现复杂任务的流水线处理"
        ]

    def run(self, query):
        # 简单匹配检索示例
        results = [doc for doc in self.docs if query.lower() in doc.lower()]
        if not results:
            results = self.docs[:2]  # 如果没有匹配，返回前两条作为示例
        return results

class SummarizerAgent:
    """总结 Agent，将检索到的文本进行归纳总结"""
    def __init__(self, api_key):
        self.client = ZhipuAI(api_key=api_key)

    def run(self, docs):
        summary_text = "\n".join(docs)
        response = self.client.chat.completions.create(
            model="glm-4",
            messages=[
                {"role": "user", "content": f"请对以下内容进行总结：{summary_text}"}
            ]
        )
        return response.choices[0].message.content

class WriterAgent:
    """写作 Agent，将总结结果生成最终回答"""
    def __init__(self, api_key):
        self.client = ZhipuAI(api_key=api_key)

    def run(self, summary, query):
        response = self.client.chat.completions.create(
            model="glm-4",
            messages=[
                {"role": "user", "content": f"请根据以下总结回答用户问题：{summary}，问题：{query}"}
            ]
        )
        return response.choices[0].message.content

# ---------------------- Streamlit 页面 ----------------------
st.title("Multi-Agent RAG Demo 🤖")

if 'history' not in st.session_state:
    st.session_state.history = []

user_input = st.text_input("请输入问题：", "")

if st.button("清空历史"):
    st.session_state.history = []

if user_input:
    # 初始化 Agent
    retriever = RetrievalAgent(API_KEY)
    summarizer = SummarizerAgent(API_KEY)
    writer = WriterAgent(API_KEY)

    # 多 Agent 流程
    retrieved_docs = retriever.run(user_input)
    summary = summarizer.run(retrieved_docs)
    final_answer = writer.run(summary, user_input)

    st.session_state.history.append({"user": user_input, "assistant": final_answer})

# 展示历史对话
for chat in st.session_state.history:
    st.markdown(f"**用户**: {chat['user']}")
    st.markdown(f"**AI**: {chat['assistant']}")
