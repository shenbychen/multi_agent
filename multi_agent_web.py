import streamlit as st
from multi_agent import agent_A, agent_B  # 假设你的多 Agent 类在 multi_agent.py
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')

API_KEY = "730785cc4317479184470bdcd48d4f6e.MGOqmtyii4xeCJQn"

# 初始化 Agent
agent_a = agent_A(api_key=API_KEY, model_chat="glm-4", model_embedding="embedding-3")
agent_b = agent_B(api_key=API_KEY, model_chat="glm-4")

# 加载文本块和向量
agent_a.load_chunks(r"D:\PythonProject\Py_8.7\ZhipuAI\chunks.json")
agent_a.load_embeddings(r"D:\PythonProject\Py_8.7\ZhipuAI\embeddings.pkl")
agent_a.build_faiss_index()

# Streamlit 界面
st.title("Multi-Agent RAG Demo 🤖")

if 'history' not in st.session_state:
    st.session_state.history = []

# 用户输入
user_input = st.text_input("请输入问题：", "")

# 清空历史按钮
if st.button("清空历史"):
    st.session_state.history = []
    agent_a.conversation_history = []
    agent_b.conversation_history = []

# 处理提问
if user_input:
    # Agent A 检索
    retrieved_chunks = agent_a.retrieve(user_input)
    retrieved_text = "\n".join(retrieved_chunks)

    # Agent B 生成答案
    answer = agent_b.answer(f"请根据以下内容回答问题：{retrieved_text}\n问题：{user_input}")

    # 保存历史
    st.session_state.history.append({"user": user_input, "assistant": answer})

# 展示历史对话
for chat in st.session_state.history:
    st.markdown(f"**用户**: {chat['user']}")
    st.markdown(f"**AI**: {chat['assistant']}")
