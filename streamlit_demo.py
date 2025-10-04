import streamlit as st
from AgentRAG import AgentRAG  # 假设你已经封装好了 RAG 类
API_KEY = "730785cc4317479184470bdcd48d4f6e.MGOqmtyii4xeCJQn"
agent = AgentRAG(API_KEY)

# 加载文本块和向量
agent.load_chunks(r"D:\PythonProject\Py_8.7\ZhipuAI\chunks.json")
agent.load_embeddings(r"D:\PythonProject\Py_8.7\ZhipuAI\embeddings.pkl")
agent.build_faiss_index()

# Streamlit 界面
st.title("2025/9/21 RAG Web  by cjy 🤖")

if 'history' not in st.session_state:
    st.session_state.history = []

# 输入框
user_input = st.text_input("请输入问题：", "")

# 清空历史按钮
if st.button("清空历史"):
    st.session_state.history = []
    agent.conversation_history = []

# 提问处理
if user_input:
    answer = agent.rag_answer(user_input)
    st.session_state.history.append({"user": user_input, "assistant": answer})

# 展示历史对话
for chat in st.session_state.history:
    st.markdown(f"**用户**: {chat['user']}")
    st.markdown(f"**AI**: {chat['assistant']}")
