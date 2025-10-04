FROM ubuntu:latest
LABEL authors="ikun"

ENTRYPOINT ["top", "-b"]
# 使用官方 Python 基础镜像
FROM python:3.10-slim

# 设置工作目录
WORKDIR /app

# 复制项目文件到容器中
COPY . /app

# 安装依赖
RUN pip install --no-cache-dir -r requirements.txt

# 暴露 Streamlit 默认端口
EXPOSE 8501

# 启动命令
CMD ["streamlit", "run", "multi_agent_system.py", "--server.port=8501", "--server.address=0.0.0.0"]
