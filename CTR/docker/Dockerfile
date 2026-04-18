# 基础镜像与作用：提供运行 FastAPI 服务的轻量环境，包含 PyTorch/FAISS/句向量等依赖。
# 构建输入：项目代码与 requirements.txt；输出：可运行 CTR 检索+排序服务的容器镜像。
# 核心原理：安装依赖 -> 复制代码 -> 启动 uvicorn 提供 HTTP API。

FROM python:3.10-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

EXPOSE 8000

CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
