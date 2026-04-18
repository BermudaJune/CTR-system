## Docker 部署
```bash
docker build -f docker/Dockerfile -t ctr-retrieval:latest .
docker run -p 8000:8000 ctr-retrieval:latest
```
镜像启动后暴露 FastAPI `http://localhost:8000/recommend`。
