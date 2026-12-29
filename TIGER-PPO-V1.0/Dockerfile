FROM python:3.12-slim
WORKDIR /app
COPY tiger_ppo/demo_workload.py /app/workload.py
USER 65532:65532
ENTRYPOINT ["python", "-u", "/app/workload.py"]
