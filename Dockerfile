FROM python:3.12-slim

WORKDIR /app
COPY modelops ./modelops
ENV PYTHONPATH=/app

EXPOSE 8000
ENTRYPOINT ["python", "-m", "modelops.monitor"]
CMD ["--registry", "/data", "--host", "0.0.0.0", "--port", "8000"]
