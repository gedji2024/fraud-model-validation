# Scoring service only. Export the model first: python -m serving export
# docker build -t fraud-score-demo . && docker run --rm -p 8000:8000 fraud-score-demo
FROM python:3.12-slim
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY requirements-serving.txt .
RUN pip install --no-cache-dir -r requirements-serving.txt
COPY serving/ serving/
COPY artifacts/serving/ model/
ENV MODEL_DIR=/app/model
USER nobody
EXPOSE 8000
HEALTHCHECK CMD python -c "import urllib.request as u; u.urlopen('http://127.0.0.1:8000/health')"
CMD ["uvicorn", "serving.api:app", "--host", "0.0.0.0", "--port", "8000"]
