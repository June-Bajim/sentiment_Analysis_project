FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt && useradd --create-home senti && mkdir instance && chown senti instance
COPY app1.py models.py analysis_service.py insights.py workspace.py transformer.py reports.py encoder.joblib sentiment.joblib ./
COPY calibrated.joblib benchmarks.py contextual.py four_data.py minilm.py ./
COPY pretrained/model.safetensors pretrained/tokenizer.json ./pretrained/
COPY templates templates
COPY static static
USER senti
EXPOSE 8080
CMD ["waitress-serve", "--listen=0.0.0.0:8080", "--call", "app1:create_app"]
