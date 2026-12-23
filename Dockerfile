FROM python:3.12-slim AS weights
WORKDIR /build
COPY sources.py source_hashes.json ./
RUN python sources.py --runtime

FROM python:3.12-slim
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false MALLOC_ARENA_MAX=2 SENTI_PORTABLE=1
COPY requirements-runtime.txt ./
RUN pip install --no-cache-dir --only-binary=:all: -r requirements-runtime.txt && pip check && useradd --create-home senti && mkdir instance && chown senti instance
COPY --from=weights /build/pretrained ./pretrained/
COPY app1.py models.py analysis_service.py insights.py workspace.py reports.py server.py ./
COPY benchmarks.py contextual.py four_data.py minilm.py portable.py senti-v1.safetensors four_metrics.json metrics.json ./
COPY templates templates
COPY static static
USER senti
RUN python -c "from analysis_service import analyze; assert len(analyze(['first review'])[0]['probabilities'])==4"
EXPOSE 8080
CMD ["python","server.py"]
