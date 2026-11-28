FROM python:3.12-slim
WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir .
# train first (`make train`) so ./models exists, or mount it at runtime
COPY models ./models
ENV POTABILITY_MODEL_DIR=/app/models
EXPOSE 8000
CMD ["uvicorn", "potability.api:app", "--host", "0.0.0.0", "--port", "8000"]
