FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY pii ./pii
COPY tests ./tests
COPY pytest.ini .
RUN useradd -m app && chown -R app /app
USER app
# default: train + evaluate on synthetic data. Override with: docker run IMAGE pytest -q
ENTRYPOINT ["python", "-m", "pii"]
CMD ["run"]
