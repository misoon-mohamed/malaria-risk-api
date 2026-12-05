# Optional: run the API in a container.
# Build the model first (python train_model.py) so artifacts/ exists.
FROM python:3.12-slim

# Run as a non-root user
RUN useradd -m -u 1000 appuser
WORKDIR /srv/app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app/ ./app/
COPY artifacts/ ./artifacts/
RUN chown -R appuser:appuser /srv/app
USER appuser

EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
