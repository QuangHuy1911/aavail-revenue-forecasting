FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MPLCONFIGDIR=/tmp/matplotlib

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Download official cs-train (21 files) and cs-production (5 files) from pinned commit if missing
RUN python scripts/fetch_data.py

# Train production models during image build so /predict works immediately on startup
RUN python model.py

EXPOSE 8080

CMD ["python", "app.py"]
