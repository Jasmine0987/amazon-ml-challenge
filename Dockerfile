# Amazon ML Entity Resolution — Docker Image
# Build: docker build -t amazon-ml-er .
# Run:   docker run -v $PWD/data:/app/data -v $PWD/output:/app/output amazon-ml-er --split test

FROM python:3.10-slim

# Install system deps for lightgbm
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install Python deps first (cached layer)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy source code
COPY src/ src/
COPY models/ models/
COPY utils/ utils/
COPY config.yaml .
COPY run_pipeline.py .
COPY SKILL.md README.md LICENSE ./

# Create directories
RUN mkdir -p data work/normalized work/candidates models output reports

ENTRYPOINT ["python", "run_pipeline.py"]
CMD ["--split", "test"]

---
