FROM condaforge/miniforge3:latest

WORKDIR /app

RUN conda install -y -c bioconda -c conda-forge python=3.11 ncbi-amrfinderplus \
    && amrfinder -u

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY api_inferencia.py gene_detection.py ./
COPY models/ ./models/

ENV MODEL_DIR=/app/models

EXPOSE 8023

CMD ["uvicorn", "api_inferencia:app", "--host", "0.0.0.0", "--port", "8023"]
