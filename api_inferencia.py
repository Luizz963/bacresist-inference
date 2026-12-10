import hmac
import logging
import os
import traceback
import warnings
from typing import Optional

import boto3
import joblib
import numpy as np
import scipy.sparse as sparse
import sourmash
from fastapi import FastAPI, HTTPException, Header, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from gene_detection import detect_known_gene

warnings.filterwarnings('ignore')
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("bacresist-inference")

app = FastAPI(title="Motor de Inferência BacResist")


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError):
    logger.warning("Requisição inválida (422): %s", exc.errors())
    return JSONResponse(status_code=422, content={"detail": exc.errors()})


def _required_env(name: str) -> str:
    value = os.environ.get(name)
    if not value:
        raise RuntimeError(f"Variável de ambiente {name} ausente. Veja .env.example.")
    return value


INTERNAL_API_KEY = _required_env("BACRESIST_INTERNAL_KEY")

S3_ENDPOINT = os.environ.get("S3_ENDPOINT", "http://minio-storage:9000")
S3_ACCESS_KEY = os.environ.get("S3_ACCESS_KEY", "minioadmin")
S3_SECRET_KEY = _required_env("S3_SECRET_KEY")
S3_BUCKET = os.environ.get("S3_BUCKET", "genomes")

s3_client = boto3.client(
    's3',
    endpoint_url=S3_ENDPOINT,
    aws_access_key_id=S3_ACCESS_KEY,
    aws_secret_access_key=S3_SECRET_KEY,
    region_name="us-east-1"
)

MODEL_DIR = os.environ.get("MODEL_DIR", "models")

try:
    model = joblib.load(os.path.join(MODEL_DIR, "modelo_xgboost.pkl"))
    selector = joblib.load(os.path.join(MODEL_DIR, "kbest_selector.pkl"))
    config = joblib.load(os.path.join(MODEL_DIR, "kmer_config.pkl"))
    K = config['k']
    SCALED = config.get('scaled', 1000)
    N_FEATURES = 4**10
except Exception as e:
    raise RuntimeError(f"Falha ao carregar os modelos .pkl: {e}")

ML_CONFIDENCE_THRESHOLD = 0.85


def calculate_confidence(gene_detected: bool, ml_probability: float) -> str:
    if gene_detected and ml_probability >= ML_CONFIDENCE_THRESHOLD:
        return "ALTA"
    elif gene_detected or ml_probability >= ML_CONFIDENCE_THRESHOLD:
        return "INVESTIGAR"
    else:
        return "BAIXA"


class PredictionRequest(BaseModel):
    fileKey: str
    fileName: Optional[str] = None


@app.post("/predict")
def predict(request: PredictionRequest, x_internal_key: Optional[str] = Header(None)):
    if not x_internal_key or not hmac.compare_digest(x_internal_key, INTERNAL_API_KEY):
        raise HTTPException(status_code=401, detail="Chave interna inválida ou ausente.")

    chave_arquivo = request.fileKey

    if request.fileName and not request.fileName.endswith(('.fasta', '.fna')):
        raise HTTPException(status_code=400, detail="Formato inválido. Apenas .fasta ou .fna")

    try:
        s3_response = s3_client.get_object(Bucket=S3_BUCKET, Key=chave_arquivo)
        content = s3_response['Body'].read()
        dna_sequence = content.decode('utf-8')

        dna_clean = "".join(line.strip() for line in dna_sequence.split('\n') if not line.startswith('>'))

        if len(dna_clean) < K:
            raise HTTPException(status_code=400, detail="Sequência de DNA muito curta.")

        minhash = sourmash.MinHash(n=0, ksize=K, scaled=SCALED)
        minhash.add_sequence(dna_clean, force=True)
        hashes = minhash.get_mins()

        rows, cols = [], []
        for h in hashes:
            rows.append(0)
            cols.append(h % N_FEATURES)

        data = np.ones(len(rows), dtype=np.float32)
        X_sparse_raw = sparse.csr_matrix((data, (rows, cols)), shape=(1, N_FEATURES))
        X_selected = selector.transform(X_sparse_raw)

        ml_probability = round(float(model.predict_proba(X_selected)[0][1]), 4)
        gene_result = detect_known_gene(dna_clean)

        confidence_level = calculate_confidence(
            gene_detected=gene_result["gene_detected"],
            ml_probability=ml_probability,
        )

        return {
            "mlSignal": int(ml_probability > 0.5),
            "mlProbability": ml_probability,
            "geneDetected": gene_result["gene_detected"],
            "detectedGene": gene_result["gene_name"],
            "resistanceClass": gene_result.get("resistance_class"),
            "confidenceLevel": confidence_level,
        }

    except HTTPException:
        raise
    except s3_client.exceptions.NoSuchKey:
        raise HTTPException(status_code=404, detail="Arquivo não encontrado no Storage.")
    except Exception:
        logger.error("Falha na inferência:\n%s", traceback.format_exc())
        raise HTTPException(status_code=500, detail="Erro interno na inferência.")
