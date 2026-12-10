# BacResist_IA — Inference Engine

Python/FastAPI service that receives a bacterial genome and returns two signals of carbapenem resistance:

1. **Known-gene detection** with [AMRFinderPlus](https://github.com/ncbi/amr) (NCBI). Deterministic: it finds acquired resistance genes such as KPC, NDM and OXA-48.
2. **ML pattern signal** from an XGBoost classifier trained on genome k-mer sketches.

It is called internally by the [Surveillance API](https://github.com/Luizz963/predictability) (Java/Spring Boot), which aggregates results per hospital unit. This service is not meant to be exposed to the internet.

> **Scope note:** research and portfolio project. Not a certified medical device, and not intended to guide individual patient treatment.

## How it works

```
Java API ──POST /predict {fileKey}──▶ this service
                                       │
                                       ├─ downloads the genome from S3/MinIO
                                       ├─ sourmash MinHash (k=31, scaled=1000) → 4^10 hashed features
                                       ├─ SelectKBest (10,000 features) → XGBoost → mlProbability
                                       ├─ AMRFinderPlus → detectedGene, resistanceClass
                                       └─ combines both → confidenceLevel
```

### `POST /predict`

Header `X-Internal-Key` must match `BACRESIST_INTERNAL_KEY`.

Request:
```json
{ "fileKey": "uploads/sample.fna", "fileName": "sample.fna" }
```

Response:
```json
{
  "mlSignal": 1,
  "mlProbability": 0.9123,
  "geneDetected": true,
  "detectedGene": "blaKPC-2",
  "resistanceClass": "BETA-LACTAM",
  "confidenceLevel": "ALTA"
}
```

`confidenceLevel`:

| Level | Meaning |
|---|---|
| `ALTA` | Gene detected **and** ML probability ≥ 0.85 |
| `INVESTIGAR` | Only one of the two signals |
| `BAIXA` | Neither |

## How good is the model

Numbers below are for the model in `models/`, at the 0.5 threshold, from the research notebook (evaluation scripts `eval_blind_amrfinder.py` and `eval_klebsiella_rigor.py`). Hold-out = 20% of genomes, split by NCBI SNP cluster so the same cluster is never in train and test. "No carbapenemase" = hold-out genomes where AMRFinderPlus found no carbapenemase gene, which is where ML would need to add something beyond gene detection.

| Subset | n | Sensitivity | Specificity | ROC-AUC |
|---|---|---|---|---|
| Hold-out, all species | 713 | 80.8% | 90.8% | 0.936 |
| Hold-out, *K. pneumoniae* | 169 | 92.2% | 41.8% | 0.768 |
| Hold-out, *E. coli*/*Shigella* | 544 | 51.4% | 98.4% | 0.932 |
| No carbapenemase, *K. pneumoniae* | 73 | 92.3% | 53.2% | 0.805 |
| No carbapenemase, *E. coli*/*Shigella* | 533 | 42.3% | 98.8% | 0.919 |

What this means, plainly:

- The global AUC is high largely because the model recognizes carbapenemase-carrying lineages, which AMRFinderPlus already detects.
- In *K. pneumoniae* without carbapenemase, the model flags most resistant genomes but also about half of the susceptible ones. At the 0.85 threshold used for `ALTA`, sensitivity in that subset drops to 38.5% (specificity 93.6%).
- When *K. pneumoniae* was re-split so that near-identical genomes (Jaccard ≥ 0.90) never cross train and test, a retrained model's AUC fell to 0.71. Part of the hold-out performance is lineage memory, not mechanism.
- In the research notebook, an explicit **mechanism rule** (carbapenemase, or ESBL/AmpC plus a truncated or altered OmpK35/OmpK36 porin) reached 98.3% sensitivity and 88.6% specificity for meropenem in *K. pneumoniae* (n = 657), and ML on the same features did not reduce errors.

That is why the ML probability is treated as a supporting signal combined with gene detection, never as a verdict on its own.

## Running

### With the Surveillance API (recommended)

In `predictability/project/docker-compose.yml`, build this service straight from GitHub:

```yaml
python-ai:
  build:
    context: https://github.com/Luizz963/bacresist-inference.git#main
```

### Standalone

```bash
cp .env.example .env      # fill in the values
docker build -t bacresist-inference .
docker run --env-file .env -p 8023:8023 bacresist-inference
```

The image installs AMRFinderPlus and downloads its database at build time, so the first build takes a while.

### Environment variables

| Variable | Required | Default |
|---|---|---|
| `BACRESIST_INTERNAL_KEY` | yes | — (must match the Java API) |
| `S3_SECRET_KEY` | yes | — |
| `S3_ACCESS_KEY` | no | `minioadmin` |
| `S3_ENDPOINT` | no | `http://minio-storage:9000` |
| `S3_BUCKET` | no | `genomes` |
| `MODEL_DIR` | no | `models` |

## Retraining

```bash
pip install -r requirements.txt
python training/treinamento_local.py --genomas /path/to/genomes --csv isolates.csv --saida models
```

- **Genomes:** assembled genomes (`.fna`) from NCBI, named `GCA_xxxxxxxxx.x_..._genomic.fna`.
- **Labels:** NCBI Pathogen Detection Isolates Browser export (`Assembly`, `#AST phenotypes`, `SNP cluster`). Label 1 if any carbapenem (meropenem, imipenem, ertapenem, doripenem) is R. Label 0 if any is S. When both appear, 0 wins (kept to reproduce the published model).

The model files are pickles. Only load ones you trust, and use the library versions pinned in `requirements.txt`.

## Repository layout

```
api_inferencia.py         FastAPI service (/predict)
gene_detection.py         AMRFinderPlus wrapper
models/                   trained model, feature selector, k-mer config
training/                 script that produced models/
Dockerfile
requirements.txt
.env.example
```

## License

MIT. See [LICENSE](LICENSE).
