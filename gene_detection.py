"""
Integração com o AMRFinderPlus (NCBI) para detecção determinística
de genes de resistência conhecidos.

AMRFinderPlus é uma ferramenta de linha de comando, não uma lib Python —
por isso este módulo chama ela via subprocess e faz o parsing da saída
tabular (TSV) que ela devolve.

Requer o binário `amrfinder` instalado e o banco de dados baixado
(`amrfinder -u`) no ambiente/imagem Docker — ver Dockerfile.
"""

import csv
import io
import logging
import subprocess
import tempfile
from pathlib import Path

logger = logging.getLogger(__name__)

AMRFINDER_TIMEOUT_SECONDS = 60


def detect_known_gene(dna_clean: str) -> dict:
    """
    Roda o AMRFinderPlus em modo genérico (agnóstico à espécie) para detectar 
    genes de resistência adquiridos, como as Carbapenemases (KPC, NDM, OXA).
    """
    try:
        with tempfile.TemporaryDirectory() as tmpdir:
            fasta_path = Path(tmpdir) / "sample.fna"
            with open(fasta_path, "w") as f:
                f.write(">sample\n")
                f.write(dna_clean + "\n")

            result = subprocess.run(
                [
                    "amrfinder",
                    "--nucleotide", str(fasta_path),
                    "--plus",
                    "--name", "sample",
                ],
                capture_output=True,
                text=True,
                timeout=AMRFINDER_TIMEOUT_SECONDS,
                check=False,
            )

            if result.returncode != 0:
                logger.warning("AMRFinderPlus terminou com erro: %s", result.stderr[:500])
                return _no_detection()

            return _parse_amrfinder_output(result.stdout)

    except subprocess.TimeoutExpired:
        logger.warning("AMRFinderPlus excedeu o tempo limite de %ss", AMRFINDER_TIMEOUT_SECONDS)
        return _no_detection()
    except FileNotFoundError:
        logger.error("Binário 'amrfinder' não encontrado no ambiente.")
        return _no_detection()
    except Exception as e:
        logger.error("Falha inesperada na detecção de gene: %s", e)
        return _no_detection()

def _parse_amrfinder_output(tsv_output: str) -> dict:
    """
    Faz o parsing da saída TSV do AMRFinderPlus. Colunas relevantes:
    'Gene symbol', 'Element type', 'Element subtype', 'Class', 'Subclass'.

    Prioriza o primeiro gene classificado como AMR (Element type == "AMR"),
    já que uma amostra pode ter múltiplos achados (virulência, stress, etc.)
    quando rodado com --plus.
    """
    reader = csv.DictReader(io.StringIO(tsv_output), delimiter="\t")
    rows = list(reader)

    if not rows:
        return _no_detection()

    amr_rows = [r for r in rows if r.get("Element type", "").upper() == "AMR"]
    target_rows = amr_rows if amr_rows else rows

    best = target_rows[0]
    return {
        "gene_detected": True,
        "gene_name": best.get("Gene symbol"),
        "resistance_class": best.get("Class"),
        "all_genes_found": [r.get("Gene symbol") for r in target_rows if r.get("Gene symbol")],
    }


def _no_detection() -> dict:
    return {
        "gene_detected": False,
        "gene_name": None,
        "resistance_class": None,
        "all_genes_found": [],
    }