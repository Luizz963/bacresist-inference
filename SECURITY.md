# Security Policy

## Reporting a vulnerability

Please **do not open a public issue** for security problems.

Report them privately through GitHub: on this repository, go to **Security → Report a vulnerability**. Only the maintainer can see the report.

Include what you found, how to reproduce it, and what an attacker could do with it. You can expect a first answer within 7 days.

## Scope

In scope:

- `api_inferencia.py` and `gene_detection.py` (the `/predict` service)
- The Docker image built from this repository
- The training script in `training/`

Out of scope:

- The Java Surveillance API ([predictability](https://github.com/Luizz963/predictability)), which has its own repository
- Third-party tools and libraries (AMRFinderPlus, XGBoost, FastAPI and others). Report those to their maintainers.

## Notes for people running this service

- `/predict` is meant to be reached only by the Java API on an internal network. Do not expose port 8023 to the internet.
- `BACRESIST_INTERNAL_KEY` must be a long random value, and must never be committed.
- The files in `models/` are Python pickles. Loading a pickle can run code, so only use model files from this repository or ones you trained yourself.

This is a research and portfolio project, not a certified medical device.
