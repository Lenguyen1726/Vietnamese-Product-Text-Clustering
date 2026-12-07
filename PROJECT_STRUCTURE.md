# Project structure

This repository scaffold separates the workflow into:
- `src/data/`: collection, validation, deduplication, and splitting
- `src/text/`: Vietnamese text preprocessing
- `src/vectorization/`: shared TF-IDF and optional representation experiments
- `src/clustering/`: K-Means, Agglomerative, and K-Medoids
- `src/deep_learning/`: an autoencoder candidate that takes the same TF-IDF matrix as input
- `src/topics/`: cluster keywords, captions, and WordClouds
- `src/evaluation/`: cosine-distance clustering metrics and retrieval evaluation
- `src/retrieval/`: similar-product search
- `scripts/`: experiment entry points
- `app/`: demonstration application
- `tests/`: basic test locations
- `config/`: reproducible configuration

The `.py` files contain TODO placeholders only. Each member should implement
their assigned modules on their own branch and submit a Pull Request to `main`.

The autoencoder file is a proposed deep-learning baseline, not an implemented model.
Confirm the exact model and ensure it receives the same TF-IDF input used for the
traditional-model comparison. DEC is intentionally not included. The PhoBERT file
is optional and should not be mixed into the fair-comparison table unless the team
has a clearly justified and instructor-approved comparison protocol.
