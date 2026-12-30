# Wikipedia Information Retrieval Project

An academic project for building a Wikipedia search engine in Python. The recovered January 7, 2026 intermediate implementation combines inverted-index retrieval, TF-IDF scoring, title matching, and PageRank, and exposes search results through a Flask API.

## Retrieval pipeline

1. Normalize the query, tokenize it, and remove stopwords.
2. Read posting lists from an inverted index stored in Google Cloud Storage (GCS).
3. Compute a TF-IDF dot-product score using document-norm normalization.
4. Combine the body score (50%), title-match boost (40%), and log-transformed PageRank (10%).
5. Return up to 100 ranked Wikipedia article IDs and titles through GET `/search`.

## Repository structure

| File | Purpose |
| --- | --- |
| `search_frontend.py` | Recovered intermediate search implementation and Flask API. |
| `inverted_index_gcp.py` | Course-provided inverted-index and posting-list storage utilities. |
| `queries_train.json` | Queries and relevance judgments for evaluation. |
| `run_frontend_in_colab.ipynb` | Colab setup and evaluation functions for precision, recall, F1, and average precision. |
| `startup_script_gcp.sh` | Original Google Cloud VM environment setup. |
| `run_frontend_in_gcp.sh` | Original VM deployment workflow. |

## Configuration and local execution

Requires Python 3, Flask, Google Cloud Storage, and pandas. To use the recovered frontend, install the dependencies:

```bash
python -m pip install flask google-cloud-storage pandas
```

Provide your own Google Cloud credentials using Application Default Credentials (ADC), and configure a GCS bucket you are authorized to read. Do not commit credential files. Set the following environment variables:

- `IR_GCS_BUCKET` (required): your authorized bucket name.
- `GOOGLE_CLOUD_PROJECT` (optional): project ID, if not inferred by ADC.
- `IR_HOST` (optional): defaults to 127.0.0.1.
- `IR_PORT` (optional): defaults to 8080.
- `IR_DEBUG` (optional): disabled by default.

The bucket must contain the original-format trusted index artifacts: `postings_gcp/index.pkl` and associated posting-list binary files, plus `pagerank.pkl`, `id2title.pkl`, and `doc_norms.pkl` at its root. Only load trusted pickle files. These artifacts and the Wikipedia corpus are not included in this repository.

Once configured, start the development server:

```bash
python search_frontend.py
```

The search route accepts a query, for example `/search?query=information+retrieval`. The original deployment scripts and notebook are retained as coursework references and may require environment-specific adjustments.

## Project status

This is the recovered intermediate version, not the final BM25-based version described in the final course report. The code has been restored with account-specific cloud configuration removed from the frontend. Its Python syntax was checked; live retrieval has not been retested against the original cloud index. No search-quality or latency results from the final version are claimed here. The current service implements the combined search endpoint; separate retrieval endpoints are not included in this version.

## Technologies

Python, Flask, inverted indexes, TF-IDF, PageRank, Google Cloud Storage, information retrieval evaluation.

## Project team

Raz Alus and Bar Feigenberg.
