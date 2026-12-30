# Wikipedia Information Retrieval Project

An academic information retrieval project for building and evaluating a Wikipedia search engine. This repository preserves the initial Python service scaffold, inverted-index storage utilities, and deployment and evaluation materials from the project.

## Repository overview

- **Flask API:** Search service interface for retrieving Wikipedia article IDs and titles.
- **Inverted index:** Utilities for writing, storing, and reading posting lists, supporting local files and Google Cloud Storage.
- **Evaluation:** Query and relevance data, plus a Colab notebook for precision, recall, F1, and average-precision calculations.
- **Deployment:** Scripts for configuring and launching the Flask service on Google Cloud, with an alternative Colab workflow.

## Project structure

| File | Purpose |
| --- | --- |
| `search_frontend.py` | Flask API and search endpoint definitions. |
| `inverted_index_gcp.py` | Inverted-index and posting-list storage utilities. |
| `queries_train.json` | Queries and relevance judgments for evaluation. |
| `run_frontend_in_colab.ipynb` | Colab setup, service execution, and evaluation functions. |
| `startup_script_gcp.sh` | Python environment setup for Google Cloud. |
| `run_frontend_in_gcp.sh` | VM service deployment workflow. |

## Project status

The current public repository is an initial coursework snapshot, not the complete retrieval engine. The main search endpoint returns placeholder results; body, title, anchor, PageRank, and page-view endpoints are defined but their retrieval logic is not included in this snapshot. The complete Wikipedia index and cloud dataset are not included either.

The project explored text retrieval, inverted indexes, ranking, relevance evaluation, and cloud deployment. A complete retrieval implementation and appropriate index files are needed to evaluate actual search quality.

## Technologies

Python, Flask, inverted indexes, Google Cloud Storage, Google Colab, information retrieval evaluation.

## Project team

Raz Alus and Bar Feigenberg.
