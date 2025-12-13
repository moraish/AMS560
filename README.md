# Cross-Lingual Document Retrieval System

A unified multilingual Retrieval-Augmented Generation (RAG) system capable of answering queries across multilingual Wikipedia articles spanning five languages: English, Hindi, Chinese, French, and Spanish.

## Overview

This project evaluates and implements a cross-lingual document retrieval system using embedding models. It allows users to query a multilingual corpus in their preferred language and retrieves relevant content regardless of the source language. The system leverages:

-   **Weaviate**: For vector storage and semantic search.
-   **Ollama**: For local serving of embedding (e.g., Embedding Gemma) and generation models (e.g., Qwen).
-   **OpenWebUI**: For a user-friendly chat interface.

## Features

-   **Multilingual Support**: English, Hindi, Chinese, French, and Spanish.
-   **Cross-Lingual Retrieval**: Query in one language, retrieve documents in another.
-   **Local & Privacy-Preserving**: Runs entirely locally using Docker and Ollama.
-   **RAG Pipeline**: Integrated retrieval and generation for question answering.

## Prerequisites

Before running the project, ensure you have the following installed:

1.  **Docker & Docker Compose**: For running Weaviate and OpenWebUI.
2.  **Python 3.11+**: For running data processing and evaluation scripts.
3.  **Ollama**: Must be installed and running on your host machine.

## Setup & Installation

1.  **Clone the Repository**
    ```bash
    git clone <repository-url>
    cd <repository-directory>
    ```

2.  **Install Python Dependencies**
    This project uses `uv` for dependency management, but you can also use pip.
    ```bash
    pip install -e .
    # OR if using uv
    uv sync
    ```

3.  **Prepare Ollama**
    Make sure Ollama is running (`ollama serve`). Pull the necessary models:
    ```bash
    ollama pull embeddinggemma:latest
    ollama pull qwen2.5:14b  # Or the model you intend to use for generation
    ```
    *Note: The Weaviate schema is configured to use `text2vec-ollama`. Ensure the model name in `03_weaviate_schema.py` matches what you have pulled.*

## Running the Application

### 1. Start Infrastructure
Start the Weaviate vector database and OpenWebUI services:
```bash
docker-compose up -d
```

### 2. Data Processing Pipeline
Run the scripts in order to process data and ingest it into Weaviate.

*   **Step 1: Data Filtering**
    Filters raw parquet files to a manageable size.
    ```bash
    python 01_dataprocessing.py
    ```

*   **Step 2: Chunking**
    Chunks the articles into fixed-size segments with overlap.
    ```bash
    python 02_chunker.py
    ```

*   **Step 3: Ingestion & Indexing**
    Creates the Weaviate schema and ingests the chunked data, generating embeddings.
    ```bash
    python 03_weaviate_schema.py
    ```

### 3. Access the Interface
Once the services are running and data is ingested:
-   Open your browser and go to **[http://localhost:3000](http://localhost:3000)**.
-   Configure OpenWebUI to use the Ollama models.
-   Start asking questions in any supported language!

## Evaluation

To evaluate the retrieval performance (MRR) of the system:

1.  Ensure the system is running and data is ingested.
2.  Run the evaluation script:
    ```bash
    python evaluation/calculate_mrr.py
    ```
    This will read questions from `evaluation/generated_questions.json`, query Weaviate, and output the Mean Reciprocal Rank scores.

## Project Structure

-   `data/`: Stores raw, filtered, and chunked data.
-   `evaluation/`: Scripts and data for evaluating model performance.
-   `pipelines/`: OpenWebUI pipeline configurations.
-   `01_dataprocessing.py`: Data filtering script.
-   `02_chunker.py`: Text chunking script.
-   `03_weaviate_schema.py`: Weaviate schema creation and data ingestion.
-   `docker-compose.yaml`: Service orchestration.
-   `report.md`: Detailed project report.
