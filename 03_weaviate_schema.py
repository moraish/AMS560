"""
Weaviate schema creation and data import script.
Creates a collection for multilingual Wikipedia article chunks and imports data from chunked JSON files.
"""

import weaviate
from weaviate.classes.config import Configure, Property, DataType
from pathlib import Path
import json
import logging
from datetime import datetime
from tqdm import tqdm

# Configure logging
log_dir = Path("logs")
log_dir.mkdir(exist_ok=True)
log_filename = log_dir / f"ingestion_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[
        logging.FileHandler(log_filename),
        logging.StreamHandler(),  # Also print to console
    ],
)
logger = logging.getLogger(__name__)


def create_collection_and_import_data():
    """
    Create a Weaviate collection for Wikipedia article chunks and import data from chunked JSON files.
    """
    logger.info("=" * 60)
    logger.info("Starting Weaviate ingestion process")
    logger.info("=" * 60)

    # Define the chunked data directory
    chunked_dir = Path("data/chunked")

    if not chunked_dir.exists():
        logger.error(f"Directory {chunked_dir} does not exist.")
        logger.error("Please run 02_chunker.py first to create chunked files.")
        return

    # Map JSON filenames to language identifiers
    language_files = {
        "chinese_chunks.json": "chinese",
        "english_chunks.json": "english",
        "french_chunks.json": "french",
        "hindi_chunks.json": "hindi",
        "spanish_chunks.json": "spanish",
    }

    # Track ingestion results
    ingestion_log = []

    # Connect to local Weaviate instance (default: localhost:8080)
    logger.info("Connecting to local Weaviate instance...")
    with weaviate.connect_to_local() as client:
        logger.info("Connected successfully!")

        collection_name = "WikipediaChunk"

        # Check if collection already exists and delete it for fresh start
        if client.collections.exists(collection_name):
            logger.info(f"Collection '{collection_name}' already exists. Deleting...")
            client.collections.delete(collection_name)
            logger.info(f"Collection '{collection_name}' deleted.")

        # Create the collection with schema and Ollama vectorizer
        logger.info(f"Creating collection '{collection_name}'...")
        chunks_collection = client.collections.create(
            name=collection_name,
            vectorizer_config=Configure.Vectorizer.text2vec_ollama(
                api_endpoint="http://host.docker.internal:11434",  # Ollama running on host machine
                model="embeddinggemma:latest",
            ),
            properties=[
                Property(name="article_id", data_type=DataType.TEXT, description="Original article ID"),
                Property(name="url", data_type=DataType.TEXT, description="URL of the article"),
                Property(name="title", data_type=DataType.TEXT, description="Title of the article"),
                Property(name="language", data_type=DataType.TEXT, description="Language of the article"),
                Property(name="chunk_index", data_type=DataType.INT, description="Index of this chunk within the article"),
                Property(name="chunk_content", data_type=DataType.TEXT, description="Content of this chunk"),
                Property(name="start_char", data_type=DataType.INT, description="Starting character position in original text"),
                Property(name="end_char", data_type=DataType.INT, description="Ending character position in original text"),
                Property(name="total_chunks_in_article", data_type=DataType.INT, description="Total number of chunks in the parent article"),
            ],
        )
        logger.info(f"Collection '{collection_name}' created successfully!")

        # Get the collection for importing data
        chunks_collection = client.collections.get(collection_name)

        # Import data from all JSON files
        total_imported = 0
        total_files = len(language_files)

        logger.info(f"\nStarting data import from {total_files} files...")

        for file_idx, (filename, language) in enumerate(language_files.items(), 1):
            file_path = chunked_dir / filename
            file_start_time = datetime.now()

            if not file_path.exists():
                logger.warning(f"[{file_idx}/{total_files}] File {file_path} not found. Skipping...")
                ingestion_log.append({
                    "filename": filename,
                    "language": language,
                    "status": "SKIPPED",
                    "reason": "File not found",
                    "records": 0,
                })
                continue

            logger.info(f"\n[{file_idx}/{total_files}] Processing {language} chunks from {filename}...")

            # Read the JSON file
            logger.info(f"  Reading JSON file...")
            with open(file_path, "r", encoding="utf-8") as f:
                chunks_data = json.load(f)
            
            num_chunks = len(chunks_data)
            logger.info(f"  Found {num_chunks} chunks to import.")

            # Prepare data objects with progress bar
            logger.info(f"  Preparing data objects...")
            data_objects = []
            for chunk in tqdm(chunks_data, desc=f"  Preparing {language}", unit="chunks"):
                obj = {
                    "article_id": chunk["article_id"],
                    "url": chunk["url"],
                    "title": chunk["title"],
                    "language": chunk["language"],
                    "chunk_index": chunk["chunk_index"],
                    "chunk_content": chunk["chunk_content"],
                    "start_char": chunk["start_char"],
                    "end_char": chunk["end_char"],
                    "total_chunks_in_article": chunk["total_chunks_in_article"],
                }
                data_objects.append(obj)

            # Batch import with fixed size and progress bar
            logger.info(f"  Importing and vectorizing {language} chunks...")
            with chunks_collection.batch.fixed_size(batch_size=200) as batch:
                for obj in tqdm(data_objects, desc=f"  Ingesting {language}", unit="chunks"):
                    batch.add_object(properties=obj)

            file_end_time = datetime.now()
            duration = (file_end_time - file_start_time).total_seconds()

            total_imported += len(data_objects)

            # Log successful ingestion
            ingestion_log.append({
                "filename": filename,
                "language": language,
                "status": "SUCCESS",
                "records": len(data_objects),
                "duration_seconds": round(duration, 2),
            })

            logger.info(f"  ✓ Completed {language}: {len(data_objects)} chunks in {duration:.2f}s")

        # Final summary
        logger.info("\n" + "=" * 60)
        logger.info("INGESTION COMPLETE - SUMMARY")
        logger.info("=" * 60)
        logger.info(f"Total chunks imported: {total_imported}")
        logger.info(f"Collection: {collection_name}")
        logger.info(f"\nFiles processed:")

        for entry in ingestion_log:
            status_icon = "✓" if entry["status"] == "SUCCESS" else "✗"
            if entry["status"] == "SUCCESS":
                logger.info(f"  {status_icon} {entry['filename']}: {entry['records']} chunks ({entry['language']}) - {entry['duration_seconds']}s")
            else:
                logger.info(f"  {status_icon} {entry['filename']}: {entry['status']} - {entry.get('reason', '')}")

        logger.info("=" * 60)
        logger.info(f"Log file saved to: {log_filename}")
        logger.info("=" * 60)


if __name__ == "__main__":
    create_collection_and_import_data()
