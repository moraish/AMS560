"""
Document chunking script.
Reads parquet files from data/filtered, chunks the text, and writes to data/chunked as JSON.
Uses fixed-size chunking with overlap.
"""

import json
from pathlib import Path
import pandas as pd
import logging
from datetime import datetime
from tqdm import tqdm

# Configure logging
log_dir = Path("logs")
log_dir.mkdir(exist_ok=True)
log_filename = log_dir / f"chunking_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[
        logging.FileHandler(log_filename),
        logging.StreamHandler(),
    ],
)
logger = logging.getLogger(__name__)

# Chunking parameters
CHUNK_SIZE = 1000  # characters
CHUNK_OVERLAP = 200  # characters


def chunk_text(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[dict]:
    """
    Split text into fixed-size chunks with overlap.
    
    Args:
        text: The text to chunk
        chunk_size: Size of each chunk in characters
        overlap: Number of overlapping characters between chunks
    
    Returns:
        List of dictionaries containing chunk data with index and content
    """
    if not text or len(text.strip()) == 0:
        return []
    
    chunks = []
    start = 0
    chunk_index = 0
    
    while start < len(text):
        # Get the chunk
        end = start + chunk_size
        chunk_content = text[start:end]
        
        # Only add non-empty chunks
        if chunk_content.strip():
            chunks.append({
                "chunk_index": chunk_index,
                "chunk_content": chunk_content,
                "start_char": start,
                "end_char": min(end, len(text)),
            })
            chunk_index += 1
        
        # Move start position (chunk_size - overlap)
        start += chunk_size - overlap
        
        # Prevent infinite loop for very small texts
        if chunk_size <= overlap:
            break
    
    return chunks


def process_files():
    """
    Process all parquet files from data/filtered, chunk the text, and save to data/chunked.
    """
    logger.info("=" * 60)
    logger.info("Starting document chunking process")
    logger.info(f"Chunk size: {CHUNK_SIZE} characters")
    logger.info(f"Chunk overlap: {CHUNK_OVERLAP} characters")
    logger.info("=" * 60)

    # Define directories
    filtered_dir = Path("data/filtered")
    chunked_dir = Path("data/chunked")

    if not filtered_dir.exists():
        logger.error(f"Directory {filtered_dir} does not exist.")
        logger.error("Please run 01_dataprocessing.py first to create filtered files.")
        return

    # Create chunked directory
    chunked_dir.mkdir(parents=True, exist_ok=True)

    # Map filenames to language identifiers
    language_map = {
        "chinese.parqeut": "chinese",
        "english.parquet": "english",
        "franch.parquet": "french",  # Note: filename has typo "franch"
        "hindi.parquet": "hindi",
        "spanish.parquet": "spanish",
    }

    # Track processing results
    processing_log = []
    total_chunks = 0
    total_articles = 0

    for file_idx, (filename, language) in enumerate(language_map.items(), 1):
        file_path = filtered_dir / filename
        file_start_time = datetime.now()

        if not file_path.exists():
            logger.warning(f"[{file_idx}/{len(language_map)}] File {file_path} not found. Skipping...")
            processing_log.append({
                "filename": filename,
                "language": language,
                "status": "SKIPPED",
                "reason": "File not found",
                "articles": 0,
                "chunks": 0,
            })
            continue

        logger.info(f"\n[{file_idx}/{len(language_map)}] Processing {language} articles from {filename}...")

        # Read the parquet file
        logger.info("  Reading parquet file...")
        df = pd.read_parquet(file_path)
        num_articles = len(df)
        logger.info(f"  Found {num_articles} articles to chunk.")

        # Process each article and create chunks
        all_chunks = []

        for _, row in tqdm(df.iterrows(), total=num_articles, desc=f"  Chunking {language}", unit="articles"):
            article_id = str(row["id"])
            url = str(row["url"])
            title = str(row["title"])
            text = str(row["text"])

            # Chunk the text
            text_chunks = chunk_text(text)

            # Create chunk objects with article metadata
            for chunk in text_chunks:
                chunk_obj = {
                    "article_id": article_id,
                    "url": url,
                    "title": title,
                    "language": language,
                    "chunk_index": chunk["chunk_index"],
                    "chunk_content": chunk["chunk_content"],
                    "start_char": chunk["start_char"],
                    "end_char": chunk["end_char"],
                    "total_chunks_in_article": len(text_chunks),
                }
                all_chunks.append(chunk_obj)

        # Write to JSON file
        output_filename = f"{language}_chunks.json"
        output_path = chunked_dir / output_filename

        logger.info(f"  Writing {len(all_chunks)} chunks to {output_path}...")
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(all_chunks, f, ensure_ascii=False, indent=2)

        file_end_time = datetime.now()
        duration = (file_end_time - file_start_time).total_seconds()

        total_chunks += len(all_chunks)
        total_articles += num_articles

        # Log successful processing
        processing_log.append({
            "filename": filename,
            "language": language,
            "status": "SUCCESS",
            "articles": num_articles,
            "chunks": len(all_chunks),
            "avg_chunks_per_article": round(len(all_chunks) / num_articles, 2) if num_articles > 0 else 0,
            "output_file": output_filename,
            "duration_seconds": round(duration, 2),
        })

        logger.info(f"  ✓ Completed {language}: {num_articles} articles → {len(all_chunks)} chunks in {duration:.2f}s")

    # Final summary
    logger.info("\n" + "=" * 60)
    logger.info("CHUNKING COMPLETE - SUMMARY")
    logger.info("=" * 60)
    logger.info(f"Total articles processed: {total_articles}")
    logger.info(f"Total chunks created: {total_chunks}")
    logger.info(f"Average chunks per article: {total_chunks / total_articles:.2f}" if total_articles > 0 else "N/A")
    logger.info(f"Output directory: {chunked_dir}")
    logger.info(f"\nFiles processed:")

    for entry in processing_log:
        status_icon = "✓" if entry["status"] == "SUCCESS" else "✗"
        if entry["status"] == "SUCCESS":
            logger.info(
                f"  {status_icon} {entry['filename']}: {entry['articles']} articles → "
                f"{entry['chunks']} chunks ({entry['avg_chunks_per_article']} avg) - {entry['duration_seconds']}s"
            )
        else:
            logger.info(f"  {status_icon} {entry['filename']}: {entry['status']} - {entry.get('reason', '')}")

    logger.info("=" * 60)
    logger.info(f"Log file saved to: {log_filename}")
    logger.info("=" * 60)


if __name__ == "__main__":
    process_files()
