import weaviate
import json
from pathlib import Path
from tqdm import tqdm
import logging
from datetime import datetime

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

def calculate_mrr():
    # Paths
    questions_path = Path("evaluation/generated_questions.json")
    
    if not questions_path.exists():
        logger.error(f"Questions file not found at {questions_path}")
        return

    # Load questions
    with open(questions_path, "r", encoding="utf-8") as f:
        questions = json.load(f)
    
    logger.info(f"Loaded {len(questions)} questions.")

    # Connect to Weaviate
    try:
        client = weaviate.connect_to_local()
    except Exception as e:
        logger.error(f"Failed to connect to Weaviate: {e}")
        return

    try:
        collection_name = "WikipediaChunk"
        if not client.collections.exists(collection_name):
            logger.error(f"Collection '{collection_name}' does not exist in Weaviate.")
            return
        
        collection = client.collections.get(collection_name)
        
        results_by_language = {}
        total_reciprocal_rank = 0
        total_questions = 0

        # Process each question
        for q in tqdm(questions, desc="Evaluating MRR"):
            query_text = q["question"]
            target_article_id = q["source_article_id"]
            target_chunk_index = q["source_chunk_index"]
            language = q["language"]

            if language not in results_by_language:
                results_by_language[language] = {"reciprocal_rank_sum": 0, "count": 0}

            # Perform search
            # Using hybrid search to match the likely retrieval strategy, or just near_text
            # We'll use near_text as it's standard for semantic search evaluation
            response = collection.query.near_text(
                query=query_text,
                limit=100, # Top 100 for MRR
                return_metadata=["score", "distance"],
                return_properties=["article_id", "chunk_index", "chunk_content"]
            )

            rank = float('inf')
            found = False
            
            for i, obj in enumerate(response.objects):
                # Check if this is the correct chunk
                # Note: article_id in Weaviate is stored as TEXT, so we compare as strings
                # chunk_index is INT
                
                res_article_id = obj.properties.get("article_id")
                res_chunk_index = obj.properties.get("chunk_index")

                # Ensure types match for comparison
                if str(res_article_id) == str(target_article_id) and int(res_chunk_index) == int(target_chunk_index):
                    rank = i + 1
                    found = True
                    break
            
            reciprocal_rank = 0
            if found:
                reciprocal_rank = 1.0 / rank
            
            total_reciprocal_rank += reciprocal_rank
            total_questions += 1
            
            results_by_language[language]["reciprocal_rank_sum"] += reciprocal_rank
            results_by_language[language]["count"] += 1

        # Calculate and print results
        logger.info("\n" + "="*40)
        logger.info("MRR EVALUATION RESULTS")
        logger.info("="*40)
        
        if total_questions > 0:
            overall_mrr = total_reciprocal_rank / total_questions
            logger.info(f"Overall MRR: {overall_mrr:.4f} (over {total_questions} questions)")
        else:
            logger.info("No questions processed.")

        logger.info("-" * 40)
        logger.info("MRR by Language:")
        
        for lang, data in results_by_language.items():
            if data["count"] > 0:
                lang_mrr = data["reciprocal_rank_sum"] / data["count"]
                logger.info(f"  {lang.capitalize()}: {lang_mrr:.4f} ({data['count']} questions)")
            else:
                logger.info(f"  {lang.capitalize()}: N/A")
        
        logger.info("="*40)

        # Save detailed results to file
        output_file = Path("evaluation/mrr_results.json")
        output_data = {
            "timestamp": datetime.now().isoformat(),
            "overall_mrr": overall_mrr if total_questions > 0 else 0,
            "total_questions": total_questions,
            "by_language": {
                lang: {
                    "mrr": data["reciprocal_rank_sum"] / data["count"] if data["count"] > 0 else 0,
                    "count": data["count"]
                }
                for lang, data in results_by_language.items()
            }
        }
        
        with open(output_file, "w", encoding="utf-8") as f:
            json.dump(output_data, f, indent=2)
        
        logger.info(f"Results saved to {output_file}")

    finally:
        client.close()

if __name__ == "__main__":
    calculate_mrr()
