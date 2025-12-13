"""
Wikipedia RAG Pipeline for Open WebUI
Retrieves relevant chunks from Weaviate and generates responses using Ollama.
"""

from typing import List, Optional, Generator
from pydantic import BaseModel, Field
import requests
import json
from pipelines import Pipeline


class Valves(BaseModel):
    """Configuration options for the pipeline."""
    
    WEAVIATE_HOST: str = Field(
        default="http://host.docker.internal:8080",
        description="Weaviate server URL"
    )
    
    OLLAMA_HOST: str = Field(
        default="http://host.docker.internal:11434",
        description="Ollama server URL"
    )
    
    GENERATION_MODEL: str = Field(
        default="qwen3:4b",
        description="Ollama model for text generation"
    )
    
    EMBEDDING_MODEL: str = Field(
        default="embeddinggemma:latest",
        description="Ollama model for embeddings"
    )
    
    COLLECTION_NAME: str = Field(
        default="WikipediaChunk",
        description="Weaviate collection name"
    )
    
    TOP_K: int = Field(
        default=5,
        description="Number of chunks to retrieve"
    )
    
    INCLUDE_SOURCES: bool = Field(
        default=True,
        description="Include source citations in response"
    )


class WikipediaRAGPipeline(Pipeline):
    """
    RAG Pipeline that searches Wikipedia chunks in Weaviate and generates responses.
    """
    
    def __init__(self, valves: Valves):
        super().__init__(valves=valves)
        self.name = "Wikipedia RAG"
    
    def on_startup(self):
        """Called when the server starts."""
        print("Wikipedia RAG Pipeline started")
        print(f"Weaviate: {self.valves.WEAVIATE_HOST}")
        print(f"Ollama: {self.valves.OLLAMA_HOST}")
    
    def on_shutdown(self):
        """Called when the server shuts down."""
        print("Wikipedia RAG Pipeline stopped")
    
    def get_embedding(self, text: str) -> Optional[List[float]]:
        """Get embedding vector from Ollama."""
        try:
            response = requests.post(
                f"{self.valves.OLLAMA_HOST}/api/embed",
                json={
                    "model": self.valves.EMBEDDING_MODEL,
                    "input": text
                },
                timeout=30
            )
            response.raise_for_status()
            result = response.json()
            embeddings = result.get("embeddings", [])
            if embeddings:
                return embeddings[0]
            return None
        except Exception as e:
            print(f"Error getting embedding: {e}")
            return None
    
    def search_weaviate(self, query: str, limit: int) -> List[dict]:
        """Search Weaviate for relevant chunks using vector similarity."""
        try:
            # Get query embedding
            query_vector = self.get_embedding(query)
            if not query_vector:
                raise Exception("Failed to get query embedding")
            
            # Build GraphQL query
            # Note: Weaviate GraphQL requires the vector as a JSON array in the query string
            vector_str = json.dumps(query_vector)
            graphql_query = f"""
            {{
                Get {{
                    {self.valves.COLLECTION_NAME}(
                        nearVector: {{
                            vector: {vector_str}
                        }}
                        limit: {limit}
                    ) {{
                        article_id
                        title
                        url
                        language
                        chunk_content
                        chunk_index
                        _additional {{
                            distance
                        }}
                    }}
                }}
            }}
            """
            
            # Execute query
            response = requests.post(
                f"{self.valves.WEAVIATE_HOST}/v1/graphql",
                headers={"Content-Type": "application/json"},
                json={"query": graphql_query},
                timeout=30
            )
            response.raise_for_status()
            data = response.json()
            
            # Extract chunks
            chunks = data.get("data", {}).get("Get", {}).get("WikipediaChunk", [])
            return chunks
            
        except Exception as e:
            print(f"Weaviate search error: {e}")
            return []
    
    def format_context(self, chunks: List[dict]) -> str:
        """Format retrieved chunks into context string."""
        if not chunks:
            return "No relevant information found in the knowledge base."
        
        context_parts = []
        for i, chunk in enumerate(chunks, 1):
            title = chunk.get("title", "Unknown")
            language = chunk.get("language", "unknown")
            content = chunk.get("chunk_content", "")
            
            context_parts.append(f"[Source {i}] Title: {title} ({language})\n\n---\n\n{content}")
        
        return "\n\n".join(context_parts)
    
    def format_sources(self, chunks: List[dict]) -> str:
        """Format source citations."""
        if not chunks:
            return ""
        
        sources = []
        seen_titles = set()
        
        for chunk in chunks:
            title = chunk.get("title", "Unknown")
            url = chunk.get("url", "")
            
            if title not in seen_titles:
                sources.append(f"- **{title}** ({url})")
                seen_titles.add(title)
        
        if sources:
            return "\n\n**Sources:**\n" + "\n".join(sources)
        return ""
    
    def generate_response(self, context: str, query: str) -> Generator[str, None, None]:
        """Generate response using Ollama with streaming."""
        system_prompt = """You are a helpful assistant that answers questions based on the provided context from Wikipedia articles. 

Instructions:
- Answer the question based ONLY on the provided context
- If the context doesn't contain enough information, say so
- Be concise but informative
- The context may be in different languages - understand and respond appropriately
- Do not make up information not present in the context"""
        
        user_prompt = f"""Context from Wikipedia:

{context}

Question: {query}

Please provide a helpful answer based on the context above."""
        
        try:
            response = requests.post(
                f"{self.valves.OLLAMA_HOST}/api/chat",
                json={
                    "model": self.valves.GENERATION_MODEL,
                    "messages": [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt}
                    ],
                    "stream": True
                },
                timeout=120,
                stream=True
            )
            response.raise_for_status()
            
            for line in response.iter_lines():
                if line:
                    try:
                        data = json.loads(line)
                        if "message" in data and "content" in data["message"]:
                            content = data["message"]["content"]
                            if content:
                                yield content
                    except json.JSONDecodeError:
                        continue
                        
        except Exception as e:
            yield f"Error generating response: {str(e)}"
    
    def pipe(
        self,
        user_message: str,
        model_id: str,
        messages: List[dict],
        body: dict
    ) -> Generator[dict, None, None]:
        """
        Main pipeline function called by Open WebUI.
        
        Args:
            user_message: The user's question
            model_id: The model ID (this pipeline)
            messages: Chat history
            body: Full request body
        """
        print(f"RAG Query: {user_message}")
        
        # Search Weaviate for relevant chunks
        chunks = self.search_weaviate(user_message, self.valves.TOP_K)
        print(f"Retrieved {len(chunks)} chunks")
        
        if not chunks:
            yield {
                "content": "I couldn't find any relevant information in the knowledge base to answer your question.",
                "tokens": 0
            }
            return
        
        # Format context
        context = self.format_context(chunks)
        
        # Generate response with streaming
        tokens = 0
        for content in self.generate_response(context, user_message):
            tokens += len(content.split())
            yield {
                "content": content,
                "tokens": tokens
            }
        
        # Add sources if enabled
        if self.valves.INCLUDE_SOURCES:
            sources = self.format_sources(chunks)
            if sources:
                yield {
                    "content": sources,
                    "tokens": tokens
                }
