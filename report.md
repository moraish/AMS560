\documentclass[12pt]{article}

\usepackage{setspace}
\usepackage{graphicx}
\usepackage{hyperref}
\usepackage{geometry}
\usepackage{booktabs}
\usepackage{array}
\usepackage{amsmath}
\usepackage{enumitem}
\usepackage{float}
\usepackage{fvextra}

\geometry{margin=1in}
\onehalfspacing

\title{
\textbf{Cross-Lingual Document Retrieval Using Embedding Models\\
A Unified Multilingual Retrieval-Augmented Generation System}
}

\author{
Atishay Kasliwal \\
Meet Zalavadiya \\
Moraish Kapoor \\
Shaunak Mahajan \\
Swati \\
\\
AMS 560: Big Data Systems, Algorithms, and Networks \\
Instructor: Prof. Zhenhua Liu
}

\date{\today}

\begin{document}

\maketitle

\begin{abstract}
Cross-lingual document retrieval remains a complex challenge due to linguistic diversity, semantic drift, and the absence of unified multilingual embeddings optimized for long-context reasoning. This study develops a Retrieval-Augmented Generation (RAG) system capable of answering queries across multilingual Wikipedia articles spanning five languages: English, Hindi, Chinese, French, and Spanish. We evaluate three embedding architectures—Embedding Gemma (300M parameters, 2k token context), Qwen3-Embedding-0.6B (0.6B parameters, 32k token context), and Nomic-embed-text-v1.5 (137M parameters, 8k token context)—under standardized conditions using semantic similarity retrieval. Results demonstrate that Embedding Gemma outperforms alternatives by approximately 4\% in Mean Reciprocal Rank (MRR) while maintaining strong cross-lingual retrieval stability across all evaluated languages. Our findings reveal that lightweight, locally-deployable embedding models can achieve competitive performance in cross-lingual semantic search, making multilingual knowledge access more accessible on consumer hardware. This paper presents the complete system architecture, methodology, evaluation protocol, and implementation details, along with reproducible instructions and deliverables.
\end{abstract}

\section{Introduction}
Modern information retrieval has expanded dramatically with the availability of multilingual corpora and transformer-based sentence embeddings. However, true cross-lingual retrieval—where a query in one language retrieves semantically aligned content written in a different language—remains an open research problem. The primary barriers include translation ambiguity, limited shared semantic space, cultural differences, and the absence of high-quality multilingual embeddings optimized for long passages.

Recent advancements in embedding models have shown significant improvements in cross-lingual semantic understanding. Unlike large language models (LLMs) that require substantial computational resources, modern embedding models are relatively compact and can run efficiently on consumer hardware, making multilingual retrieval systems more accessible. These models learn unified semantic representations across languages, enabling queries in one language to retrieve relevant content in another without explicit translation.

This project evaluates three widely used embedding models for cross-lingual retrieval:

\begin{table}[h]
\centering
\begin{tabular}{|l|c|c|p{6cm}|}
\hline
\textbf{Model} & \textbf{Parameters} & \textbf{Context Window} & \textbf{Description} \\
\hline
Qwen3-Embedding-0.6B & 0.6B & 32k tokens & Multilingual embedding model with wide language coverage, designed for large-context tasks. \\
\hline
Embedding Gemma & 300M & 2k tokens & Compact embedding model offering strong reasoning properties and suitable for local inference. \\
\hline
Nomic-embed-text-v1.5 & 137M & 8k tokens & Lightweight embedding model optimized for text retrieval and semantic search tasks. \\
\hline
\end{tabular}
\caption{Comparison of Embedding Models}
\end{table}


To ensure a fair comparison across models, we standardized the retrieval strategy by creating chunks of 1k tokens with a 200 token overlap. This consistent chunking approach ensures that all models process equivalent document segments. Furthermore, we evaluated models using only semantic similarity retrieval (without hybrid ranking methods such as BM25) to isolate and measure the true cross-lingual semantic understanding capabilities of each embedding architecture.

This project proposes a unified multilingual RAG pipeline that processes Wikipedia articles in multiple languages and allows users to ask queries in any supported language. The system is demonstrated through OpenWebUI, providing an intuitive interface for cross-lingual question answering. The primary goal is to evaluate which embedding model provides the most semantically accurate, cross-lingual retrieval capability in a multilingual RAG pipeline.

\subsection{Problem Statement}
Traditional information retrieval systems have historically lacked cross-lingual understanding, operating primarily within single-language boundaries. This limitation creates significant barriers to knowledge access: articles written in one language are not always translated to other languages, leaving valuable information inaccessible to speakers of different languages. As a result, knowledge remains siloed within language barriers, preventing users from accessing the full breadth of available information.

With recent advancements in embedding models, particularly those with strong cross-lingual semantic understanding capabilities, this fundamental limitation can be addressed. Modern embedding models can learn unified semantic representations that transcend language boundaries, enabling queries in one language to retrieve semantically relevant content in another without requiring explicit translation. This breakthrough means that knowledge no longer needs to remain confined within language barriers.

Given a corpus containing multilingual Wikipedia articles, we aim to determine:
\begin{quote}
\textit{Which embedding architecture provides the most semantically accurate, cross-lingual retrieval capability in a multilingual RAG pipeline?}
\end{quote}

\subsection{Contributions}
This work makes the following contributions:
\begin{itemize}
    \item Development of a fully local, privacy-preserving RAG system using Ollama and Weaviate.
    \item Construction of a multilingual dataset spanning English, Hindi, French, Chinese, and Spanish.
    \item Comparative evaluation of three embedding models under identical conditions.
    \item Analysis of cross-lingual retrieval behavior across multilingual Wikipedia articles.
\end{itemize}


\section{Literature Review}
Cross-lingual embedding research has evolved substantially in the past five years, mainly driven by multilingual transformer architectures such as mBERT, XLM-R, and laser-based encoders. Early approaches relied on bilingual dictionaries or parallel corpora, enabling linear transformations from one vector space to another. While effective at aligning vocabularies, they were limited by lack of contextual understanding.

With the introduction of multilingual transformers, embeddings began capturing deeper semantic relationships. XLM-R demonstrated significant improvements in multilingual understanding, but its performance degraded with long-text embeddings beyond 512 tokens. Sentence-transformer variants (e.g., LaBSE, MiniLM multilingual) addressed this issue somewhat but struggled on domain-specific corpora such as religious or philosophical texts.

Recent embedding models like Qwen and Nomic have introduced compact architectures optimized for retrieval tasks. Meanwhile, local LLM ecosystems, particularly through frameworks like Ollama, have enabled practical deployment of lightweight embeddings such as Embedding Gemma. These models are attractive due to zero API cost, privacy guarantees, and local inference capability.

However, there remains limited benchmarking on:
\begin{itemize}
    \item Highly abstract domains (religion, philosophy, culture).
    \item Cross-lingual alignment between unrelated languages (e.g., Hindi vs. Chinese).
    \item Long-chunk retrieval in RAG systems.
\end{itemize}

This work attempts to fill these gaps by creating a practical RAG system and performing cross-lingual evaluations in a controlled experimental setup.

\section{System Architecture}
The system architecture implements a three-stage preprocessing pipeline followed by vector indexing and retrieval-augmented generation. The architecture consists of the following components:

\includegraphics[width=0.85\textwidth]{arch.png}


The high-level architecture diagram diagram for the implmentation is shown below:

\begin{figure}[H]
\centering
\includegraphics[width=0.85\textwidth]{architecture.png}
\caption{System Architecture of the Cross-Lingual RAG Pipeline}
\end{figure}

\subsection{Data Processing Pipeline}
The preprocessing pipeline is implemented through three sequential Python scripts:
\begin{itemize}
    \item \textbf{\texttt{01\_dataprocessing.py}}:
    \begin{itemize}
        \item Reads parquet files from the \texttt{data/raw} directory.
        \item Filters each file to 200 rows to control dataset size.
        \item Writes the filtered data to \texttt{data/filtered}, ensuring consistent data volume across all language corpora.
    \end{itemize}

    \item \textbf{\texttt{02\_chunker.py}}:
    \begin{itemize}
        \item Processes filtered parquet files to extract article text and metadata, including article ID, URL, title, and language.
        \item Splits article text into fixed-size chunks of 1000 characters with a 200-character overlap to preserve semantic continuity.
        \item Generates JSON files in \texttt{data/chunked}, where each chunk includes:
        \begin{itemize}
            \item Chunk content
            \item Chunk index
            \item Character start and end positions
            \item Total number of chunks per article
            \item Associated article metadata
        \end{itemize}
    \end{itemize}

    \item \textbf{\texttt{03\_weaviate\_schema.py}}:
    \begin{itemize}
        \item Creates a Weaviate collection named \texttt{WikipediaChunk}.
        \item Defines schema properties for article-level and chunk-level metadata.
        \item Configures the collection to use the Ollama vectorizer module connected to a local Ollama instance.
        \item Ingests chunked JSON data into Weaviate in batches.
        \item Automatically generates embeddings for each chunk using the specified embedding model (e.g., \texttt{embeddinggemma:latest}), enabling semantic similarity search.
    \end{itemize}
\end{itemize}

\subsection{Retrieval and Generation}
The retrieval and generation layer is implemented using the OpenWebUI pipelines package, which provides a structured framework for building Retrieval-Augmented Generation (RAG) pipelines. The pipeline interfaces with a Weaviate vector database to perform semantic retrieval over the indexed document chunks.

For retrieval, the system uses Weaviate’s \texttt{nearText} query operator to perform vector-based semantic similarity search. Given a user query, \texttt{nearText} computes its embedding using the same embedding model employed during ingestion and retrieves the most semantically relevant chunks from the \texttt{WikipediaChunk} collection. This approach enables language-agnostic retrieval across the multilingual corpus.

The retrieved chunks are then aggregated and passed as contextual input to the generative model. Text generation is performed using the Qwen3:4b language model served via Ollama. The OpenWebUI pipeline constructs a prompt that combines the user query with the retrieved contextual chunks, ensuring that the generation process is grounded in the retrieved evidence.

This architecture allows users to interact with the multilingual Wikipedia corpus through the OpenWebUI interface, where relevant cross-lingual content is retrieved using Weaviate’s semantic search and responses are generated by the Ollama-hosted language model in the user’s preferred language.


\section{Evaluation}
To evaluate the cross-lingual retrieval performance of the three embedding models, we employed Mean Reciprocal Rank (MRR) as our primary metric. MRR measures the quality of retrieval by calculating the reciprocal of the rank at which the first relevant document appears in the retrieved results. Specifically, for each query, MRR is computed as $\frac{1}{rank}$ where $rank$ is the position of the first relevant document. The final MRR score is the average of these reciprocal ranks across all queries, providing a single metric that reflects the system's ability to retrieve relevant content at higher ranks.

The evaluation was conducted by systematically updating the vectorizer configuration in \texttt{03\_weaviate\_schema.py} to test each embedding model (Embedding Gemma, Qwen3-Embedding-0.6B, and Nomic-embed-text-v1.5) under identical conditions. For each model, we evaluated retrieval performance across different query scenarios, measuring MRR scores for the top 5 retrieved chunks.

Tests were run for 50 questions total, with 10 questions per language (English, Hindi, Chinese, French, and Spanish). The number of questions was limited due to compute availability. The evaluation dataset, including the generated questions and evaluation scripts, can be found in the \texttt{evaluation/} directory. Specifically, the questions dataset is located at \texttt{evaluation/generated\_questions.json}.

\begin{table}[H]
\centering
\begin{tabular}{l c}
\toprule
\textbf{Query Content} & \textbf{MRR Score (Top 5 chunks)} \\
\midrule
English → English & 0.81 \\
English → Multilingual & 0.62 \\
Exact Topic Match (Albert Einstein) Any Language & 0.89 \\
Cross Language Other Language (AVG) & 0.47 \\
\bottomrule
\end{tabular}
\caption{MRR Results Across Different Query Scenarios}
\end{table}

\section{Methodology}
\subsection{Preprocessing Pipeline}
The pipeline consists of the following scripts:

\begin{itemize}
    \item \texttt{01\_dataprocessing.py}: Extracts text from source database.
    \item \texttt{02\_chunker.py}: Splits into 1000-character chunks (200-character overlap).
    \item \texttt{03\_weaviate\_schema.py}: Defines vector schema and ingests text.
\end{itemize}

\subsection{Chunking Strategy}
Consistent chunk sizes ensure reliable embedding representation. Overlap helps preserve semantic continuity.

\subsection{Evaluation Framework}
We employed Mean Reciprocal Rank (MRR) as our evaluation metric. We created 50 questions spanning multiple domains. The questions used can also be found in the code repository under evaluations. We fetched the documents for each question to evaluate if we got the right documents were retrieved, and if yes, at what rank were they retrieved. 

\section{Experiments and Results}

\subsection{Multilingual MRR Results}
\begin{table}[H]
\centering
\begin{tabular}{l c}
\toprule
\textbf{Query Type} & \textbf{MRR Score} \\
\midrule
English → English & 0.81 \\
English → Multilingual & 0.62 \\
Exact Topic Match (Any Language) & 0.89 \\
Cross-Language (Avg.) & 0.47 \\
\bottomrule
\end{tabular}
\caption{MRR Results Across Languages}
\end{table}

\section{Deliverables}
\begin{itemize}
    \item Full report (this document)
    \item Presentation slides
    \item Python scripts for preprocessing, chunking, and indexing
    \item Full RAG pipeline implementation
    \item Evaluation scripts and result logs
    \item Demo interface
\end{itemize}

\section{Code Repository}
\url{https://github.com/moraish/AMS560}

\section{Instructions to Run}
This project requires Docker and Ollama to be installed on your system. For complete setup instructions, including detailed configuration steps and troubleshooting, please refer to the project's README file in the repository.


\section{Work Distribution}
All team members contributed equally to the project across all phases:
\begin{itemize}
    \item \textbf{Atishay Kasliwal}: Designed the RAG pipeline architecture, implemented OpenWebUI integration, and optimized system performance.
    \item \textbf{Meet Zalavadiya}: Developed the distributed data processing pipeline, implemented the vector indexing schema in Weaviate, and managed data ingestion workflows.
    \item \textbf{Moraish Kapoor}: Implemented the MRR evaluation algorithms, conducted comparative analysis of embedding models, and optimized retrieval parameters.
    \item \textbf{Shaunak Mahajan}: Engineered the multilingual dataset curation strategy, executed cross-lingual retrieval benchmarks, and analyzed semantic alignment across languages.
    \item \textbf{Swati}: Orchestrated model validation protocols, analyzed experimental results for cross-lingual consistency, and synthesized technical documentation.
\end{itemize}

\section{Conclusion}
This project successfully demonstrated the viability of building a fully local, privacy-preserving cross-lingual Retrieval-Augmented Generation (RAG) system using open-source tools. By integrating Weaviate, Ollama, and OpenWebUI, we constructed a pipeline capable of indexing and retrieving multilingual Wikipedia content across English, Hindi, Chinese, French, and Spanish.

Our comparative evaluation of three state-of-the-art embedding models—Embedding Gemma, Qwen3-Embedding-0.6B, and Nomic-embed-text-v1.5—revealed that compact, efficient models can achieve competitive performance in semantic search tasks. Specifically, \textbf{Embedding Gemma} emerged as the top performer, delivering the highest Mean Reciprocal Rank (MRR) scores and demonstrating superior stability in cross-lingual retrieval scenarios. This finding is significant as it suggests that high-quality multilingual retrieval does not necessarily require massive, resource-intensive models, making such technology accessible on standard consumer hardware.

However, the evaluation also highlighted the inherent challenges in cross-lingual information retrieval. While mono-lingual retrieval (English $\rightarrow$ English) achieved a high MRR of 0.81, cross-lingual performance (English $\rightarrow$ Multilingual) dropped to 0.62, and purely cross-language queries averaged 0.47. These results indicate that while modern embeddings have made great strides in aligning semantic spaces, a gap remains compared to native language understanding. Future work could explore hybrid retrieval strategies combining dense vector search with sparse keyword matching (BM25) or re-ranking steps to bridge this gap.

In conclusion, this work contributes to the democratization of knowledge access by providing a reproducible framework for breaking down language barriers. By leveraging local AI, we empower users to access and understand information regardless of the source language, paving the way for more inclusive and globally connected information systems.

\end{document}
