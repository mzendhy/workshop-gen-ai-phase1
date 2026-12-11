import os
import sys
from pathlib import Path
from openai import OpenAI
from dotenv import load_dotenv

# Tambahkan path parent agar bisa import modul dari poin 15.2 - 15.6
sys.path.append(str(Path(__file__).resolve().parent.parent))

from poin_15_2_chunking_strategies.fixed_size_chunking import Chunk, fixed_char_chunk
from poin_15_2_chunking_strategies.recursive_character_splitting import recursive_split
from poin_15_2_chunking_strategies.sentence_aware_chunking import sentence_chunk
from poin_15_3_embedding_and_indexing_pipeline.indexing_pipeline import RAGIndexer
from poin_15_4_the_retrieval_pipeline.retrieval_pipeline import RAGRetriever
from poin_15_5_context_injection_and_prompt_construction.prompt_builder import RAGPromptBuilder
from poin_15_6_reranking.reranking import retrieve_and_rerank

load_dotenv()

# Gunakan client OpenRouter sebagaimana pada Phase 3
openrouter_client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=os.environ["OPENROUTER_API_KEY"],
)


class RAGPipeline:
    """
    Complete RAG pipeline: index -> retrieve -> rerank -> generate.
    """

    def __init__(
        self,
        indexer: RAGIndexer,
        retriever: RAGRetriever,
        use_reranking: bool = False,
        first_pass_k: int = 10,
        final_k: int = 3,
    ):
        self.indexer = indexer
        self.retriever = retriever
        self.prompt_builder = RAGPromptBuilder()
        self.use_reranking = use_reranking
        self.first_pass_k = first_pass_k
        self.final_k = final_k

    def add_documents(
        self,
        texts: list[str],
        doc_ids: list[str],
        strategy: str = "recursive",
        **chunk_kwargs,
    ) -> None:
        """Chunk, embed, and index a list of documents."""
        all_chunks: list[Chunk] = []
        for text, doc_id in zip(texts, doc_ids):
            if strategy == "fixed":
                chunks = fixed_char_chunk(text, doc_id, **chunk_kwargs)
            elif strategy == "sentence":
                chunks = sentence_chunk(text, doc_id, **chunk_kwargs)
            else:
                chunks = recursive_split(text, doc_id, **chunk_kwargs)
            all_chunks.extend(chunks)

        self.indexer.index_chunks(all_chunks)

    def query(
        self,
        question: str,
        metadata_filter: dict | None = None,
        model: str = "openai/gpt-4o-mini",  # atau "meta-llama/llama-3.1-70b-instruct"
    ) -> dict:
        """Full RAG query: retrieve -> (rerank) -> generate -> return."""
        # 1. Retrieve
        if self.use_reranking:
            chunks = retrieve_and_rerank(
                question,
                self.retriever,
                first_pass_k=self.first_pass_k,
                final_k=self.final_k,
            )
        else:
            chunks = self.retriever.retrieve(
                question,
                k=self.final_k,
                metadata_filter=metadata_filter,
            )

        # 2. Build prompt
        system, user = self.prompt_builder.build(question, chunks)

        # 3. Generate via OpenRouter
        response = openrouter_client.chat.completions.create(
            model=model,
            max_tokens=1024,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        )
        answer = response.choices[0].message.content

        return {
            "question": question,
            "answer": answer,
            "sources": [{"doc_id": c.doc_id, "score": c.score} for c in chunks],
            "chunks_used": len(chunks),
        }


# Contoh blok eksekusi untuk menguji pipeline
if __name__ == "__main__":
    indexer = RAGIndexer(collection_name="demo_rag_15_7", persist_dir="./chroma_rag_db")
    retriever = RAGRetriever(indexer._collection)
    rag = RAGPipeline(indexer=indexer, retriever=retriever, use_reranking=False)

    docs = [
        "Retrieval-Augmented Generation (RAG) menggabungkan pencarian dokumen eksternal dengan kemampuan generasi LLM.",
        "ChromaDB menyimpan vector embedding secara lokal sehingga dokumen tidak perlu di-embed ulang setiap kali skrip dijalankan.",
    ]
    rag.add_documents(texts=docs, doc_ids=["doc_rag", "doc_chroma"], chunk_size=200, overlap=20)

    hasil = rag.query("Apa fungsi ChromaDB dalam RAG?", model="openai/gpt-4o-mini")
    print("Pertanyaan:", hasil["question"])
    print("Jawaban:", hasil["answer"])
    print("Sumber:", hasil["sources"])
