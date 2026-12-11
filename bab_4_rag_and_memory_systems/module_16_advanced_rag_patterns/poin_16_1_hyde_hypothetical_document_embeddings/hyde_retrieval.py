import os
import sys
from pathlib import Path
from dotenv import load_dotenv
from openai import OpenAI

BAB_4_DIR = Path(__file__).resolve().parents[2]
if str(BAB_4_DIR) not in sys.path:
    sys.path.insert(0, str(BAB_4_DIR))

from module_15_rag_fundamentals.poin_15_3_embedding_and_indexing_pipeline.indexing_pipeline import (
    embed_texts,
)
from module_15_rag_fundamentals.poin_15_4_the_retrieval_pipeline.retrieval_pipeline import (
    RAGRetriever,
    RetrievedChunk,
)


load_dotenv()

client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=os.environ["OPENROUTER_API_KEY"],
)


def generate_hypothetical_document(
    query: str,
    domain: str = "technical documentation",
) -> str:
    """
    Generate a hypothetical answer that will be embedded in place of the raw query.

    Notice how the prompt asks for a specific style ("authoritative", "reference
    documentation") rather than conversational prose. Matching the style of your
    corpus makes the hypothetical embedding land closer to real documents.
    """
    prompt = (
        f"You are writing a clear, authoritative passage for {domain}.\n"
        f"Write a short, factual paragraph (100-150 words) that directly answers "
        f"the following question, using the vocabulary and style of reference "
        f"documentation rather than conversational language.\n\n"
        f"Question: {query}\n\n"
        f"Passage:"
    )

    response = client.chat.completions.create(
        model="openai/gpt-4o-mini",
        max_tokens=250,
        temperature=0.3,
        messages=[{"role": "user", "content": prompt}],
    )
    return response.choices[0].message.content.strip()


def hyde_retrieve(
    query: str,
    retriever: RAGRetriever,
    top_k: int = 5,
    domain: str = "technical documentation",
    blend_with_query: bool = True,
) -> list[RetrievedChunk]:
    """
    Retrieve documents using Hypothetical Document Embeddings (HyDE).

    Args:
        query: The user's original question.
        retriever: An initialized RAGRetriever from Module 15.
        top_k: Number of chunks to return.
        domain: Description of the corpus style for the hypothetical document.
        blend_with_query: If True, average the hypothetical embedding with the
            raw query embedding. This provides a safety net if the LLM hallucinates
            vocabulary that drifts away from the actual corpus.
    """
    hypothetical_doc = generate_hypothetical_document(query, domain=domain)
    hyp_embedding = embed_texts([hypothetical_doc])[0]

    if blend_with_query:
        query_embedding = embed_texts([query])[0]
        # Simple element-wise average of two unit vectors, then re-normalize
        blended = [
            0.5 * h + 0.5 * q for h, q in zip(hyp_embedding, query_embedding)
        ]
        norm = sum(x * x for x in blended) ** 0.5
        search_embedding = [x / norm for x in blended]
    else:
        search_embedding = hyp_embedding

    return retriever.search_by_embedding(search_embedding, top_k=top_k)
