from functools import lru_cache
import re

from langchain_community.retrievers import BM25Retriever
from langchain_text_splitters import RecursiveCharacterTextSplitter

CHUNK_SIZE = 400
CHUNK_OVERLAP = 80
TOP_K = 5


def tokenize(text: str) -> list[str]:
    """Lowercase alphanumeric tokenizer so punctuation and case do not break BM25 matches."""
    return re.findall(r"\w+", text.lower())


@lru_cache(maxsize=16)
def _build_retriever(document: str) -> BM25Retriever:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", "? ", "! ", " ", ""],
    )
    chunks = splitter.split_text(document)
    return BM25Retriever.from_texts(chunks, k=TOP_K, preprocess_func=tokenize)


def select_passages(
    document: str,
    claim: str,
    full_doc_token_limit: int = 3000,
) -> list[str]:
    """Return passages from `document` most relevant to `claim`.

    Tradeoff:
    - When the estimated document size (len(document) / 4) is at or below
      `full_doc_token_limit`, we return the full document as a single passage.
      This eliminates retrieval recall errors on typical policy documents.
    - For longer documents, we chunk verbatim text and use cached BM25 lexical
      retrieval (top 5 chunks) to stay fast and deterministic without embeddings
      or model downloads, accepting that pure paraphrases may rank lower.
    """
    if not document.strip():
        return []

    estimated_tokens = len(document) / 4
    if estimated_tokens <= full_doc_token_limit:
        return [document]

    retriever = _build_retriever(document)
    docs = retriever.invoke(claim)
    return [doc.page_content for doc in docs]
