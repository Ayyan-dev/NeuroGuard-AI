"""
NEUROGUARD AI - PINECONE MEDICAL KNOWLEDGE INDEX BUILDER
========================================================

Purpose
-------
Load the existing curated NeuroGuard medical-literature knowledge base,
reuse the existing NeuroGuard chunking logic, generate local semantic
embeddings using Sentence Transformers, and upload them to Pinecone.
"""

from pathlib import Path
import os
import sys

from dotenv import load_dotenv
from pinecone import Pinecone
from sentence_transformers import SentenceTransformer


# =============================================================================
# PROJECT PATH
# =============================================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


# =============================================================================
# IMPORT EXISTING NEUROGUARD RAG FUNCTIONS
# =============================================================================

from scripts.agents.medical_rag_agent import (
    load_documents,
    build_chunks,
)


# =============================================================================
# CONFIGURATION
# =============================================================================

load_dotenv(PROJECT_ROOT / ".env")

PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")
PINECONE_INDEX_NAME = os.getenv(
    "PINECONE_INDEX_NAME",
    "neuroguard-medical-rag",
)

EMBEDDING_MODEL_NAME = (
    "sentence-transformers/all-MiniLM-L6-v2"
)

NAMESPACE = "medical-literature"

BATCH_SIZE = 50


# =============================================================================
# VALIDATION
# =============================================================================

if not PINECONE_API_KEY:
    raise RuntimeError(
        "PINECONE_API_KEY was not found in the .env file."
    )


# =============================================================================
# MAIN
# =============================================================================

def main():

    print()
    print("=" * 100)
    print("NEUROGUARD AI - BUILD PINECONE MEDICAL INDEX")
    print("=" * 100)

    print()
    print("Index:", PINECONE_INDEX_NAME)
    print("Namespace:", NAMESPACE)
    print("Embedding model:", EMBEDDING_MODEL_NAME)

    # -------------------------------------------------------------------------
    # Load existing NeuroGuard knowledge base
    # -------------------------------------------------------------------------

    print()
    print("Loading NeuroGuard medical knowledge base...")

    documents = load_documents()

    print("Documents loaded:", len(documents))

    if not documents:
        raise RuntimeError(
            "No medical-literature documents were found."
        )

    # -------------------------------------------------------------------------
    # Build chunks using existing NeuroGuard logic
    # -------------------------------------------------------------------------

    chunks = build_chunks(documents)

    print("Chunks generated:", len(chunks))

    if not chunks:
        raise RuntimeError(
            "No chunks were generated from the knowledge base."
        )

    # -------------------------------------------------------------------------
    # Load embedding model
    # -------------------------------------------------------------------------

    print()
    print("Loading embedding model...")

    model = SentenceTransformer(
        EMBEDDING_MODEL_NAME
    )

    print("Embedding model loaded.")

    # -------------------------------------------------------------------------
    # Generate embeddings
    # -------------------------------------------------------------------------

    texts = [
        chunk["text"]
        for chunk in chunks
    ]

    print()
    print("Generating embeddings...")

    embeddings = model.encode(
        texts,
        batch_size=32,
        show_progress_bar=True,
        normalize_embeddings=True,
    )

    print(
        "Embedding shape:",
        embeddings.shape,
    )

    if embeddings.shape[1] != 384:
        raise RuntimeError(
            f"Expected embedding dimension 384, "
            f"but received {embeddings.shape[1]}."
        )

    # -------------------------------------------------------------------------
    # Connect to Pinecone
    # -------------------------------------------------------------------------

    print()
    print("Connecting to Pinecone...")

    pc = Pinecone(
        api_key=PINECONE_API_KEY
    )

    if not pc.has_index(
        PINECONE_INDEX_NAME
    ):
        raise RuntimeError(
            f"Pinecone index '{PINECONE_INDEX_NAME}' does not exist."
        )

    index = pc.Index(
        PINECONE_INDEX_NAME
    )

    print("Connected to Pinecone.")

    # -------------------------------------------------------------------------
    # Build vector records
    # -------------------------------------------------------------------------

    vectors = []

    for chunk, embedding in zip(
        chunks,
        embeddings,
    ):

        metadata = {
            "title":
                str(
                    chunk.get(
                        "title",
                        "",
                    )
                    or ""
                ),

            "source_file":
                str(
                    chunk.get(
                        "source_file",
                        "",
                    )
                    or ""
                ),

            "source_type":
                str(
                    chunk.get(
                        "source_type",
                        "",
                    )
                    or ""
                ),

            "chunk_number":
                int(
                    chunk.get(
                        "chunk_number",
                        0,
                    )
                    or 0
                ),

            "text":
                str(
                    chunk.get(
                        "text",
                        "",
                    )
                    or ""
                ),
        }

        if chunk.get("year") is not None:
            metadata["year"] = int(
                chunk["year"]
            )

        if chunk.get("doi"):
            metadata["doi"] = str(
                chunk["doi"]
            )

        if chunk.get("url"):
            metadata["url"] = str(
                chunk["url"]
            )

        if chunk.get("authors"):

            if isinstance(
                chunk["authors"],
                list,
            ):

                metadata["authors"] = [
                    str(author)
                    for author
                    in chunk["authors"]
                ]

            else:

                metadata["authors"] = str(
                    chunk["authors"]
                )

        vectors.append(
            {
                "id":
                    chunk[
                        "chunk_id"
                    ],

                "values":
                    embedding.tolist(),

                "metadata":
                    metadata,
            }
        )

    # -------------------------------------------------------------------------
    # Upsert into Pinecone
    # -------------------------------------------------------------------------

    print()
    print(
        "Uploading vectors to Pinecone..."
    )

    uploaded = 0

    for start in range(
        0,
        len(vectors),
        BATCH_SIZE,
    ):

        batch = vectors[
            start:
            start + BATCH_SIZE
        ]

        index.upsert(
            vectors=batch,
            namespace=NAMESPACE,
        )

        uploaded += len(batch)

        print(
            f"Uploaded {uploaded}/{len(vectors)} vectors"
        )

    # -------------------------------------------------------------------------
    # Verify index
    # -------------------------------------------------------------------------

    print()
    print(
        "Checking Pinecone index statistics..."
    )

    stats = index.describe_index_stats()

    print()
    print("=" * 100)
    print("PINECONE INDEX BUILD COMPLETE")
    print("=" * 100)

    print()
    print("Documents:", len(documents))
    print("Chunks:", len(chunks))
    print("Vectors uploaded:", uploaded)

    print()
    print("Index statistics:")
    print(stats)

    print()
    print(
        "NeuroGuard medical literature is now stored "
        "in Pinecone."
    )


if __name__ == "__main__":
    main()