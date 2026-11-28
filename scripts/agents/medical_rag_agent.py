"""
medical_rag_agent.py

NEUROGUARD AI - MEDICAL LITERATURE RAG AGENT
============================================

Purpose
-------
Retrieve relevant evidence from a local medical-literature
knowledge base for NeuroGuard AI.

This agent provides the retrieval component of a RAG pipeline.

It:
1. Loads local medical literature documents
2. Splits documents into text chunks
3. Builds a TF-IDF vector representation
4. Retrieves chunks relevant to a query
5. Returns source metadata and evidence passages
6. Generates an evidence-oriented summary WITHOUT inventing facts

IMPORTANT
---------
This first implementation is deliberately local and reproducible.

No cloud vector database is required.
No paid API is required.
No LLM is required for retrieval.

The system only reports evidence actually present in the indexed
knowledge-base documents.

Supported source formats
------------------------
.txt
.md
.json

Knowledge base folder
---------------------
data/knowledge_base/medical_literature/

Example:
data/
└── knowledge_base/
    └── medical_literature/
        ├── hippocampal_atrophy.txt
        ├── apoe_alzheimer.txt
        └── explainable_ai.md

Research prototype only.
"""

from pathlib import Path
import hashlib
import json
import os
import re
import sys

from dotenv import load_dotenv
from pinecone import Pinecone
from sentence_transformers import SentenceTransformer


# =============================================================================
# PATHS
# =============================================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]


KNOWLEDGE_BASE_DIR = (
    PROJECT_ROOT
    / "data"
    / "knowledge_base"
    / "medical_literature"
)


OUTPUT_DIR = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "neuroguard_agents"
    / "medical_rag_agent"
)


REPORT_DIR = (
    OUTPUT_DIR
    / "reports"
)


INDEX_DIR = (
    OUTPUT_DIR
    / "index"
)


KNOWLEDGE_BASE_DIR.mkdir(
    parents=True,
    exist_ok=True,
)


REPORT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)


INDEX_DIR.mkdir(
    parents=True,
    exist_ok=True,
)


# =============================================================================
# CONFIGURATION
# =============================================================================

CHUNK_SIZE_WORDS = 180

CHUNK_OVERLAP_WORDS = 40

DEFAULT_TOP_K = 5

MIN_SIMILARITY = 0.20

load_dotenv(PROJECT_ROOT / ".env")

PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")
PINECONE_INDEX_NAME = os.getenv("PINECONE_INDEX_NAME", "neuroguard-medical-rag")
PINECONE_NAMESPACE = "medical-literature"
EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

_EMBEDDING_MODEL = None
_PINECONE_CLIENT = None
_PINECONE_INDEX = None


def get_embedding_model():
    global _EMBEDDING_MODEL
    if _EMBEDDING_MODEL is None:
        _EMBEDDING_MODEL = SentenceTransformer(EMBEDDING_MODEL_NAME)
    return _EMBEDDING_MODEL


def get_pinecone_index():
    global _PINECONE_CLIENT, _PINECONE_INDEX
    if _PINECONE_INDEX is not None:
        return _PINECONE_INDEX
    if not PINECONE_API_KEY:
        raise RuntimeError("PINECONE_API_KEY was not found in the project .env file.")
    _PINECONE_CLIENT = Pinecone(api_key=PINECONE_API_KEY)
    if not _PINECONE_CLIENT.has_index(PINECONE_INDEX_NAME):
        raise RuntimeError(f"Pinecone index '{PINECONE_INDEX_NAME}' does not exist.")
    _PINECONE_INDEX = _PINECONE_CLIENT.Index(PINECONE_INDEX_NAME)
    return _PINECONE_INDEX


# =============================================================================
# HELPERS
# =============================================================================

def heading(text):

    print()
    print("=" * 110)
    print(text)
    print("=" * 110)


def normalize_text(text):

    if text is None:
        return ""

    text = str(text)

    text = text.replace(
        "\r\n",
        "\n",
    )

    text = text.replace(
        "\r",
        "\n",
    )

    text = re.sub(
        r"[ \t]+",
        " ",
        text,
    )

    text = re.sub(
        r"\n{3,}",
        "\n\n",
        text,
    )

    return text.strip()


def clean_for_vectorization(text):

    text = normalize_text(
        text
    ).lower()

    text = re.sub(
        r"\s+",
        " ",
        text,
    )

    return text.strip()


def make_chunk_id(
    source_name,
    chunk_number,
    text,
):

    raw = (
        f"{source_name}|"
        f"{chunk_number}|"
        f"{text}"
    )

    digest = hashlib.sha1(
        raw.encode(
            "utf-8"
        )
    ).hexdigest()[
        :12
    ]

    return (
        f"{source_name}__"
        f"{chunk_number:04d}__"
        f"{digest}"
    )


# =============================================================================
# DOCUMENT READERS
# =============================================================================

def read_text_document(path):

    return {
        "title":
            path.stem,

        "source_file":
            path.name,

        "source_path":
            str(
                path
            ),

        "source_type":
            path.suffix.lower().replace(
                ".",
                "",
            ),

        "authors":
            None,

        "year":
            None,

        "doi":
            None,

        "url":
            None,

        "text":
            normalize_text(
                path.read_text(
                    encoding="utf-8",
                    errors="ignore",
                )
            ),
    }


def read_json_document(path):

    try:

        data = json.loads(
            path.read_text(
                encoding="utf-8"
            )
        )

    except Exception as exc:

        print(
            f"WARNING: Could not read {path.name}: {exc}"
        )

        return None


    # -------------------------------------------------------------------------
    # Structured knowledge document
    # -------------------------------------------------------------------------

    if isinstance(
        data,
        dict,
    ):

        text = (
            data.get(
                "text"
            )
            or
            data.get(
                "content"
            )
            or
            data.get(
                "abstract"
            )
            or
            data.get(
                "summary"
            )
            or
            ""
        )


        return {
            "title":
                data.get(
                    "title",
                    path.stem,
                ),

            "source_file":
                path.name,

            "source_path":
                str(
                    path
                ),

            "source_type":
                data.get(
                    "source_type",
                    "json",
                ),

            "authors":
                data.get(
                    "authors"
                ),

            "year":
                data.get(
                    "year"
                ),

            "doi":
                data.get(
                    "doi"
                ),

            "url":
                data.get(
                    "url"
                ),

            "text":
                normalize_text(
                    text
                ),
        }


    return None


def load_documents():

    documents = []


    supported_files = []

    for extension in [
        "*.txt",
        "*.md",
        "*.json",
    ]:

        supported_files.extend(
            KNOWLEDGE_BASE_DIR.glob(
                extension
            )
        )


    supported_files = sorted(
        supported_files
    )


    for path in supported_files:

        suffix = path.suffix.lower()


        if suffix in {
            ".txt",
            ".md",
        }:

            document = read_text_document(
                path
            )

        elif suffix == ".json":

            document = read_json_document(
                path
            )

        else:

            continue


        if (
            document
            and
            document[
                "text"
            ]
        ):

            documents.append(
                document
            )


    return documents


# =============================================================================
# CHUNKING
# =============================================================================

def chunk_document(
    document,
):

    text = document[
        "text"
    ]


    words = text.split()


    if not words:

        return []


    chunks = []


    start = 0

    chunk_number = 1


    while start < len(
        words
    ):

        end = min(
            start
            +
            CHUNK_SIZE_WORDS,
            len(
                words
            ),
        )


        chunk_words = words[
            start:end
        ]


        chunk_text = " ".join(
            chunk_words
        ).strip()


        if chunk_text:

            chunk_id = make_chunk_id(
                document[
                    "source_file"
                ],
                chunk_number,
                chunk_text,
            )


            chunks.append(
                {
                    "chunk_id":
                        chunk_id,

                    "chunk_number":
                        chunk_number,

                    "title":
                        document[
                            "title"
                        ],

                    "source_file":
                        document[
                            "source_file"
                        ],

                    "source_path":
                        document[
                            "source_path"
                        ],

                    "source_type":
                        document[
                            "source_type"
                        ],

                    "authors":
                        document[
                            "authors"
                        ],

                    "year":
                        document[
                            "year"
                        ],

                    "doi":
                        document[
                            "doi"
                        ],

                    "url":
                        document[
                            "url"
                        ],

                    "text":
                        chunk_text,
                }
            )


        if end >= len(
            words
        ):

            break


        next_start = (
            end
            -
            CHUNK_OVERLAP_WORDS
        )


        if next_start <= start:

            next_start = end


        start = next_start

        chunk_number += 1


    return chunks


def build_chunks(
    documents,
):

    chunks = []


    for document in documents:

        chunks.extend(
            chunk_document(
                document
            )
        )


    return chunks


# =============================================================================
# PINECONE RETRIEVAL
# =============================================================================

def retrieve_evidence(
    query,
    top_k=DEFAULT_TOP_K,
):

    documents = load_documents()

    if not documents:
        return {
            "status": "EMPTY_KNOWLEDGE_BASE",
            "query": query,
            "documents": 0,
            "chunks": 0,
            "results": [],
            "message": (
                "No medical-literature documents were found "
                "in the local NeuroGuard knowledge base."
            ),
        }

    chunks = build_chunks(documents)

    if not chunks:
        return {
            "status": "NO_CHUNKS",
            "query": query,
            "documents": len(documents),
            "chunks": 0,
            "results": [],
            "message": (
                "Knowledge-base documents were found, "
                "but no usable text chunks could be generated."
            ),
        }

    query_clean = clean_for_vectorization(query)

    if not query_clean:
        return {
            "status": "EMPTY_QUERY",
            "query": query,
            "documents": len(documents),
            "chunks": len(chunks),
            "results": [],
            "message": "The retrieval query is empty.",
        }

    try:
        model = get_embedding_model()
        query_vector = model.encode(
            query_clean,
            normalize_embeddings=True,
        ).tolist()

        index = get_pinecone_index()
        response = index.query(
            vector=query_vector,
            top_k=top_k,
            namespace=PINECONE_NAMESPACE,
            include_metadata=True,
        )
    except Exception as exc:
        return {
            "status": "RAG_ERROR",
            "query": query,
            "documents": len(documents),
            "chunks": len(chunks),
            "results": [],
            "message": f"Pinecone retrieval failed: {exc}",
        }

    results = []

    for match in response.matches:
        similarity = float(match.score)
        if similarity < MIN_SIMILARITY:
            continue

        metadata = match.metadata or {}
        results.append({
            "rank": len(results) + 1,
            "similarity": similarity,
            "chunk_id": str(match.id),
            "title": metadata.get("title", "Unknown title"),
            "source_file": metadata.get("source_file", "Unknown source"),
            "source_type": metadata.get("source_type"),
            "authors": metadata.get("authors"),
            "year": metadata.get("year"),
            "doi": metadata.get("doi"),
            "url": metadata.get("url"),
            "chunk_number": metadata.get("chunk_number"),
            "evidence_text": metadata.get("text", ""),
        })

    return {
        "status": "OK" if results else "NO_RELEVANT_EVIDENCE",
        "query": query,
        "documents": len(documents),
        "chunks": len(chunks),
        "results": results,
        "message": (
            f"Retrieved {len(results)} relevant medical-literature chunk(s) from Pinecone."
            if results
            else "No sufficiently relevant evidence was found."
        ),
    }


# =============================================================================
# CITATION FORMAT
# =============================================================================

def build_citation(
    result,
):

    parts = []


    if result.get(
        "authors"
    ):

        if isinstance(
            result[
                "authors"
            ],
            list,
        ):

            parts.append(
                ", ".join(
                    str(
                        item
                    )
                    for item in result[
                        "authors"
                    ]
                )
            )

        else:

            parts.append(
                str(
                    result[
                        "authors"
                    ]
                )
            )


    if result.get(
        "year"
    ):

        parts.append(
            f"({result['year']})"
        )


    if result.get(
        "title"
    ):

        parts.append(
            str(
                result[
                    "title"
                ]
            )
        )


    if result.get(
        "doi"
    ):

        parts.append(
            f"DOI: {result['doi']}"
        )


    elif result.get(
        "url"
    ):

        parts.append(
            str(
                result[
                    "url"
                ]
            )
        )


    if not parts:

        return result.get(
            "source_file",
            "Unknown source",
        )


    return " ".join(
        parts
    )


# =============================================================================
# EVIDENCE SUMMARY
# =============================================================================

def create_evidence_summary(
    retrieval,
):

    results = retrieval[
        "results"
    ]


    if not results:

        return (
            "The Medical Literature Agent did not find "
            "sufficiently relevant supporting evidence in "
            "the current local knowledge base."
        )


    top_sources = []


    seen = set()


    for result in results:

        source = result[
            "source_file"
        ]


        if source not in seen:

            seen.add(
                source
            )

            top_sources.append(
                result[
                    "title"
                ]
            )


    summary = (
        f"The Medical Literature Agent retrieved "
        f"{len(results)} relevant evidence passage(s) "
        f"from {len(top_sources)} source(s). "
        "The evidence should be interpreted as supporting "
        "research context rather than as an independent "
        "diagnostic decision."
    )


    return summary


# =============================================================================
# MAIN RAG AGENT
# =============================================================================

def run_medical_rag_agent(
    query,
    ptid=None,
    top_k=DEFAULT_TOP_K,
):

    retrieval = retrieve_evidence(
        query=query,
        top_k=top_k,
    )


    evidence = []


    for result in retrieval[
        "results"
    ]:

        evidence.append(
            {
                **result,

                "citation":
                    build_citation(
                        result
                    ),
            }
        )


    summary = create_evidence_summary(
        {
            **retrieval,

            "results":
                evidence,
        }
    )


    return {
        "status":
            retrieval[
                "status"
            ],

        "ptid":
            ptid,

        "query":
            query,

        "knowledge_base":
            {
                "directory":
                    str(
                        KNOWLEDGE_BASE_DIR
                    ),

                "document_count":
                    retrieval[
                        "documents"
                    ],

                "chunk_count":
                    retrieval[
                        "chunks"
                    ],

                "pinecone_index": PINECONE_INDEX_NAME,
                "pinecone_namespace": PINECONE_NAMESPACE,
                "embedding_model": EMBEDDING_MODEL_NAME,
            },

        "retrieved_evidence":
            evidence,

        "retrieval_count":
            len(
                evidence
            ),

        "summary":
            summary,

        "method":
            (
                "Semantic vector retrieval using local Sentence Transformer "
                f"embeddings ({EMBEDDING_MODEL_NAME}) and Pinecone cosine search."
            ),

        "warning":
            (
                "Retrieved literature provides supporting research "
                "context only. NeuroGuard must not use retrieved "
                "passages as a substitute for clinical judgment. "
                "The agent does not generate evidence that is absent "
                "from the indexed source documents."
            ),
    }


# =============================================================================
# SAVE REPORT
# =============================================================================

def save_rag_report(
    result,
):

    if result[
        "ptid"
    ]:

        filename = (
            f"{result['ptid']}_medical_rag_report.json"
        )

    else:

        filename = (
            "medical_rag_report.json"
        )


    path = (
        REPORT_DIR
        /
        filename
    )


    with open(
        path,
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            result,
            file,
            indent=2,
            ensure_ascii=False,
        )


    return path


# =============================================================================
# PRINT REPORT
# =============================================================================

def print_rag_report(
    result,
):

    heading(
        "NEUROGUARD MEDICAL LITERATURE RAG AGENT"
    )


    print(
        "PTID:",
        result[
            "ptid"
        ]
    )


    print(
        "Status:",
        result[
            "status"
        ]
    )


    print(
        "Query:",
        result[
            "query"
        ]
    )


    print()


    print(
        "KNOWLEDGE BASE"
    )

    print(
        "-" * 110
    )


    print(
        "Directory:",
        result[
            "knowledge_base"
        ][
            "directory"
        ]
    )


    print(
        "Documents:",
        result[
            "knowledge_base"
        ][
            "document_count"
        ]
    )


    print(
        "Chunks:",
        result[
            "knowledge_base"
        ][
            "chunk_count"
        ]
    )


    print()


    print(
        "RETRIEVED MEDICAL EVIDENCE"
    )

    print(
        "-" * 110
    )


    evidence = result[
        "retrieved_evidence"
    ]


    if not evidence:

        print(
            "No relevant evidence retrieved."
        )


    for item in evidence:

        print()


        print(
            f"[{item['rank']}] "
            f"{item['title']}"
        )


        print(
            "Similarity:",
            f"{item['similarity']:.4f}"
        )


        print(
            "Citation:",
            item[
                "citation"
            ]
        )


        print(
            "Source file:",
            item[
                "source_file"
            ]
        )


        print(
            "Chunk:",
            item[
                "chunk_number"
            ]
        )


        print()


        print(
            "Evidence:"
        )


        print(
            item[
                "evidence_text"
            ]
        )


    print()


    print(
        "SUMMARY"
    )

    print(
        "-" * 110
    )


    print(
        result[
            "summary"
        ]
    )


    print()


    print(
        "WARNING"
    )

    print(
        "-" * 110
    )


    print(
        result[
            "warning"
        ]
    )


# =============================================================================
# INDEX SUMMARY
# =============================================================================

def save_index_summary():

    documents = load_documents()

    chunks = build_chunks(
        documents
    )


    summary = {
        "knowledge_base_directory":
            str(
                KNOWLEDGE_BASE_DIR
            ),

        "documents":
            len(
                documents
            ),

        "chunks":
            len(
                chunks
            ),

        "chunk_size_words":
            CHUNK_SIZE_WORDS,

        "chunk_overlap_words":
            CHUNK_OVERLAP_WORDS,

        "sources":
            [
                {
                    "title":
                        document[
                            "title"
                        ],

                    "source_file":
                        document[
                            "source_file"
                        ],

                    "authors":
                        document[
                            "authors"
                        ],

                    "year":
                        document[
                            "year"
                        ],

                    "doi":
                        document[
                            "doi"
                        ],

                    "url":
                        document[
                            "url"
                        ],
                }
                for document
                in documents
            ],
    }


    path = (
        INDEX_DIR
        /
        "knowledge_base_summary.json"
    )


    path.write_text(
        json.dumps(
            summary,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )


    return (
        path,
        summary,
    )


# =============================================================================
# CLI
# =============================================================================

def main():

    heading(
        "NEUROGUARD AI MEDICAL LITERATURE RAG AGENT"
    )


    index_path, index_summary = save_index_summary()


    print(
        "Knowledge-base directory:"
    )


    print(
        KNOWLEDGE_BASE_DIR
    )


    print()


    print(
        "Indexed documents:",
        index_summary[
            "documents"
        ]
    )


    print(
        "Generated chunks:",
        index_summary[
            "chunks"
        ]
    )


    print()


    if index_summary[
        "documents"
    ] == 0:

        print(
            "The knowledge base is currently empty."
        )


        print()


        print(
            "Add .txt, .md or .json medical-literature "
            "documents to:"
        )


        print(
            KNOWLEDGE_BASE_DIR
        )


        print()


        print(
            "Then run this script again."
        )


        print()


        print(
            "Index summary:"
        )


        print(
            index_path
        )


        return


    ptid = None


    if len(
        sys.argv
    ) >= 2:

        ptid = sys.argv[
            1
        ]


    print(
        "Enter a medical evidence query."
    )


    print()


    query = input(
        "Query: "
    )


    result = run_medical_rag_agent(
        query=query,
        ptid=ptid,
    )


    print_rag_report(
        result
    )


    output_path = save_rag_report(
        result
    )


    heading(
        "REPORT SAVED"
    )


    print(
        output_path
    )


    print()


    print(
        "Medical Literature RAG Agent complete."
    )


# =============================================================================
# RUN
# =============================================================================

if __name__ == "__main__":

    main()