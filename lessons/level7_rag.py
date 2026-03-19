"""
=============================================================
Level 7: RAG - Retrieval-Augmented Generation
=============================================================

RAG = Retrieval-Augmented Generation

Core idea:
  Search relevant docs from knowledge base first,
  then let LLM answer based on those docs.

RAG Pipeline:
  User Question -> Embedding -> Vector Search -> Build Prompt -> LLM Answer

Level 6 vs Level 7:
  Level 6: search -> list results (string concat)
  Level 7: search -> feed results to LLM -> LLM generates natural answer

Tech stack:
  - Embedding: sentence-transformers (all-MiniLM-L6-v2, local, free)
  - Vector DB: LanceDB
  - LLM: OpenAI-compatible API (DeepSeek / Qwen / OpenAI)
  - Orchestration: LangGraph Graph API
"""

import os
import operator
import shutil
from typing import TypedDict, Annotated, Literal
from dotenv import load_dotenv
from langgraph.graph import StateGraph, START, END
import lancedb
import numpy as np

load_dotenv(os.path.join(os.path.dirname(__file__), "..", ".env"))


# ================================================================
# Part A: Embedding Model
# ================================================================
from sentence_transformers import SentenceTransformer

print("[init] Loading Embedding model (first run downloads ~80MB)...")
embed_model = SentenceTransformer("all-MiniLM-L6-v2", device="cpu")
VECTOR_DIM = embed_model.get_sentence_embedding_dimension()
print(f"[init] Embedding model ready! dim={VECTOR_DIM}")


def embed_text(text: str) -> list[float]:
    return embed_model.encode(text).tolist()


# ================================================================
# Part B: LLM Client
# ================================================================
from openai import OpenAI

llm_client = OpenAI(
    api_key=os.getenv("OPENAI_API_KEY", "sk-placeholder"),
    base_url=os.getenv("OPENAI_BASE_URL", "https://api.deepseek.com/v1"),
)
LLM_MODEL = os.getenv("OPENAI_MODEL", "deepseek-chat")


def llm_chat(prompt, system="You are a helpful knowledge base assistant. Answer in Chinese."):
    try:
        resp = llm_client.chat.completions.create(
            model=LLM_MODEL,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": prompt},
            ],
            temperature=0.3,
            max_tokens=1024,
        )
        return resp.choices[0].message.content.strip()
    except Exception as e:
        return f"[LLM error: {e}]"


# ================================================================
# Part C: LanceDB Operations
# ================================================================
DB_PATH = os.path.join(os.path.dirname(__file__), "..", "rag_lancedb")
TABLE_NAME = "rag_knowledge"


def get_db_table():
    db = lancedb.connect(DB_PATH)
    try:
        return db.open_table(TABLE_NAME)
    except Exception:
        return None


def ensure_db_table(initial_data=None):
    existing = get_db_table()
    if existing is not None:
        return existing
    db = lancedb.connect(DB_PATH)
    if initial_data:
        return db.create_table(TABLE_NAME, initial_data)
    import pyarrow as pa
    schema = pa.schema([
        pa.field("vector", pa.list_(pa.float32(), list_size=VECTOR_DIM)),
        pa.field("doc_id", pa.string()),
        pa.field("title", pa.string()),
        pa.field("content", pa.string()),
        pa.field("category", pa.string()),
    ])
    return db.create_table(TABLE_NAME, schema=schema)


# ================================================================
# Part D: LangGraph State
# ================================================================
class RAGState(TypedDict):
    action: str
    query: str
    title: str
    category: str
    doc_id: str
    search_results: list[dict]
    llm_answer: str
    response: str
    logs: Annotated[list[str], operator.add]


# ================================================================
# Part E: Graph Nodes
# ================================================================
def router_node(state: RAGState) -> dict:
    action = state.get("action", "ask")
    print(f"  [router] action={action}")
    return {"action": action, "logs": [f"router: {action}"]}


def route_by_action(state: RAGState) -> Literal["ask", "add"]:
    return state.get("action", "ask")


def ingest_node(state: RAGState) -> dict:
    """Ingest: text -> embedding -> LanceDB"""
    content = state["query"]
    title = state.get("title", "untitled")
    category = state.get("category", "general")
    doc_id = state.get("doc_id") or f"doc_{abs(hash(content)) % 100000000:08d}"
    vector = embed_text(content)
    record = {
        "vector": vector, "doc_id": doc_id,
        "title": title, "content": content, "category": category,
    }
    table = get_db_table()
    if table is None:
        ensure_db_table([record])
    else:
        table.add([record])
    count = get_db_table().count_rows()
    print(f"  [ingest] '{title}' (ID: {doc_id}), total: {count}")
    return {
        "response": f"Ingested: {title} | ID: {doc_id} | total: {count}",
        "logs": [f"ingest: {title}"],
    }


def retrieve_node(state: RAGState) -> dict:
    """RAG Step 1: Embed question -> search LanceDB"""
    query = state["query"]
    table = get_db_table()
    if table is None:
        print("  [retrieve] KB empty")
        return {"search_results": [], "logs": ["retrieve: empty"]}
    query_vector = embed_text(query)
    results_df = table.search(query_vector).limit(3).to_pandas()
    search_results = []
    for _, row in results_df.iterrows():
        search_results.append({
            "title": row["title"], "content": row["content"],
            "category": row["category"], "distance": float(row["_distance"]),
        })
    print(f"  [retrieve] query='{query}', found {len(search_results)} docs")
    return {
        "search_results": search_results,
        "logs": [f"retrieve: {len(search_results)} docs"],
    }


def generate_node(state: RAGState) -> dict:
    """
    RAG Step 2: Augmented Generation
    Build context from retrieved docs + user question -> LLM answer.
    THIS IS THE CORE OF RAG.
    """
    results = state.get("search_results", [])
    query = state["query"]
    if not results:
        return {
            "llm_answer": f"No relevant docs for: {query}",
            "logs": ["generate: no results"],
        }

    # Build context from retrieved docs
    context_parts = []
    for i, r in enumerate(results, 1):
        context_parts.append(f"[Doc {i}] {r['title']}\n{r['content']}")
    context = "\n\n".join(context_parts)

    # Build the RAG prompt
    prompt = (
        "Please answer based on the reference materials below.\n"
        "Rules:\n"
        "1. Only use info from the materials, do not fabricate\n"
        "2. If no relevant info, say so honestly\n"
        "3. Be concise, accurate and structured\n"
        "4. Answer in Chinese\n\n"
        f"===== Reference Materials =====\n{context}\n\n"
        f"===== User Question =====\n{query}\n\n"
        "Answer:"
    )

    print(f"  [generate] calling LLM ({LLM_MODEL})...")
    answer = llm_chat(prompt)
    print(f"  [generate] LLM done")
    return {"llm_answer": answer, "logs": ["generate: LLM done"]}


def format_output_node(state: RAGState) -> dict:
    action = state.get("action", "ask")
    if action == "ask":
        results = state.get("search_results", [])
        llm_answer = state.get("llm_answer", "No answer")
        lines = [
            "-" * 50,
            f"  Question: {state['query']}",
            "-" * 50,
            f"\n{llm_answer}\n",
        ]
        if results:
            lines.append("-" * 20 + " Sources " + "-" * 21)
            for i, r in enumerate(results, 1):
                sim = 100 * np.exp(-r["distance"] * 3 / VECTOR_DIM)
                lines.append(
                    f"  [{i}] {r['title']} (sim: {sim:.0f}%) [{r['category']}]"
                )
        response = "\n".join(lines)
    else:
        response = state.get("response", "done")
    return {"response": response, "logs": ["format done"]}


# ================================================================
# Part F: Build LangGraph Workflow
# ================================================================
# START -> router -> ask -> retrieve -> generate -> format -> END
#                 -> add -> ingest -> format -> END

graph = StateGraph(RAGState)
graph.add_node("router", router_node)
graph.add_node("ingest", ingest_node)
graph.add_node("retrieve", retrieve_node)
graph.add_node("generate", generate_node)
graph.add_node("format", format_output_node)

graph.add_edge(START, "router")
graph.add_conditional_edges("router", route_by_action, {
    "ask": "retrieve",
    "add": "ingest",
})
graph.add_edge("retrieve", "generate")
graph.add_edge("generate", "format")
graph.add_edge("ingest", "format")
graph.add_edge("format", END)

app = graph.compile()


# ================================================================
# Part G: Demo
# ================================================================
def run_action(description, **kwargs):
    print(f"\n{'=' * 60}")
    print(f"  {description}")
    print(f"{'=' * 60}")
    state = {"logs": [], **kwargs}
    result = app.invoke(state)
    print(f"\n{result['response']}")
    print(f"\n  Pipeline: {' -> '.join(result['logs'])}")
    return result


if __name__ == "__main__":
    shutil.rmtree(DB_PATH, ignore_errors=True)

    print("\n" + "=" * 60)
    print("  Level 7: RAG Tutorial")
    print("=" * 60)

    # Phase 1: Build Knowledge Base
    print("\n>> Phase 1: Ingest documents (Embedding + LanceDB)\n")

    knowledge = [
        ("Python basics",
         "Python uses indentation for code blocks. Supports dynamic typing. "
         "Common types: int, float, str, list, dict, tuple, set. "
         "Use def to define functions with default params, *args and **kwargs.",
         "programming"),
        ("Python decorators",
         "Decorators are advanced Python feature. A decorator takes a function "
         "and returns a new function. Use @decorator syntax. "
         "Common uses: logging, auth, caching, timing. "
         "functools.wraps preserves decorated function metadata.",
         "programming"),
        ("Machine Learning basics",
         "ML is a subfield of AI that trains models on data for prediction. "
         "Three categories: supervised (classification/regression), "
         "unsupervised (clustering/dim reduction), reinforcement learning. "
         "Algorithms: linear regression, decision trees, random forests, SVM.",
         "AI"),
        ("Deep Learning frameworks",
         "PyTorch and TensorFlow are most popular DL frameworks. "
         "PyTorch: dynamic computation graphs, intuitive, great for research. "
         "TensorFlow: strong production deployment (TF Serving, TF Lite). "
         "PyTorch dominates academia, TensorFlow widely used in production.",
         "AI"),
        ("Vector database principles",
         "Vector DBs store and retrieve high-dimensional vectors. "
         "Core: Approximate Nearest Neighbor search (ANN). "
         "Index algorithms: IVF, HNSW, PQ. "
         "Distance metrics: L2, cosine similarity, inner product. "
         "Examples: LanceDB, Milvus, Pinecone, Weaviate.",
         "database"),
        ("RAG explained",
         "RAG (Retrieval-Augmented Generation) enhances LLM with external knowledge. "
         "Pipeline: question -> embedding -> vector search -> build prompt -> LLM answer. "
         "Benefits: reduces hallucination, supports private knowledge, traceable. "
         "Optimizations: chunking, retrieval quality, prompt engineering, reranking.",
         "AI"),
        ("Docker containerization",
         "Docker packages apps into containers for env consistency. "
         "Concepts: Image, Container, Dockerfile. "
         "docker-compose for multi-container apps. "
         "Commands: docker build, run, ps, logs, exec.",
         "devops"),
        ("Git version control",
         "Git is distributed VCS. Concepts: working dir, staging, local/remote repo. "
         "Operations: git add, commit, push, pull. "
         "Branching: main/develop/feature. Merge vs rebase.",
         "tools"),
    ]

    for title, content, category in knowledge:
        run_action(
            f"Ingest: {title}",
            action="add", query=content, title=title, category=category,
        )

    # Phase 2: RAG Q&A
    print("\n\n" + ">" * 60)
    print("  Phase 2: RAG Q&A - Retrieve + LLM Generate")
    print(">" * 60)

    questions = [
        "What are Python decorators and what are they used for?",
        "What is the difference between PyTorch and TensorFlow?",
        "What is RAG and how does it work?",
        "What algorithms do vector databases use for search?",
    ]

    for q in questions:
        run_action(f"RAG Q&A: {q}", action="ask", query=q)

    # Cleanup
    shutil.rmtree(DB_PATH, ignore_errors=True)

    # Summary
    print("\n\n" + "=" * 60)
    print("  RAG Tutorial Complete!")
    print("=" * 60)
    print("")
    print("  What you learned:")
    print("  1. RAG Pipeline: Question -> Embedding -> Search -> Prompt -> LLM")
    print("  2. Embedding: sentence-transformers converts text to semantic vectors")
    print("  3. Vector DB: LanceDB stores vectors + enables semantic search")
    print("  4. Prompt Engineering: feed retrieved docs into prompt")
    print("  5. LangGraph: orchestrates RAG flow")
    print("")
    print("  Level 6 vs Level 7:")
    print("    Embedding:  MD5 fake vectors    -> Real semantic vectors")
    print("    Search:     Random results      -> Semantically relevant")
    print("    Answers:    List results         -> LLM natural language")
    print("    Experience: Search engine        -> Intelligent assistant")
    print("=" * 60)
