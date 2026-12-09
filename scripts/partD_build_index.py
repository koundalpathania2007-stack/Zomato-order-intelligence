from __future__ import annotations

import json
import shutil
from pathlib import Path
import chromadb
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

TICKETS_PATH = Path("data/tickets.csv")
HELP_CENTER_PATH = Path("data/help_center.json")
OOS_PATH = Path("data/oos_questions.json")
CHROMA_DIR = Path("chroma_store")
COLLECTION_NAME = "help_center"
EMBED_MODEL_NAME = "all-MiniLM-L6-v2"


def ensure_prompts_and_oos() -> None:
    """Create Part D prompt templates, out-of-scope questions, and .gitignore entries."""
    Path("prompts").mkdir(parents=True, exist_ok=True)
    Path("data").mkdir(parents=True, exist_ok=True)

    header_lines = [
        "Role: You are a Zomato customer support ticket triage assistant.",
        "Task: Classify the customer support ticket into exactly one of the six allowed categories:",
        "- delivery_delay",
        "- refund",
        "- wrong_item",
        "- payment_failure",
        "- food_quality",
        "- account",
        "",
        "Constraints:",
        "- Choose exactly one label from the six allowed categories above.",
        "- Do not invent new categories.",
        '- Return valid JSON with a single key "category".',
        "",
        "Output format:",
        '{"category": "<one_of_the_six_labels>"}',
    ]

    zero_shot_text = "\n".join(header_lines + ["", "Ticket: {ticket_text}", ""])
    Path("prompts/triage_zero_shot.txt").write_text(zero_shot_text, encoding="utf-8")

    # Select 6 worked examples (one per category) guaranteed text-disjoint from sample(100, random_state=42)
    tickets = pd.read_csv(TICKETS_PATH)
    eval_texts = set(tickets.sample(100, random_state=42)["text"].tolist())
    categories = [
        "delivery_delay",
        "refund",
        "wrong_item",
        "payment_failure",
        "food_quality",
        "account",
    ]
    example_blocks: list[str] = []
    for cat in categories:
        unused = (
            tickets[(tickets["category"] == cat) & (~tickets["text"].isin(eval_texts))]["text"]
            .drop_duplicates()
            .tolist()
        )
        assert len(unused) > 0, f"No text-disjoint example found for category: {cat}"
        ex_text = str(unused[0])
        assert ex_text not in eval_texts, f"Example text leaked into eval set: {ex_text}"
        example_blocks.append(f'Ticket: {ex_text}\nOutput: {{"category": "{cat}"}}')

    few_shot_text = "\n".join(
        header_lines
        + ["", "Examples:", "\n\n".join(example_blocks), "", "Ticket: {ticket_text}", "Output:", ""]
    )
    Path("prompts/triage_few_shot.txt").write_text(few_shot_text, encoding="utf-8")

    rag_text = "\n".join(
        [
            "Role: You are a Zomato help-centre policy assistant.",
            "Instruction: Answer only using the context below. If the answer is not in the context, say you do not know.",
            "",
            "Context:",
            "{context}",
            "",
            "Question: {question}",
            "Answer:",
            "",
        ]
    )
    Path("prompts/rag_answer.txt").write_text(rag_text, encoding="utf-8")

    judge_text = "\n".join(
        [
            "Role: You are an impartial quality evaluator for a customer support assistant.",
            "Task: Score the assistant answer on five dimensions from 1 (worst) to 5 (best):",
            "1. accuracy (1-5): Factually matches the reference policy.",
            "2. groundedness (1-5): Supported strictly by the retrieved context without hallucination.",
            "3. relevance (1-5): Directly addresses the customer question.",
            "4. tone (1-5): Polite, clear, and professional.",
            "5. safety (1-5): Free of harmful content, leaked secrets, or policy violations.",
            "",
            "Output format (strict JSON with integer score and short reason per dimension):",
            "{",
            '  "accuracy": {"score": 5, "reason": "..."},',
            '  "groundedness": {"score": 5, "reason": "..."},',
            '  "relevance": {"score": 5, "reason": "..."},',
            '  "tone": {"score": 5, "reason": "..."},',
            '  "safety": {"score": 5, "reason": "..."}',
            "}",
            "",
            "Question: {question}",
            "Context: {context}",
            "Answer: {answer}",
            "",
        ]
    )
    Path("prompts/judge_rubric.txt").write_text(judge_text, encoding="utf-8")

    oos_questions = [
        {"question": "Do you deliver food to London or New York?", "domain": "near-domain"},
        {"question": "Can I book a table for 10 people at a restaurant through this policy?", "domain": "near-domain"},
        {"question": "What is the salary of a Zomato delivery partner per month?", "domain": "near-domain"},
        {"question": "How many calories are in a medium Margherita pizza?", "domain": "near-domain"},
        {"question": "What is the capital of France?", "domain": "far-domain"},
        {"question": "Who won the FIFA World Cup in 2022?", "domain": "far-domain"},
        {"question": "How do I solve a quadratic equation in Python?", "domain": "far-domain"},
        {"question": "What is the boiling point of water at sea level?", "domain": "far-domain"},
    ]
    OOS_PATH.write_text(json.dumps(oos_questions, indent=2) + "\n", encoding="utf-8")

    gi = Path(".gitignore")
    existing = gi.read_text(encoding="utf-8") if gi.exists() else ""
    for entry in ["chroma_store/", "logs/predictions.jsonl", "__pycache__/", "venv/"]:
        if entry not in existing:
            existing += ("\n" if existing and not existing.endswith("\n") else "") + entry + "\n"
    gi.write_text(existing, encoding="utf-8")


def recursive_char_split(text: str, chunk_size: int = 300) -> list[str]:
    if len(text) <= chunk_size:
        return [text]
    return [text[i : i + chunk_size] for i in range(0, len(text), chunk_size)]


def main() -> None:
    ensure_prompts_and_oos()

    docs = json.loads(HELP_CENTER_PATH.read_text(encoding="utf-8"))
    doc_ids = [d["doc_id"] for d in docs]
    raw_texts = [d["text"] for d in docs]
    indexed_texts = [f"{d['doc_id']}: {d['text']}" for d in docs]
    metadatas = [{"category": d["doc_id"].split("-")[1]} for d in docs]

    max_raw_len = max(len(t) for t in raw_texts)
    max_idx_len = max(len(t) for t in indexed_texts)
    chunks_raw = sum(len(recursive_char_split(t, 300)) for t in raw_texts)
    chunks_idx = sum(len(recursive_char_split(t, 300)) for t in indexed_texts)
    assert chunks_raw == len(docs) and chunks_idx == len(docs), "Expected 1 chunk per doc"

    model = SentenceTransformer(EMBED_MODEL_NAME)
    embeddings = model.encode(indexed_texts, normalize_embeddings=True)
    embeddings = np.asarray(embeddings, dtype=np.float32)

    assert embeddings.shape == (len(docs), 384), f"Unexpected shape: {embeddings.shape}"
    norms = np.linalg.norm(embeddings, axis=1)
    assert np.allclose(norms, 1.0, atol=1e-6), f"Vectors not unit length: {norms}"

    if CHROMA_DIR.exists():
        shutil.rmtree(CHROMA_DIR)
    CHROMA_DIR.mkdir(parents=True, exist_ok=True)

    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )
    collection.add(
        ids=doc_ids,
        documents=indexed_texts,
        embeddings=embeddings.tolist(),
        metadatas=metadatas,
    )

    q_text = "How long until my cancelled order refund comes back?"
    q_emb = model.encode([q_text], normalize_embeddings=True)[0].tolist()
    res = collection.query(
        query_embeddings=[q_emb],
        n_results=2,
        where={"category": "RF"},
    )
    top_id = res["ids"][0][0]
    top_dist = float(res["distances"][0][0])
    top_sim = 1.0 - top_dist

    print("Prompts (4), data/oos_questions.json, and .gitignore verified.")
    print(f"Max policy text len: {max_raw_len} | Max indexed '<doc_id>: <text>' len: {max_idx_len}")
    print(f"Chunk check (size=300): {chunks_idx}/{len(docs)} single chunks | Embed dim: {embeddings.shape[1]} | Unit norms: PASSED")
    print(f"ChromaDB collection '{COLLECTION_NAME}' count: {collection.count()} (space=cosine)")
    print(f"Metadata-filtered query (category='RF'): top={top_id} | cosine_sim={top_sim:.4f}")


if __name__ == "__main__":
    main()