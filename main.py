#!/usr/bin/env python3
import os
import argparse
import uuid
import math
from typing import List, Tuple

# reading PDFs
from pypdf import PdfReader

# embeddings
from sentence_transformers import SentenceTransformer

# generation
from transformers import pipeline
import torch

# chroma
import chromadb

# simple text utils
def load_files_from_dir(data_dir: str) -> List[Tuple[str, str]]:
    """
    Returns list of tuples (filepath, text)
    Supports .txt and .pdf
    """
    files = []
    for name in sorted(os.listdir(data_dir)):
        path = os.path.join(data_dir, name)
        if os.path.isdir(path):
            continue
        lower = name.lower()
        try:
            if lower.endswith(".txt"):
                with open(path, "r", encoding="utf-8", errors="ignore") as f:
                    text = f.read()
                files.append((path, text))
            elif lower.endswith(".pdf"):
                reader = PdfReader(path)
                pages = []
                for p in reader.pages:
                    t = p.extract_text()
                    if t:
                        pages.append(t)
                text = "\n".join(pages)
                files.append((path, text))
        except Exception as e:
            print(f"[warn] Could not load {path}: {e}")
    return files

def chunk_text(text: str, chunk_size: int = 800, overlap: int = 200) -> List[str]:
    """
    Character-based chunking (simple, robust).
    """
    if not text:
        return []
    chunks = []
    start = 0
    L = len(text)
    while start < L:
        end = min(start + chunk_size, L)
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= L:
            break
        start = max(0, end - overlap)
    return chunks

def build_chroma_index(
    data_dir: str,
    persist_dir: str,
    embed_model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
    chunk_size: int = 800,
    chunk_overlap: int = 200,
    rebuild: bool = False,
):
    """
    Loads files, chunks them, creates embeddings (SentenceTransformer),
    and stores into Chroma. Returns the chroma collection and the embedding model.
    """
    os.makedirs(persist_dir, exist_ok=True)
    print("[1/4] Loading files...")
    files = load_files_from_dir(data_dir)
    if not files:
        raise SystemExit(f"No .txt or .pdf files found in {data_dir}")

    print(f"[2/4] Chunking files (chunk_size={chunk_size}, overlap={chunk_overlap})...")
    texts = []
    metadatas = []
    ids = []
    for path, txt in files:
        file_chunks = chunk_text(txt, chunk_size=chunk_size, overlap=chunk_overlap)
        for i, c in enumerate(file_chunks):
            texts.append(c)
            metadatas.append({"source": path, "chunk": i})
            ids.append(str(uuid.uuid4()))

    print(f"[3/4] Loading embedding model: {embed_model_name}")
    embed_model = SentenceTransformer(embed_model_name)

    # chroma client
    print(f"[4/4] Opening Chroma at: {persist_dir}")
    client = chromadb.PersistentClient(path=persist_dir)
    collection = client.get_or_create_collection(name="docs_collection")

    # detect whether collection already populated
    try:
        existing = collection.get(limit=1)
        has_existing = bool(existing.get("ids"))
    except Exception:
        # if get() not available for this version, fall back to assume empty
        has_existing = False

    if has_existing and not rebuild:
        print("[info] Chroma collection already has data — skipping re-ingest. Use --rebuild to force rebuild.")
        return client, collection, embed_model

    # create embeddings in batches
    print("[info] Creating embeddings (this may take a short while)...")
    batch_size = 64
    embeddings = []
    for i in range(0, len(texts), batch_size):
        batch_texts = texts[i : i + batch_size]
        embs = embed_model.encode(batch_texts, show_progress_bar=False, convert_to_numpy=True)
        # convert numpy arrays to Python lists for chroma
        for e in embs:
            embeddings.append(e.tolist())

    # Clear existing collection if rebuild
    if has_existing and rebuild:
        try:
            client.delete_collection(name="docs_collection")
            collection = client.get_or_create_collection(name="docs_collection")
        except Exception:
            pass

    print(f"[info] Adding {len(texts)} chunks to Chroma...")
    collection.add(
        ids=ids,
        documents=texts,
        metadatas=metadatas,
        embeddings=embeddings,
    )
    print("[ok] Index built and stored in Chroma.")
    return client, collection, embed_model

def answer_query(
    query: str,
    collection,
    embed_model: SentenceTransformer,
    answer_model_name: str = "google/flan-t5-small",
    top_k: int = 3,
    max_answer_len: int = 200,
):
    # embed query
    q_emb = embed_model.encode([query], convert_to_numpy=True)[0].tolist()

    # query chroma
    results = collection.query(
        query_embeddings=[q_emb],
        n_results=top_k,
        include=["documents", "metadatas", "distances"],
    )

    docs = results.get("documents", [[]])[0]
    metas = results.get("metadatas", [[]])[0]
    dists = results.get("distances", [[]])[0]

    if not docs:
        print("[info] No matching documents found.")
        return ""

    # build context
    context = "\n\n".join(f"[{i+1}] {meta.get('source','')} - {d}" for i, (d, meta) in enumerate(zip(docs, metas)))
    # prepare prompt for generation
    prompt = (
        "Use the following context to answer the question. "
        "If the answer is not contained in the context, say you don't know.\n\n"
        f"CONTEXT:\n{context}\n\nQUESTION: {query}\n\nANSWER:"
    )

    # prepare HF pipeline (text2text)
    device = 0 if torch.cuda.is_available() else -1
    generator = pipeline("text2text-generation", model=answer_model_name, device=device)
    out = generator(prompt, max_length=max_answer_len, do_sample=False)[0]["generated_text"]

    # print sources and distances
    print("\n-- Top Context Chunks --")
    for i, (doc, meta, dist) in enumerate(zip(docs, metas, dists), start=1):
        print(f"[{i}] distance={dist:.4f} source={meta.get('source')} chunk={meta.get('chunk')}")
        print(doc[:500].replace("\n", " "))
        print("-----")

    return out

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, default="./data", help="Folder with .txt/.pdf files")
    parser.add_argument("--persist_dir", type=str, default="./chroma_db", help="Chroma DB persistence folder")
    parser.add_argument("--embed_model", type=str, default="sentence-transformers/all-MiniLM-L6-v2", help="Embedding model")
    parser.add_argument("--answer_model", type=str, default="google/flan-t5-small", help="HF text2text model for generation")
    parser.add_argument("--query", type=str, required=True, help="Question to ask")
    parser.add_argument("--top_k", type=int, default=3, help="How many top chunks to retrieve")
    parser.add_argument("--rebuild", action="store_true", help="Force rebuild the Chroma index")
    args = parser.parse_args()

    client, collection, embed_model = build_chroma_index(
        data_dir=args.data_dir,
        persist_dir=args.persist_dir,
        embed_model_name=args.embed_model,
        rebuild=args.rebuild,
    )

    print(f"\n[query] {args.query}")
    answer = answer_query(
        query=args.query,
        collection=collection,
        embed_model=embed_model,
        answer_model_name=args.answer_model,
        top_k=args.top_k,
    )

    print("\n=== ANSWER ===")
    print(answer)
    print("==============")

if __name__ == "__main__":
    main()
