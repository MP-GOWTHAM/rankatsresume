#!/usr/bin/env python3
"""
Pre-compute semantic embeddings for all candidates and the JD.

Streams candidates in batches to keep memory under 4GB.
Produces artifacts/ directory with embeddings and IDs.
"""

import json
import os
import sys
import time
import argparse
import numpy as np
from sentence_transformers import SentenceTransformer


JD_TEXT = """
Senior AI Engineer at a Series A AI-native talent intelligence platform.
Building ranking, retrieval, and matching systems for recruiter search.
Must have production experience with embeddings-based retrieval, vector
databases, hybrid search, strong Python, and evaluation frameworks like
NDCG, MRR, MAP. 5-9 years applied ML/AI at product companies. Shipped
end-to-end ranking, search, or recommendation systems to real users at
meaningful scale. Strong opinions about retrieval (hybrid vs dense),
evaluation (offline vs online), and LLM integration. Scrappy product
engineering attitude — ship fast, learn from users. Located in India,
preferably Pune or Noida. Active in the job market.
"""


def build_candidate_text(candidate):
    """Build a text representation for embedding. Truncated to ~500 chars."""
    profile = candidate.get("profile", {})
    career = candidate.get("career_history", [])
    skills = candidate.get("skills", [])

    parts = []

    if profile.get("headline"):
        parts.append(profile["headline"])
    if profile.get("summary"):
        parts.append(profile["summary"][:300])

    title = profile.get("current_title", "")
    company = profile.get("current_company", "")
    yoe = profile.get("years_of_experience", 0)
    if title:
        parts.append(f"{title} at {company} with {yoe:.0f} years experience")

    for job in career[:3]:
        desc = job.get("description", "")
        if desc:
            parts.append(f"{job.get('title', '')} at {job.get('company', '')}: {desc[:200]}")

    skill_names = [s.get("name", "") for s in skills[:20] if s.get("name")]
    if skill_names:
        parts.append("Skills: " + ", ".join(skill_names))

    text = " ".join(parts)
    return text[:1500]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidates", required=True)
    parser.add_argument("--out-dir", default="artifacts")
    parser.add_argument("--model", default="all-MiniLM-L6-v2")
    parser.add_argument("--batch-size", type=int, default=128)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    print(f"Loading model: {args.model}", flush=True)
    model = SentenceTransformer(args.model)
    dim = model.get_embedding_dimension()
    print(f"Embedding dimension: {dim}", flush=True)

    # Embed the JD
    print("Embedding JD...", flush=True)
    jd_emb = model.encode([JD_TEXT], normalize_embeddings=True)
    np.save(os.path.join(args.out_dir, "jd_embedding.npy"), jd_emb.astype(np.float32))

    # Count lines first
    print(f"Counting candidates...", flush=True)
    total = 0
    with open(args.candidates, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                total += 1
    print(f"Total candidates: {total}", flush=True)

    # Pre-allocate
    all_embeddings = np.zeros((total, dim), dtype=np.float32)
    candidate_ids = []

    # Stream through file in batches
    print(f"Embedding candidates in batches of {args.batch_size}...", flush=True)
    t0 = time.time()
    idx = 0
    batch_texts = []
    batch_ids = []

    with open(args.candidates, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue

            c = json.loads(line)
            batch_ids.append(c["candidate_id"])
            batch_texts.append(build_candidate_text(c))

            if len(batch_texts) >= args.batch_size:
                embs = model.encode(batch_texts, normalize_embeddings=True, show_progress_bar=False)
                all_embeddings[idx:idx + len(batch_texts)] = embs
                candidate_ids.extend(batch_ids)
                idx += len(batch_texts)

                elapsed = time.time() - t0
                rate = idx / elapsed if elapsed > 0 else 0
                print(f"  {idx}/{total} ({rate:.0f}/sec, "
                      f"~{(total - idx) / max(rate, 1):.0f}s remaining)", flush=True)

                batch_texts = []
                batch_ids = []

    # Final batch
    if batch_texts:
        embs = model.encode(batch_texts, normalize_embeddings=True, show_progress_bar=False)
        all_embeddings[idx:idx + len(batch_texts)] = embs
        candidate_ids.extend(batch_ids)
        idx += len(batch_texts)

    elapsed = time.time() - t0
    print(f"Embedding complete: {idx} candidates in {elapsed:.1f}s ({idx/elapsed:.0f}/sec)", flush=True)

    np.save(os.path.join(args.out_dir, "candidate_embeddings.npy"), all_embeddings)
    with open(os.path.join(args.out_dir, "candidate_ids.json"), "w") as f:
        json.dump(candidate_ids, f)

    print(f"Saved to {args.out_dir}/", flush=True)


if __name__ == "__main__":
    main()
