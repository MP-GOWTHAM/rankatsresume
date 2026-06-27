#!/usr/bin/env python3
"""
Hybrid AI Candidate Ranking for Redrob Hackathon.

Produces a top-100 CSV ranking candidates for the Senior AI Engineer role.
Runs on CPU-only, <16GB RAM, <5 minutes, no network.

Architecture (Hybrid Scoring):
  1. SEMANTIC SCORE — Sentence-transformer embeddings (all-MiniLM-L6-v2)
     encode each candidate profile and the JD into 384-d vectors.
     Cosine similarity measures deep semantic fit beyond keywords.
     Pre-computed offline by precompute.py; loaded from artifacts/.

  2. RULE-BASED SCORE — Multi-dimensional feature scoring:
     - Title relevance (current + historical job titles)
     - Skills alignment (weighted by proficiency, duration, endorsements)
     - Career trajectory (product vs consulting, production signals)
     - Experience band fit (5-9 years ideal)
     - Location, education, assessment signals

  3. BEHAVIORAL MULTIPLIER — 12 engagement signals (recency, response
     rate, notice period, GitHub activity, etc.) as 0.3x-1.2x modifier.

  4. HYBRID FUSION — final = (0.35×semantic + 0.65×rule_based) × behavioral
     Semantic catches what rules miss (latent role similarity from
     summaries/descriptions); rules catch what embeddings miss
     (structured disqualifiers, honeypots, exact JD requirements).

  5. HONEYPOT DETECTION — impossible profiles get score=0.
"""

import json
import csv
import sys
import os
import argparse
import re
from datetime import datetime, date
from collections import defaultdict

import numpy as np


# ---------------------------------------------------------------------------
# JD-derived constants
# ---------------------------------------------------------------------------

# Core skills the JD explicitly requires (embeddings, vector DB, Python, eval)
MUST_HAVE_SKILLS = {
    "sentence-transformers", "sentence transformers", "openai embeddings",
    "bge", "e5", "embeddings", "embedding", "word2vec", "doc2vec",
    "pinecone", "weaviate", "qdrant", "milvus", "opensearch",
    "elasticsearch", "elastic search", "faiss", "vector database",
    "vector search", "vector db", "hybrid search",
    "python", "numpy", "pandas", "scikit-learn", "sklearn",
    "ndcg", "mrr", "map", "evaluation", "a/b testing", "ab testing",
    "information retrieval", "ir", "search", "ranking",
    "retrieval", "recommendation", "recommender",
}

# Broader AI/ML skills that indicate depth
AI_ML_SKILLS = {
    "machine learning", "deep learning", "neural network", "neural networks",
    "tensorflow", "pytorch", "torch", "keras", "huggingface", "hugging face",
    "transformers", "bert", "gpt", "llm", "large language model",
    "nlp", "natural language processing", "text mining", "text classification",
    "sentiment analysis", "named entity recognition", "ner",
    "rag", "retrieval augmented generation", "fine-tuning", "fine tuning",
    "finetuning", "lora", "qlora", "peft",
    "xgboost", "lightgbm", "gradient boosting", "random forest",
    "learning to rank", "learning-to-rank", "l2r",
    "langchain", "llamaindex", "llama index",
    "openai", "anthropic", "claude", "gemini",
    "spacy", "nltk", "gensim",
    "data science", "data scientist",
    "feature engineering", "model evaluation", "model training",
    "mlops", "ml ops", "model deployment", "model serving",
    "airflow", "kubeflow", "mlflow",
    "spark", "pyspark", "hadoop",
    "docker", "kubernetes", "k8s",
    "aws", "gcp", "azure", "cloud",
    "sql", "postgresql", "mysql", "mongodb", "redis",
    "git", "github", "ci/cd", "cicd",
    "api", "rest", "fastapi", "flask", "django",
}

# Titles that indicate strong relevance
STRONG_TITLE_KEYWORDS = [
    "ai engineer", "ml engineer", "machine learning engineer",
    "data scientist", "nlp engineer", "search engineer",
    "recommendation engineer", "ranking engineer", "retrieval engineer",
    "applied scientist", "research engineer", "deep learning engineer",
    "recommendation systems engineer", "applied ml",
    "lead ai", "staff machine learning", "senior ai", "senior ml",
    "senior nlp", "senior data scientist", "senior applied scientist",
]

MODERATE_TITLE_KEYWORDS = [
    "software engineer", "backend engineer", "full stack",
    "data engineer", "analytics engineer", "platform engineer",
    "tech lead", "engineering manager",
]

WEAK_TITLE_KEYWORDS = [
    "frontend engineer", "devops", "sre", "qa engineer", "test engineer",
    "product manager", "project manager", "business analyst",
    "designer", "ui/ux",
]

IRRELEVANT_TITLES = [
    "hr manager", "marketing manager", "sales executive", "accountant",
    "content writer", "graphic designer", "civil engineer",
    "mechanical engineer", "operations manager", "customer support",
    "teacher", "professor", "lecturer", "consultant",
    "financial analyst", "legal", "lawyer", "attorney",
    "doctor", "nurse", "pharmacist",
]

CONSULTING_COMPANIES = {
    "tcs", "tata consultancy services", "infosys", "wipro",
    "accenture", "cognizant", "capgemini", "hcl", "hcl technologies",
    "tech mahindra", "mindtree", "mphasis", "ltimindtree",
    "lti", "l&t infotech", "persistent systems", "hexaware",
    "cyient", "zensar", "niit", "birlasoft",
}

PREFERRED_LOCATIONS = {
    "pune", "noida", "hyderabad", "mumbai", "delhi", "delhi ncr",
    "bangalore", "bengaluru", "gurgaon", "gurugram", "chennai",
    "kolkata", "ahmedabad", "jaipur",
}

INDIA_KEYWORDS = {"india", "in"}


def normalize(text):
    if not text:
        return ""
    return text.lower().strip()


def title_matches(title, keywords):
    t = normalize(title)
    return any(kw in t for kw in keywords)


# ---------------------------------------------------------------------------
# Honeypot detection
# ---------------------------------------------------------------------------

def detect_honeypot(candidate):
    """Return True if the profile has subtly impossible attributes."""
    flags = 0

    skills = candidate.get("skills", [])
    career = candidate.get("career_history", [])
    profile = candidate.get("profile", {})
    yoe = profile.get("years_of_experience", 0)

    # Impossible tenure: claimed duration >> actual date range
    for job in career:
        duration = job.get("duration_months", 0)
        start = job.get("start_date")
        end = job.get("end_date")
        is_current = job.get("is_current", False)
        if start and duration > 0:
            try:
                s = datetime.strptime(start, "%Y-%m-%d")
                if is_current or not end:
                    e = datetime(2026, 6, 27)
                else:
                    e = datetime.strptime(end, "%Y-%m-%d")
                actual = max((e.year - s.year) * 12 + (e.month - s.month), 1)
                if duration > actual * 2 and duration - actual > 24:
                    flags += 1
            except (ValueError, TypeError):
                pass

    # Expert skills with 0 months of use
    expert_zero = sum(
        1 for s in skills
        if s.get("proficiency") == "expert" and s.get("duration_months", 0) == 0
    )
    if expert_zero >= 3:
        flags += 1

    # Too many expert skills with low total endorsements
    expert_count = sum(1 for s in skills if s.get("proficiency") == "expert")
    total_endorsements = sum(s.get("endorsements", 0) for s in skills)
    if expert_count >= 10 and total_endorsements < expert_count * 5:
        flags += 1

    # Total career months wildly exceeds stated YOE
    total_career_months = sum(j.get("duration_months", 0) for j in career)
    if yoe > 0 and total_career_months > yoe * 12 * 2:
        flags += 1

    # All skills expert/advanced with zero endorsements
    if len(skills) >= 10:
        if all(s.get("proficiency") in ("expert", "advanced") for s in skills):
            if sum(s.get("endorsements", 0) for s in skills) == 0:
                flags += 1

    return flags >= 1, []


# ---------------------------------------------------------------------------
# Scoring components
# ---------------------------------------------------------------------------

def score_title_relevance(candidate):
    """Score based on current and historical job titles. Max 1.0."""
    profile = candidate.get("profile", {})
    career = candidate.get("career_history", [])

    current_title = normalize(profile.get("current_title", ""))
    all_titles = [normalize(j.get("title", "")) for j in career]
    all_titles.append(current_title)

    # Check for irrelevant titles
    if title_matches(current_title, IRRELEVANT_TITLES):
        # Check if they have ANY relevant history
        has_relevant_history = any(
            title_matches(t, STRONG_TITLE_KEYWORDS + MODERATE_TITLE_KEYWORDS)
            for t in all_titles[:-1]
        )
        if not has_relevant_history:
            return 0.05

    score = 0.0

    # Current title weight (60%)
    if title_matches(current_title, STRONG_TITLE_KEYWORDS):
        score += 0.6
    elif title_matches(current_title, MODERATE_TITLE_KEYWORDS):
        score += 0.35
    elif title_matches(current_title, WEAK_TITLE_KEYWORDS):
        score += 0.1

    # Historical titles (40%) - best match
    best_hist = 0.0
    for t in all_titles:
        if title_matches(t, STRONG_TITLE_KEYWORDS):
            best_hist = max(best_hist, 0.4)
        elif title_matches(t, MODERATE_TITLE_KEYWORDS):
            best_hist = max(best_hist, 0.25)
    score += best_hist

    return min(score, 1.0)


def score_skills_match(candidate):
    """Score skills alignment. Returns (core_score, breadth_score)."""
    skills = candidate.get("skills", [])
    if not skills:
        return 0.0, 0.0

    skill_names = set()
    for s in skills:
        name = normalize(s.get("name", ""))
        skill_names.add(name)

    # Core skills match
    core_matches = 0
    for skill in MUST_HAVE_SKILLS:
        if any(skill in sn or sn in skill for sn in skill_names if len(sn) > 2):
            core_matches += 1

    core_score = min(core_matches / 8.0, 1.0)

    # Broader AI/ML skills
    ml_matches = 0
    for skill in AI_ML_SKILLS:
        if any(skill in sn or sn in skill for sn in skill_names if len(sn) > 2):
            ml_matches += 1

    breadth_score = min(ml_matches / 10.0, 1.0)

    # Quality multiplier: weight by proficiency and duration
    quality_sum = 0.0
    relevant_count = 0
    for s in skills:
        name = normalize(s.get("name", ""))
        is_relevant = any(
            sk in name or name in sk
            for sk in (MUST_HAVE_SKILLS | AI_ML_SKILLS)
            if len(name) > 2
        )
        if is_relevant:
            prof_weight = {"expert": 1.0, "advanced": 0.8, "intermediate": 0.5, "beginner": 0.2}
            pw = prof_weight.get(s.get("proficiency", ""), 0.3)
            duration = s.get("duration_months", 0)
            dur_weight = min(duration / 36.0, 1.0) if duration > 0 else 0.3
            endorsements = s.get("endorsements", 0)
            end_weight = min(endorsements / 10.0, 1.0) if endorsements > 0 else 0.3
            quality_sum += pw * 0.5 + dur_weight * 0.3 + end_weight * 0.2
            relevant_count += 1

    quality_mult = min(quality_sum / max(relevant_count, 1), 1.0) if relevant_count > 0 else 0.5

    return core_score * quality_mult, breadth_score * quality_mult


def score_experience_fit(candidate):
    """Score experience years against 5-9 year sweet spot."""
    yoe = candidate.get("profile", {}).get("years_of_experience", 0)
    if 5 <= yoe <= 9:
        return 1.0
    elif 4 <= yoe < 5 or 9 < yoe <= 12:
        return 0.7
    elif 3 <= yoe < 4 or 12 < yoe <= 15:
        return 0.4
    elif yoe < 3:
        return 0.15
    else:
        return 0.25


def score_career_trajectory(candidate):
    """Score career quality: product vs consulting, stability, progression."""
    career = candidate.get("career_history", [])
    profile = candidate.get("profile", {})

    if not career:
        return 0.3

    score = 0.5  # baseline

    # Consulting-only penalty
    companies = [normalize(j.get("company", "")) for j in career]
    consulting_count = sum(1 for c in companies if c in CONSULTING_COMPANIES)

    if consulting_count == len(career) and len(career) > 1:
        score -= 0.3  # all consulting = strong penalty
    elif consulting_count > 0:
        score -= 0.05 * consulting_count

    # Product company bonus - check industry signals
    product_industries = {"technology", "software", "saas", "fintech", "e-commerce",
                         "internet", "ai", "machine learning", "startup"}
    for job in career:
        industry = normalize(job.get("industry", ""))
        if any(pi in industry for pi in product_industries):
            score += 0.05

    # Job hopping penalty (avg tenure < 18 months with 3+ roles)
    if len(career) >= 3:
        avg_tenure = sum(j.get("duration_months", 0) for j in career) / len(career)
        if avg_tenure < 18:
            score -= 0.15
        elif avg_tenure >= 30:
            score += 0.1

    # Check for production deployment signals in descriptions
    prod_keywords = ["production", "deployed", "shipped", "launched", "live",
                    "users", "scale", "million", "real-time", "pipeline"]
    ml_work_keywords = ["embedding", "retrieval", "ranking", "recommendation",
                       "search", "nlp", "model", "ml", "machine learning",
                       "neural", "transformer", "fine-tun", "vector"]

    prod_signal = 0
    ml_signal = 0
    for job in career:
        desc = normalize(job.get("description", ""))
        for kw in prod_keywords:
            if kw in desc:
                prod_signal += 1
        for kw in ml_work_keywords:
            if kw in desc:
                ml_signal += 1

    score += min(prod_signal * 0.02, 0.15)
    score += min(ml_signal * 0.03, 0.2)

    return max(min(score, 1.0), 0.0)


def score_location(candidate):
    """Score location preference. India > preferred cities > other."""
    profile = candidate.get("profile", {})
    location = normalize(profile.get("location", ""))
    country = normalize(profile.get("country", ""))
    signals = candidate.get("redrob_signals", {})
    willing_to_relocate = signals.get("willing_to_relocate", False)

    if country == "india" or country == "in":
        if any(city in location for city in PREFERRED_LOCATIONS):
            return 1.0
        return 0.85
    elif willing_to_relocate:
        return 0.5
    else:
        return 0.3


def score_education(candidate):
    """Score education relevance."""
    education = candidate.get("education", [])
    if not education:
        return 0.4

    best = 0.4
    relevant_fields = {"computer science", "cs", "information technology", "it",
                      "artificial intelligence", "machine learning", "data science",
                      "electronics", "electrical", "mathematics", "statistics",
                      "computational", "software"}

    for edu in education:
        field = normalize(edu.get("field_of_study", ""))
        tier = edu.get("tier", "unknown")
        degree = normalize(edu.get("degree", ""))

        field_match = any(f in field for f in relevant_fields)

        tier_score = {"tier_1": 1.0, "tier_2": 0.8, "tier_3": 0.6,
                     "tier_4": 0.4, "unknown": 0.5}.get(tier, 0.5)

        degree_mult = 1.0
        if any(d in degree for d in ["m.tech", "ms", "m.s.", "mtech", "master"]):
            degree_mult = 1.1
        elif any(d in degree for d in ["phd", "ph.d", "doctorate"]):
            degree_mult = 1.15

        score = tier_score * degree_mult
        if not field_match:
            score *= 0.5

        best = max(best, min(score, 1.0))

    return best


def score_behavioral_signals(candidate):
    """Score engagement and availability signals. Returns multiplier 0.3-1.2."""
    signals = candidate.get("redrob_signals", {})
    if not signals:
        return 0.5

    components = []

    # Recency / activity
    last_active = signals.get("last_active_date", "")
    if last_active:
        try:
            la = datetime.strptime(last_active, "%Y-%m-%d").date()
            days_since = (date(2026, 6, 27) - la).days
            if days_since <= 30:
                components.append(1.0)
            elif days_since <= 90:
                components.append(0.8)
            elif days_since <= 180:
                components.append(0.5)
            else:
                components.append(0.2)
        except (ValueError, TypeError):
            components.append(0.5)

    # Open to work
    if signals.get("open_to_work_flag", False):
        components.append(1.0)
    else:
        components.append(0.6)

    # Recruiter response rate
    rr = signals.get("recruiter_response_rate", 0)
    components.append(min(rr * 1.2, 1.0))

    # Response time (lower is better)
    rt = signals.get("avg_response_time_hours", 48)
    if rt <= 12:
        components.append(1.0)
    elif rt <= 24:
        components.append(0.8)
    elif rt <= 48:
        components.append(0.6)
    else:
        components.append(0.3)

    # Profile completeness
    pc = signals.get("profile_completeness_score", 50) / 100.0
    components.append(pc)

    # Interview completion rate
    icr = signals.get("interview_completion_rate", 0.5)
    components.append(icr)

    # Notice period (sub-30 ideal, 30-60 OK, 60+ penalty)
    np_days = signals.get("notice_period_days", 60)
    if np_days <= 30:
        components.append(1.0)
    elif np_days <= 60:
        components.append(0.8)
    elif np_days <= 90:
        components.append(0.6)
    else:
        components.append(0.4)

    # GitHub activity
    gh = signals.get("github_activity_score", -1)
    if gh >= 0:
        components.append(min(gh / 80.0, 1.0))

    # Verified signals
    verified_count = sum([
        signals.get("verified_email", False),
        signals.get("verified_phone", False),
        signals.get("linkedin_connected", False),
    ])
    components.append(0.4 + 0.2 * verified_count)

    # Saved by recruiters (social proof)
    saved = signals.get("saved_by_recruiters_30d", 0)
    components.append(min(saved / 10.0, 1.0))

    # Offer acceptance rate
    oar = signals.get("offer_acceptance_rate", -1)
    if oar >= 0:
        components.append(oar)

    # Work mode preference match (hybrid/flexible best)
    wm = signals.get("preferred_work_mode", "")
    wm_scores = {"hybrid": 1.0, "flexible": 1.0, "onsite": 0.8, "remote": 0.6}
    components.append(wm_scores.get(wm, 0.7))

    if not components:
        return 0.5

    avg = sum(components) / len(components)
    return 0.3 + 0.9 * avg  # Map to 0.3 - 1.2 range


def score_assessment_relevance(candidate):
    """Score based on skill assessment scores for relevant skills."""
    signals = candidate.get("redrob_signals", {})
    assessments = signals.get("skill_assessment_scores", {})
    if not assessments:
        return 0.5

    relevant_scores = []
    for skill_name, score_val in assessments.items():
        sn = normalize(skill_name)
        is_relevant = any(
            sk in sn or sn in sk
            for sk in (MUST_HAVE_SKILLS | AI_ML_SKILLS)
            if len(sn) > 2
        )
        if is_relevant:
            relevant_scores.append(score_val / 100.0)

    if not relevant_scores:
        return 0.5

    return sum(relevant_scores) / len(relevant_scores)


# ---------------------------------------------------------------------------
# Composite scoring
# ---------------------------------------------------------------------------

def score_candidate(candidate):
    """Compute composite score for a candidate. Returns (score, components_dict)."""

    # Honeypot check
    is_honeypot, hp_signals = detect_honeypot(candidate)
    if is_honeypot:
        return 0.0, {"honeypot": True, "hp_signals": hp_signals}

    # Component scores
    title_score = score_title_relevance(candidate)
    core_skills, broad_skills = score_skills_match(candidate)
    exp_score = score_experience_fit(candidate)
    career_score = score_career_trajectory(candidate)
    location_score = score_location(candidate)
    education_score = score_education(candidate)
    assessment_score = score_assessment_relevance(candidate)

    # Behavioral multiplier
    behavioral_mult = score_behavioral_signals(candidate)

    # Weighted composite (before behavioral multiplier)
    # Title/career are heavily weighted per JD guidance
    raw_score = (
        title_score * 0.25 +        # Role relevance is critical
        core_skills * 0.20 +         # Must-have skills
        career_score * 0.20 +        # Career trajectory & production exp
        broad_skills * 0.10 +        # Broader skill coverage
        exp_score * 0.10 +           # Experience band
        location_score * 0.05 +      # Location preference
        education_score * 0.05 +     # Education
        assessment_score * 0.05      # Assessment scores
    )

    # Apply behavioral multiplier
    final_score = raw_score * behavioral_mult

    components = {
        "honeypot": False,
        "title": title_score,
        "core_skills": core_skills,
        "broad_skills": broad_skills,
        "experience": exp_score,
        "career": career_score,
        "location": location_score,
        "education": education_score,
        "assessment": assessment_score,
        "behavioral_mult": behavioral_mult,
        "raw": raw_score,
        "final": final_score,
    }

    return final_score, components


# ---------------------------------------------------------------------------
# Reasoning generation
# ---------------------------------------------------------------------------

def generate_reasoning(candidate, components):
    """Generate concise reasoning for why this candidate was ranked here."""
    if components.get("honeypot"):
        return "Profile flagged as honeypot: inconsistent experience/skill claims."

    profile = candidate.get("profile", {})
    signals = candidate.get("redrob_signals", {})

    parts = []

    # Title and experience
    title = profile.get("current_title", "Unknown")
    yoe = profile.get("years_of_experience", 0)
    parts.append(f"{title} with {yoe:.1f} yrs experience")

    # Career highlights
    career = candidate.get("career_history", [])
    if career:
        companies = [j.get("company", "") for j in career[:3]]
        company_str = ", ".join(c for c in companies if c)
        if company_str:
            parts.append(f"at {company_str}")

    # Key strengths
    strengths = []
    sem = components.get("semantic")
    if sem is not None and sem >= 0.7:
        strengths.append(f"high semantic fit ({sem:.0%})")
    if components["title"] >= 0.6:
        strengths.append("strong role alignment")
    if components["core_skills"] >= 0.5:
        strengths.append("core skills match")
    if components["career"] >= 0.6:
        strengths.append("production ML track record")
    if components["location"] >= 0.8:
        strengths.append("India-based")

    # Key concerns
    concerns = []
    if components["title"] < 0.2:
        concerns.append("non-technical role")
    if components["behavioral_mult"] < 0.6:
        concerns.append("low engagement signals")
    np_days = signals.get("notice_period_days", 0)
    if np_days > 60:
        concerns.append(f"{np_days}-day notice period")
    rr = signals.get("recruiter_response_rate", 0)
    if rr < 0.3:
        concerns.append(f"low response rate ({rr:.0%})")

    reasoning = "; ".join(parts)
    if strengths:
        reasoning += ". Strengths: " + ", ".join(strengths)
    if concerns:
        reasoning += ". Concerns: " + ", ".join(concerns)

    return reasoning


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def load_semantic_scores(artifacts_dir):
    """Load pre-computed embeddings and compute cosine similarity scores."""
    jd_path = os.path.join(artifacts_dir, "jd_embedding.npy")
    emb_path = os.path.join(artifacts_dir, "candidate_embeddings.npy")
    ids_path = os.path.join(artifacts_dir, "candidate_ids.json")

    if not all(os.path.exists(p) for p in [jd_path, emb_path, ids_path]):
        return None

    print("Loading pre-computed semantic embeddings...")
    jd_emb = np.load(jd_path)                    # (1, 384)
    cand_embs = np.load(emb_path)                 # (N, 384)
    with open(ids_path, "r") as f:
        cand_ids = json.load(f)

    # Cosine similarity (embeddings are already L2-normalized)
    similarities = (cand_embs @ jd_emb.T).flatten()  # (N,)

    # Normalize to [0, 1] range
    sim_min, sim_max = similarities.min(), similarities.max()
    if sim_max > sim_min:
        similarities = (similarities - sim_min) / (sim_max - sim_min)

    semantic_map = dict(zip(cand_ids, similarities.tolist()))
    print(f"  Loaded {len(semantic_map)} semantic scores "
          f"(raw cosine range: {sim_min:.4f} – {sim_max:.4f})")
    return semantic_map


# Hybrid fusion weights
SEMANTIC_WEIGHT = 0.35
RULE_WEIGHT = 0.65


def main():
    parser = argparse.ArgumentParser(description="Rank candidates for Redrob Hackathon")
    parser.add_argument("--candidates", required=True, help="Path to candidates.jsonl")
    parser.add_argument("--out", required=True, help="Output CSV path")
    parser.add_argument("--top", type=int, default=100, help="Number of candidates to rank")
    parser.add_argument("--artifacts", default="artifacts", help="Pre-computed embeddings dir")
    args = parser.parse_args()

    # Load semantic similarity scores if available
    semantic_map = load_semantic_scores(args.artifacts)
    if semantic_map:
        print(f"Hybrid mode: {SEMANTIC_WEIGHT:.0%} semantic + "
              f"{RULE_WEIGHT:.0%} rule-based × behavioral")
    else:
        print("No embeddings found — falling back to rule-based only.")
        print("  Run: python precompute.py --candidates <path> to generate embeddings.")

    print(f"Loading candidates from {args.candidates}...")

    scored = []
    total = 0
    honeypots = 0

    with open(args.candidates, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            candidate = json.loads(line)
            total += 1

            rule_score, components = score_candidate(candidate)

            if components.get("honeypot"):
                honeypots += 1
                continue

            cid = candidate["candidate_id"]

            # Hybrid fusion
            if semantic_map and cid in semantic_map:
                sem_score = semantic_map[cid]
                # Fuse: weighted combination, then apply behavioral multiplier
                behavioral_mult = components["behavioral_mult"]
                raw_rule = components["raw"]  # before behavioral
                hybrid_raw = SEMANTIC_WEIGHT * sem_score + RULE_WEIGHT * raw_rule
                final_score = hybrid_raw * behavioral_mult
                components["semantic"] = sem_score
                components["hybrid_raw"] = hybrid_raw
                components["final"] = final_score
            else:
                final_score = rule_score
                components["semantic"] = None

            scored.append((final_score, candidate, components))

            if total % 10000 == 0:
                print(f"  Processed {total} candidates...")

    print(f"Total: {total} candidates, {honeypots} honeypots detected")

    # Sort by score descending, tie-break by candidate_id ascending
    scored.sort(key=lambda x: (-round(x[0], 4), x[1]["candidate_id"]))

    # Take top N
    top = scored[:args.top]

    # Write CSV
    with open(args.out, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["candidate_id", "rank", "score", "reasoning"])

        for rank, (score, candidate, components) in enumerate(top, 1):
            cid = candidate["candidate_id"]
            reasoning = generate_reasoning(candidate, components)
            writer.writerow([cid, rank, f"{score:.4f}", reasoning])

    print(f"Wrote {len(top)} candidates to {args.out}")
    print(f"Score range: {top[0][0]:.4f} - {top[-1][0]:.4f}")


if __name__ == "__main__":
    main()
