#!/usr/bin/env python3
"""
Build 4-class query complexity dataset from public sources.

Sources:
- SQuAD 1.1 (simple factual questions)
- HotpotQA (complex bridge + comparison questions)
- wesley7137/question_complexity_classification (rated 0-1)
- Synthetic vague queries (pronoun/ultra-short templates)
- Synthetic financial queries (document field lookups)

Run: python3 backend/scripts/build_router_dataset.py
Output: backend/data/query_complexity_4class.csv
"""

import os
import sys
import random
import pandas as pd
from typing import List, Dict

# Reproducibility
random.seed(42)

# Add backend to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))


def extract_squad_simple(n: int = 5000) -> List[Dict[str, str]]:
    """SQuAD 1.1 questions → simple class (single-hop extractive QA)."""
    from datasets import load_dataset

    print(f"  Loading SQuAD 1.1 (target: {n})...")
    ds = load_dataset("rajpurkar/squad", split="train")
    questions = list(set(ds["question"]))  # deduplicate
    random.shuffle(questions)
    result = [{"question": q, "label": "simple"} for q in questions[:n]]
    print(f"  Extracted {len(result)} SQuAD simple questions")
    return result


def extract_hotpotqa(n_complex: int = 5000, n_comparison: int = 5000) -> List[Dict[str, str]]:
    """HotpotQA → complex (bridge) + comparison classes."""
    from datasets import load_dataset

    print(f"  Loading HotpotQA (target: {n_complex} complex, {n_comparison} comparison)...")
    ds = load_dataset("hotpotqa/hotpot_qa", "distractor", split="train")

    bridge = []
    comparison = []
    for row in ds:
        if row["type"] == "bridge":
            bridge.append(row)
        elif row["type"] == "comparison":
            comparison.append(row)

    random.shuffle(bridge)
    random.shuffle(comparison)

    result = []
    result += [{"question": r["question"], "label": "complex"} for r in bridge[:n_complex]]
    result += [{"question": r["question"], "label": "comparison"} for r in comparison[:n_comparison]]
    print(f"  Extracted {min(len(bridge), n_complex)} complex + {min(len(comparison), n_comparison)} comparison")
    return result


def extract_wesley_complexity(n_simple: int = 2000, n_complex: int = 2000) -> List[Dict[str, str]]:
    """Wesley dataset → simple (rating ≤0.3) + complex (rating ≥0.7)."""
    from datasets import load_dataset

    print(f"  Loading wesley7137 dataset (target: {n_simple} simple, {n_complex} complex)...")
    ds = load_dataset("wesley7137/question_complexity_classification", split="train")

    simple = [r for r in ds if r["rating"] is not None and r["rating"] <= 0.3]
    complex_ = [r for r in ds if r["rating"] is not None and r["rating"] >= 0.7]
    random.shuffle(simple)
    random.shuffle(complex_)

    result = (
        [{"question": r["question"], "label": "simple"} for r in simple[:n_simple]]
        + [{"question": r["question"], "label": "complex"} for r in complex_[:n_complex]]
    )
    print(f"  Extracted {min(len(simple), n_simple)} simple + {min(len(complex_), n_complex)} complex")
    return result


def generate_vague(n: int = 2000) -> List[Dict[str, str]]:
    """Synthetic vague queries from templates."""
    print(f"  Generating {n} synthetic vague queries...")

    templates = [
        # Pronoun-heavy
        "what about {pronoun}",
        "tell me about {pronoun}",
        "can you help with {pronoun}",
        "what does {pronoun} mean",
        "explain {pronoun}",
        "show me {pronoun}",
        "find {pronoun}",
        "where is {pronoun}",
        "how about {pronoun}",
        "what happened to {pronoun}",
        # Ultra-short (single word/phrase)
        "{topic}",
        "{topic}?",
        "{topic} please",
        # Ambiguous continuations
        "more info",
        "tell me more",
        "continue",
        "go on",
        "what else",
        "the other thing",
        "that one",
        "yes",
        "no",
        "ok",
        "what about it",
        "and then what",
        "so what",
        "why",
        "how about that",
        "anything else",
        "the previous one",
        "same thing",
        "different one",
        "next",
        "back",
        "again",
        "more details",
        "elaborate",
        "clarify",
        "expand on that",
    ]

    pronouns = [
        "it", "this", "that", "them", "those", "these",
        "his", "her", "their", "its", "our",
    ]
    topics = [
        "AI", "data", "report", "results", "analysis", "chart", "table",
        "summary", "revenue", "costs", "metrics", "KPIs", "growth",
        "budget", "forecast", "trends", "pipeline", "status", "update",
        "numbers", "figures", "stats", "overview", "details",
    ]

    result = []
    for _ in range(n):
        t = random.choice(templates)
        q = t.format(
            pronoun=random.choice(pronouns),
            topic=random.choice(topics),
        )
        result.append({"question": q, "label": "vague"})

    print(f"  Generated {len(result)} vague queries")
    return result


def generate_financial_simple(n: int = 2000) -> List[Dict[str, str]]:
    """Synthetic financial/document field lookup queries (our domain)."""
    print(f"  Generating {n} synthetic financial simple queries...")

    patterns = [
        "What was the {field}?",
        "What is the {field}?",
        "How much was the {field}?",
        "What were the {field}?",
        "Show me the {field}",
        "What is box {box_num} on the {form}?",
        "What was the {field} for {year}?",
        "List the {field}",
        "Give me the {field}",
        "Find the {field} in the document",
        "What does box {box_num} show?",
        "How much is the {field}?",
        "Tell me the {field}",
        "What's the {field} amount?",
        "What was box {box_num} on the {form}?",
        "What is the value of {field}?",
        "Show the {field} from {year}",
        "What was reported for {field}?",
    ]

    fields = [
        "dividend payout", "qualified dividends", "gross income", "net income",
        "total revenue", "operating expenses", "tax withholding", "interest rate",
        "balance sheet total", "earnings per share", "profit margin", "EBITDA",
        "total assets", "total liabilities", "shareholder equity", "cash flow",
        "depreciation", "amortization", "capital expenditure", "working capital",
        "accounts receivable", "accounts payable", "inventory turnover",
        "debt-to-equity ratio", "return on equity", "price-to-earnings ratio",
        "ordinary dividends", "capital gain distributions", "federal tax withheld",
        "nondividend distributions", "section 199A dividends", "investment expenses",
        "foreign tax paid", "exempt-interest dividends", "specified private activity bond",
    ]
    box_nums = ["1a", "1b", "2a", "2b", "3", "4", "5", "6", "7", "8", "9", "10", "11", "12", "13", "14"]
    forms = ["1099-DIV", "1099-INT", "W-2", "1040", "K-1", "1099-B", "1099-MISC", "1099-NEC", "W-9", "1099-R"]
    years = ["2023", "2024", "2025", "Q1", "Q2", "Q3", "Q4", "last year", "this year", "FY2024"]

    result = []
    for _ in range(n):
        p = random.choice(patterns)
        q = p.format(
            field=random.choice(fields),
            box_num=random.choice(box_nums),
            form=random.choice(forms),
            year=random.choice(years),
        )
        result.append({"question": q, "label": "simple"})

    print(f"  Generated {len(result)} financial simple queries")
    return result


def generate_causal_complex(n: int = 2000) -> List[Dict[str, str]]:
    """Synthetic causal/reasoning queries that must be classified as complex.

    These fix the main failure mode: 'Why did X?', 'How does X affect Y?',
    'What caused X?' being misclassified as simple.
    """
    print(f"  Generating {n} synthetic causal complex queries...")

    patterns = [
        "Why did {subject} {verb}?",
        "Why is {subject} {verb_ing}?",
        "Why was {subject} {past_participle}?",
        "How did {subject} lead to {outcome}?",
        "How does {subject} affect {outcome}?",
        "How does {subject} impact {outcome}?",
        "How does {subject} influence {outcome}?",
        "What caused {subject} to {verb}?",
        "What caused the {noun} in {subject}?",
        "What factors led to {outcome}?",
        "What was the impact of {subject} on {outcome}?",
        "What was the effect of {subject} on {outcome}?",
        "Explain how {subject} works step by step",
        "Explain why {subject} {past_tense}",
        "Explain the relationship between {subject} and {outcome}",
        "What is the connection between {subject} and {outcome}?",
        "How did {subject} contribute to {outcome}?",
        "Why might {subject} {verb}?",
        "What are the causes of {outcome}?",
        "What are the consequences of {subject}?",
        "Analyze why {subject} {past_tense}",
        "How would {subject} change if {outcome}?",
        "What mechanism explains {outcome}?",
        "How did they calculate {subject}?",
        "How did they determine {subject}?",
        "Why was {subject} chosen over {outcome}?",
    ]

    subjects = [
        "revenue", "the stock price", "inflation", "profit margins", "the error rate",
        "costs", "market share", "GDP", "unemployment", "interest rates",
        "the exchange rate", "bond yields", "housing prices", "oil prices",
        "the deficit", "tax revenue", "consumer spending", "exports",
        "the company", "the algorithm", "the system", "productivity",
        "the merger", "the acquisition", "the IPO", "the dividend",
        "R&D spending", "employee turnover", "customer churn", "supply chain",
    ]
    verbs = ["decline", "increase", "change", "fail", "succeed", "grow", "shrink", "collapse", "recover", "stagnate"]
    verb_ings = ["declining", "increasing", "changing", "failing", "growing", "shrinking", "recovering", "stagnating"]
    past_participles = ["reduced", "increased", "changed", "affected", "modified", "restructured", "eliminated"]
    past_tenses = ["declined", "increased", "changed", "failed", "succeeded", "grew", "collapsed", "recovered"]
    outcomes = [
        "urbanization", "the downturn", "the recession", "higher costs",
        "lower margins", "improved efficiency", "market volatility",
        "the decision", "the outcome", "the results", "growth",
        "the crisis", "the recovery", "the expansion", "the contraction",
        "customer satisfaction", "brand value", "risk levels", "compliance",
    ]
    nouns = ["decline", "increase", "change", "failure", "growth", "drop", "spike", "shift", "crash", "surge"]

    result = []
    for _ in range(n):
        p = random.choice(patterns)
        q = p.format(
            subject=random.choice(subjects),
            verb=random.choice(verbs),
            verb_ing=random.choice(verb_ings),
            past_participle=random.choice(past_participles),
            past_tense=random.choice(past_tenses),
            outcome=random.choice(outcomes),
            noun=random.choice(nouns),
        )
        result.append({"question": q, "label": "complex"})

    print(f"  Generated {len(result)} causal complex queries")
    return result


def generate_comparison_queries(n: int = 2000) -> List[Dict[str, str]]:
    """Synthetic comparison queries with explicit comparison markers."""
    print(f"  Generating {n} synthetic comparison queries...")

    patterns = [
        "Compare {a} and {b}",
        "Compare {a} vs {b}",
        "Compare {a} with {b}",
        "What are the differences between {a} and {b}?",
        "What is the difference between {a} and {b}?",
        "How does {a} compare to {b}?",
        "How do {a} and {b} differ?",
        "{a} vs {b}",
        "Pros and cons of {a}",
        "Pros and cons of {a} vs {b}",
        "Which is better, {a} or {b}?",
        "Which option is better for {topic}?",
        "Evaluate the strengths and weaknesses of {a}",
        "What are the tradeoffs between {a} and {b}?",
        "Advantages and disadvantages of {a}",
        "{a} versus {b}: which is better?",
        "Contrast {a} with {b}",
        "How do {a} and {b} compare in terms of {topic}?",
        "Is {a} better than {b} for {topic}?",
        "What are the relative merits of {a} and {b}?",
    ]

    items_a = [
        "Q1 revenue", "plan A", "option 1", "the old approach", "Python",
        "strategy A", "model X", "the current system", "React", "PostgreSQL",
        "the proposed method", "remote work", "cloud computing", "agile",
        "the 2023 results", "the US market", "renewable energy", "automation",
    ]
    items_b = [
        "Q2 revenue", "plan B", "option 2", "the new approach", "Java",
        "strategy B", "model Y", "the proposed system", "Vue", "MongoDB",
        "the baseline", "office work", "on-premise", "waterfall",
        "the 2024 results", "the EU market", "fossil fuels", "manual processes",
    ]
    topics = [
        "cost reduction", "performance", "scalability", "reliability",
        "speed", "accuracy", "efficiency", "maintainability", "security",
        "user experience", "growth", "profitability", "risk management",
    ]

    result = []
    for _ in range(n):
        p = random.choice(patterns)
        q = p.format(
            a=random.choice(items_a),
            b=random.choice(items_b),
            topic=random.choice(topics),
        )
        result.append({"question": q, "label": "comparison"})

    print(f"  Generated {len(result)} comparison queries")
    return result


def generate_general_simple(n: int = 2000) -> List[Dict[str, str]]:
    """Synthetic general knowledge questions (definition/factual lookups).

    These fix: 'What is machine learning?', 'Who is Alan Turing?' being
    misclassified as complex.
    """
    print(f"  Generating {n} synthetic general simple queries...")

    patterns = [
        "What is {topic}?",
        "Who is {person}?",
        "Who was {person}?",
        "When was {topic} created?",
        "When did {topic} happen?",
        "Where is {location}?",
        "Where is {topic} located?",
        "Define {topic}",
        "What does {topic} mean?",
        "What are the {topic}?",
        "Name the {topic}",
        "List the {topic}",
        "List all the {topic}",
        "Show me the {topic}",
        "Find the {topic}",
        "Give me the {topic}",
        "Tell me about the {topic}",
        "Summarize the {topic}",
        "What does the report say about {topic}?",
        "What is the {topic} mentioned in the document?",
        "How many {topic} are listed?",
        "How long did the {topic} take?",
        "What is the outlook for {topic}?",
        "What are the types of {topic} mentioned?",
    ]

    topics = [
        "machine learning", "artificial intelligence", "blockchain", "cloud computing",
        "deep learning", "natural language processing", "computer vision", "robotics",
        "data science", "cybersecurity", "quantum computing", "IoT",
        "the methodology", "the conclusion", "the executive summary", "the key findings",
        "the key points", "the recommendations", "the abstract", "the introduction",
        "the results", "the analysis", "the framework", "the approach",
        "the authors", "the contributors", "the references", "the citations",
        "investments", "securities", "assets", "liabilities", "revenue streams",
        "cost categories", "project milestones", "deliverables", "stakeholders",
    ]
    persons = [
        "Alan Turing", "Ada Lovelace", "the CEO", "the founder", "the author",
        "the lead researcher", "the CTO", "the chairman", "the director",
        "the project manager", "the lead developer", "the chief scientist",
    ]
    locations = [
        "the headquarters", "the main office", "the data center", "the branch",
        "the research lab", "the factory", "the warehouse", "the campus",
    ]

    result = []
    for _ in range(n):
        p = random.choice(patterns)
        q = p.format(
            topic=random.choice(topics),
            person=random.choice(persons),
            location=random.choice(locations),
        )
        result.append({"question": q, "label": "simple"})

    print(f"  Generated {len(result)} general simple queries")
    return result


def generate_tradeoff_comparison(n: int = 300) -> List[Dict[str, str]]:
    """Synthetic tradeoff/pros-cons queries → comparison class.

    Fixes: 'What are the tradeoffs between speed and accuracy?' being
    misclassified as complex.
    """
    print(f"  Generating {n} tradeoff comparison queries...")

    patterns = [
        "What are the tradeoffs between {a} and {b}?",
        "What are the trade-offs between {a} and {b}?",
        "What tradeoffs exist between {a} and {b}?",
        "Discuss the tradeoffs of {a} versus {b}",
        "What are the tradeoffs involved in {topic}?",
        "What are the pros and cons of {a}?",
        "What are the advantages and disadvantages of {a}?",
        "What are the benefits and drawbacks of {a}?",
        "Weigh the tradeoffs between {a} and {b}",
        "Is the tradeoff between {a} and {b} worth it?",
        "How do you balance {a} and {b}?",
        "What are the relative tradeoffs of {a} vs {b}?",
    ]

    items_a = [
        "speed", "accuracy", "cost", "quality", "simplicity",
        "scalability", "performance", "reliability", "flexibility",
        "security", "usability", "efficiency", "coverage",
        "precision", "recall", "latency", "throughput",
    ]
    items_b = [
        "accuracy", "speed", "quality", "cost", "complexity",
        "performance", "scalability", "availability", "control",
        "convenience", "robustness", "completeness", "depth",
        "recall", "precision", "throughput", "latency",
    ]
    topics = [
        "the new architecture", "this approach", "the proposed solution",
        "cloud migration", "microservices", "automation", "outsourcing",
        "the upgrade", "the redesign", "remote work policies",
    ]

    result = []
    for _ in range(n):
        p = random.choice(patterns)
        q = p.format(
            a=random.choice(items_a),
            b=random.choice(items_b),
            topic=random.choice(topics),
        )
        result.append({"question": q, "label": "comparison"})

    print(f"  Generated {len(result)} tradeoff comparison queries")
    return result


def generate_impact_complex(n: int = 300) -> List[Dict[str, str]]:
    """Synthetic impact/effect queries → complex class.

    Fixes: 'What was the impact on revenue?' being misclassified as simple.
    """
    print(f"  Generating {n} impact complex queries...")

    patterns = [
        "What was the impact on {target}?",
        "What was the impact of {subject} on {target}?",
        "What impact did {subject} have on {target}?",
        "What was the effect on {target}?",
        "What effect did {subject} have on {target}?",
        "What was the consequence of {subject}?",
        "What were the consequences for {target}?",
        "How was {target} impacted?",
        "How was {target} affected?",
        "How did {subject} impact {target}?",
        "How did {subject} affect {target}?",
        "What was the result of {subject} on {target}?",
        "What resulted from {subject}?",
        "What were the implications for {target}?",
        "What were the ramifications of {subject}?",
    ]

    subjects = [
        "the merger", "the policy change", "the restructuring",
        "the new regulation", "the tariff", "the pandemic",
        "the rate hike", "the layoffs", "the acquisition",
        "the expansion", "the cutback", "the investment",
        "the partnership", "the recall", "automation",
    ]
    targets = [
        "revenue", "profit", "margins", "growth", "costs",
        "sales", "market share", "stock price", "earnings",
        "employee morale", "customer retention", "the bottom line",
        "operating income", "cash flow", "the supply chain",
    ]

    result = []
    for _ in range(n):
        p = random.choice(patterns)
        q = p.format(
            subject=random.choice(subjects),
            target=random.choice(targets),
        )
        result.append({"question": q, "label": "complex"})

    print(f"  Generated {len(result)} impact complex queries")
    return result


def main() -> None:
    print("=" * 60)
    print("  BUILD QUERY COMPLEXITY DATASET")
    print("=" * 60)

    all_data: List[Dict[str, str]] = []

    # Public datasets
    print("\n[1/10] SQuAD 1.1 (simple)...")
    all_data += extract_squad_simple(5000)

    print("\n[2/10] HotpotQA (complex + comparison)...")
    all_data += extract_hotpotqa(5000, 5000)

    print("\n[3/10] wesley7137 (simple + complex)...")
    all_data += extract_wesley_complexity(2000, 2000)

    # Synthetic data
    print("\n[4/10] Synthetic vague...")
    all_data += generate_vague(2000)

    print("\n[5/10] Synthetic financial simple...")
    all_data += generate_financial_simple(2000)

    print("\n[6/10] Synthetic causal complex...")
    all_data += generate_causal_complex(2000)

    print("\n[7/10] Synthetic comparison...")
    all_data += generate_comparison_queries(2000)

    print("\n[8/10] Synthetic general simple...")
    all_data += generate_general_simple(2000)

    print("\n[9/10] Synthetic tradeoff comparison...")
    all_data += generate_tradeoff_comparison(300)

    print("\n[10/10] Synthetic impact complex...")
    all_data += generate_impact_complex(300)

    # Build DataFrame
    df = pd.DataFrame(all_data)
    print(f"\n  Raw dataset: {len(df)} samples")
    print(f"  Raw distribution:\n{df['label'].value_counts().to_string()}")

    # Balance classes (cap at 5000 each)
    parts = []
    for label in df["label"].unique():
        subset = df[df["label"] == label]
        sampled = subset.sample(min(len(subset), 5000), random_state=42)
        parts.append(sampled)
    balanced = pd.concat(parts, ignore_index=True)
    balanced = balanced.sample(frac=1, random_state=42).reset_index(drop=True)  # shuffle

    print(f"\n  Balanced dataset: {len(balanced)} samples")
    print(f"  Balanced distribution:\n{balanced['label'].value_counts().to_string()}")

    # Save
    output_path = os.path.join(os.path.dirname(__file__), "..", "data", "query_complexity_4class.csv")
    output_path = os.path.abspath(output_path)
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    balanced.to_csv(output_path, index=False)
    print(f"\n  Saved to {output_path}")

    # Quick sanity check — show samples per class
    print(f"\n  Sample queries per class:")
    for label in ["simple", "comparison", "complex", "vague"]:
        samples = balanced[balanced["label"] == label]["question"].head(3).tolist()
        print(f"\n  [{label}]")
        for s in samples:
            print(f"    - {s[:80]}")

    print(f"\n{'=' * 60}")
    print(f"  DONE — {len(balanced)} samples saved")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()
