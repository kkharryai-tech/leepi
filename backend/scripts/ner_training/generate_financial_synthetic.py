"""
Generate synthetic financial NER training sentences.

Template-based generator producing ~2,500 BIO-tagged sentences covering
financial instruments, corporate actions, regulatory bodies, compliance terms,
credit ratings, fixed income, insurance, ESG, and valuation concepts.

Output: data/raw/llm_annotated/synthetic_financial.jsonl
Automatically picked up by prepare_training_data.py via _collect_all_samples().

Usage:
    python -m backend.scripts.ner_training.generate_financial_synthetic \
        [--output-dir DIR] [--count N] [--seed SEED]
"""

import argparse
import json
import logging
import random
from pathlib import Path
from typing import Dict, List, Tuple

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

DEFAULT_OUTPUT_DIR = Path(__file__).parent / "data" / "raw" / "llm_annotated"


# ─────────────────────────────────────────────────
# Entity pools — randomly sampled into templates
# ─────────────────────────────────────────────────

ORGS = [
    "Goldman Sachs", "JPMorgan Chase", "Morgan Stanley", "BlackRock",
    "Citigroup", "Bank of America", "Wells Fargo", "Deutsche Bank",
    "UBS", "Credit Suisse", "Barclays", "HSBC", "BNP Paribas",
    "Nomura", "Berkshire Hathaway", "Vanguard", "State Street",
    "Fidelity", "Charles Schwab", "T. Rowe Price", "Apollo Global",
    "KKR", "Carlyle Group", "Bridgewater Associates", "Citadel",
    "Two Sigma", "Renaissance Technologies", "AQR Capital",
    "Pimco", "Franklin Templeton", "Invesco", "Northern Trust",
    "BNY Mellon", "Lazard", "Evercore", "Moelis",
    "Apple", "Microsoft", "Amazon", "Google", "Meta", "Tesla",
    "Nvidia", "Walmart", "Johnson & Johnson", "Procter & Gamble",
    "ExxonMobil", "Chevron", "Pfizer", "AbbVie", "Merck",
    "Boeing", "Lockheed Martin", "General Electric",
    "Ford Motor", "General Motors", "Toyota", "Samsung",
]

REGULATORS = [
    "SEC", "FINRA", "CFTC", "FDIC", "OCC", "PCAOB", "CFPB",
    "Federal Reserve", "FCA", "PRA", "Bank of England",
    "ECB", "ESMA", "EBA", "BaFin", "SEBI", "RBI", "MAS",
    "HKMA", "ASIC", "APRA", "BIS", "IMF", "FATF", "FSB",
]

INSTRUMENTS = [
    "corporate bond", "convertible note", "call option", "put option",
    "credit default swap", "interest rate swap", "mortgage-backed security",
    "collateralized loan obligation", "treasury bond", "commercial paper",
    "exchange-traded fund", "mutual fund", "futures contract",
    "forward contract", "preferred stock", "warrant",
    "zero-coupon bond", "floating rate note", "asset-backed security",
    "certificate of deposit", "repurchase agreement",
    "structured note", "convertible bond", "high-yield bond",
    "green bond", "catastrophe bond", "equity swap",
]

COMPLIANCE = [
    "KYC", "AML", "BSA", "FATCA", "Dodd-Frank",
    "Sarbanes-Oxley", "SOX", "Volcker Rule", "Basel III",
    "MiFID II", "EMIR", "Regulation D", "Regulation NMS",
    "FCPA", "OFAC sanctions", "CRS",
    "Regulation Best Interest", "AMLD",
]

EVENTS = [
    "merger", "acquisition", "IPO", "stock buyback", "spin-off",
    "leveraged buyout", "hostile takeover", "tender offer",
    "rights offering", "secondary offering", "direct listing",
    "SPAC merger", "Chapter 11", "delisting", "reverse stock split",
    "share repurchase program", "divestiture", "recapitalization",
    "private placement", "restructuring",
]

INSURANCE = [
    "premium", "deductible", "underwriting", "claims reserve",
    "loss ratio", "combined ratio", "reinsurance", "copayment",
    "indemnity", "subrogation", "captive insurance",
    "directors and officers", "professional liability",
    "aggregate limit", "excess policy",
]

ESG = [
    "ESG score", "Scope 1 emissions", "carbon credits",
    "green bond", "TCFD", "SASB", "GRI", "CDP",
    "net zero", "impact investing", "Scope 2 emissions",
    "Scope 3 emissions", "science-based targets",
    "sustainable finance", "transition risk",
    "renewable energy certificate", "circular economy",
]

RISK = [
    "VaR", "value at risk", "expected shortfall", "CVaR",
    "tracking error", "implied volatility", "delta", "gamma",
    "stress test", "credit risk", "market risk", "operational risk",
    "Monte Carlo simulation", "backtesting", "credit spread",
]

METRICS = [
    "EBITDA", "EPS", "ROE", "ROA", "NAV", "P/E ratio",
    "free cash flow", "net income", "gross margin",
    "operating margin", "debt-to-equity", "current ratio",
    "WACC", "enterprise value", "market capitalization",
    "revenue", "working capital", "book value",
    "dividend yield", "Sharpe ratio", "CAGR",
]

FIXED_INCOME = [
    "duration", "convexity", "yield to maturity",
    "coupon rate", "credit spread", "OAS", "Z-spread",
    "SOFR", "LIBOR", "clean price", "dirty price",
    "basis point", "fed funds rate", "par value",
    "accrued interest", "yield curve",
]

VALUATION = [
    "DCF", "discounted cash flow", "comparable companies analysis",
    "precedent transactions", "sum-of-the-parts", "dividend discount model",
    "terminal value", "cap rate", "net asset value",
    "liquidation value", "LBO model", "exit multiple",
]

SP_RATINGS = ["AAA", "AA+", "AA", "AA-", "A+", "A", "A-", "BBB+", "BBB", "BBB-",
              "BB+", "BB", "BB-", "B+", "B", "B-", "CCC+", "CCC"]
MOODYS_RATINGS = ["Aaa", "Aa1", "Aa2", "Aa3", "A1", "A2", "A3",
                  "Baa1", "Baa2", "Baa3", "Ba1", "Ba2", "Ba3",
                  "B1", "B2", "B3", "Caa1", "Caa2"]

GAAP_REFS = ["ASC 606", "ASC 842", "ASC 820", "ASC 350", "ASC 815",
             "ASC 326", "ASC 718", "ASC 480", "IFRS 9", "IFRS 15",
             "IFRS 16", "IFRS 17", "IAS 36", "IAS 38", "IAS 19",
             "ASU 2016-02", "ASU 2014-09", "ASU 2020-06"]

FISCAL_PERIODS = ["Q1 2024", "Q2 2024", "Q3 2024", "Q4 2024",
                  "Q1 2025", "Q2 2025", "H1 2024", "H2 2024",
                  "FY 2023", "FY 2024", "FY'23", "FY'24",
                  "Q3'24", "Q1'25"]

SEC_FORMS = ["Form 10-K", "Form 10-Q", "Form 8-K", "Form S-1",
             "Form DEF 14A", "Form 13-F", "Form 13-D", "Form 144",
             "Form N-1", "Form ADV"]

MONEY_AMOUNTS = [
    "$1.2 billion", "$500 million", "$3.8 billion", "$250 million",
    "$45 million", "$12.5 billion", "$780 million", "$2.1 billion",
    "$67.3 million", "$890 million", "$4.5 billion", "$150 million",
    "$25 million", "$6.7 billion", "$1.8 trillion", "$320 million",
]

PERCENTAGES = [
    "3.5%", "7.2%", "12.8%", "2.1%", "5.6%", "15.3%", "8.9%",
    "4.7%", "22.4%", "1.8%", "6.3%", "9.1%", "0.75%", "11.2%",
]


def _tokenize(text: str) -> List[str]:
    """Simple whitespace + punctuation tokenizer for BIO tagging."""
    import re
    # Split on whitespace first, then separate trailing/leading punctuation
    raw_tokens = text.split()
    tokens = []
    for tok in raw_tokens:
        # Separate leading punctuation
        m = re.match(r'^([(\["\']*)(.+)$', tok)
        if m and m.group(1):
            tokens.extend(list(m.group(1)))
            tok = m.group(2)
        # Separate trailing punctuation
        m = re.match(r'^(.+?)([.,;:!?)\]"\']+)$', tok)
        if m:
            tokens.append(m.group(1))
            tokens.extend(list(m.group(2)))
        else:
            tokens.append(tok)
    return tokens


def _create_bio_sample(
    text: str,
    entities: List[Tuple[str, str]],
) -> Dict:
    """Create a BIO-tagged sample from text and entity annotations.

    Args:
        text: Raw sentence text.
        entities: List of (entity_text, label) tuples.

    Returns:
        Dict with "tokens", "labels", "source" keys.
    """
    tokens = _tokenize(text)
    labels = ["O"] * len(tokens)

    # For each entity, find its token span and apply BIO tags
    for entity_text, label in entities:
        entity_tokens = _tokenize(entity_text)
        if not entity_tokens:
            continue

        # Find the entity tokens in the sentence tokens (case-insensitive)
        ent_lower = [t.lower() for t in entity_tokens]
        for i in range(len(tokens) - len(entity_tokens) + 1):
            window = [t.lower() for t in tokens[i:i + len(entity_tokens)]]
            if window == ent_lower and labels[i] == "O":
                labels[i] = f"B-{label}"
                for j in range(1, len(entity_tokens)):
                    labels[i + j] = f"I-{label}"
                break

    return {
        "tokens": tokens,
        "labels": labels,
        "source": "synthetic_financial",
    }


# ─────────────────────────────────────────────────
# Template categories
# ─────────────────────────────────────────────────

def _gen_instrument_sentences(rng: random.Random, count: int) -> List[Dict]:
    """Financial instruments in context."""
    templates = [
        "{org} issued a {instrument} worth {money} in {period} .",
        "The {instrument} from {org} matures in {period} with a {pct} coupon .",
        "Investors purchased {money} of {instrument} offerings from {org} .",
        "{org} structured a {instrument} with {pct} yield to maturity .",
        "The portfolio includes a {instrument} valued at {money} from {org} .",
        "A {instrument} was priced at {pct} , raising {money} for {org} .",
        "{org} plans to issue a new {instrument} in {period} .",
        "The {instrument} portfolio grew to {money} under {org} management .",
        "Rating agencies downgraded the {instrument} issued by {org} .",
        "The {instrument} market saw {money} in new issuances during {period} .",
    ]
    samples = []
    for _ in range(count):
        org = rng.choice(ORGS)
        instrument = rng.choice(INSTRUMENTS)
        money = rng.choice(MONEY_AMOUNTS)
        period = rng.choice(FISCAL_PERIODS)
        pct = rng.choice(PERCENTAGES)
        tmpl = rng.choice(templates)
        text = tmpl.format(org=org, instrument=instrument, money=money, period=period, pct=pct)
        entities = [
            (org, "ORG"), (instrument, "financial_instrument"),
            (money, "MONEY"), (period, "fiscal_period"), (pct, "PERCENT"),
        ]
        # Filter entities actually present in chosen template
        entities = [(e, l) for e, l in entities if e in text]
        samples.append(_create_bio_sample(text, entities))
    return samples


def _gen_corporate_action_sentences(rng: random.Random, count: int) -> List[Dict]:
    """Corporate actions / events."""
    templates = [
        "{org1} announced a {event} valued at {money} .",
        "The {event} between {org1} and {org2} was completed in {period} .",
        "{org1} 's {event} raised {money} from institutional investors .",
        "Shareholders approved the {event} of {org1} for {money} .",
        "The {event} is expected to close in {period} , pending {regulator} approval .",
        "{regulator} reviewed the proposed {event} between {org1} and {org2} .",
        "{org1} filed for a {event} following {money} in losses .",
        "The {event} of {org1} created a new entity valued at {money} .",
        "{org1} completed a {money} {event} in {period} .",
        "Activist investors pushed {org1} toward a {event} .",
    ]
    samples = []
    for _ in range(count):
        org1, org2 = rng.sample(ORGS, 2)
        event = rng.choice(EVENTS)
        money = rng.choice(MONEY_AMOUNTS)
        period = rng.choice(FISCAL_PERIODS)
        regulator = rng.choice(REGULATORS)
        tmpl = rng.choice(templates)
        text = tmpl.format(org1=org1, org2=org2, event=event, money=money,
                           period=period, regulator=regulator)
        entities = [
            (org1, "ORG"), (org2, "ORG"), (event, "financial_event"),
            (money, "MONEY"), (period, "fiscal_period"),
            (regulator, "regulatory_body"),
        ]
        entities = [(e, l) for e, l in entities if e in text]
        samples.append(_create_bio_sample(text, entities))
    return samples


def _gen_regulatory_sentences(rng: random.Random, count: int) -> List[Dict]:
    """Regulatory references."""
    templates = [
        "{regulator} fined {org} {money} for violating {compliance} requirements .",
        "Under {compliance} , {org} must report {metric} quarterly .",
        "{regulator} approved {org} 's {event} application in {period} .",
        "The {compliance} framework requires {org} to maintain {pct} {metric} .",
        "{regulator} issued new guidelines on {compliance} for financial institutions .",
        "{org} achieved full {compliance} compliance as certified by {regulator} .",
        "The {regulator} investigation into {org} focused on {compliance} violations .",
        "{compliance} regulations require filing {form} within 90 days .",
        "{regulator} mandated {compliance} reporting for all firms with over {money} in assets .",
        "{org} disclosed {compliance} findings in their {form} filing .",
    ]
    samples = []
    for _ in range(count):
        regulator = rng.choice(REGULATORS)
        org = rng.choice(ORGS)
        money = rng.choice(MONEY_AMOUNTS)
        compliance = rng.choice(COMPLIANCE)
        metric = rng.choice(METRICS)
        event = rng.choice(EVENTS)
        period = rng.choice(FISCAL_PERIODS)
        form = rng.choice(SEC_FORMS)
        pct = rng.choice(PERCENTAGES)
        tmpl = rng.choice(templates)
        text = tmpl.format(regulator=regulator, org=org, money=money,
                           compliance=compliance, metric=metric, event=event,
                           period=period, form=form, pct=pct)
        entities = [
            (regulator, "regulatory_body"), (org, "ORG"), (money, "MONEY"),
            (compliance, "compliance_term"), (metric, "financial_metric"),
            (event, "financial_event"), (period, "fiscal_period"),
            (form, "tax_form"), (pct, "PERCENT"),
        ]
        entities = [(e, l) for e, l in entities if e in text]
        samples.append(_create_bio_sample(text, entities))
    return samples


def _gen_credit_rating_sentences(rng: random.Random, count: int) -> List[Dict]:
    """Credit rating changes."""
    actions = ["upgraded", "downgraded", "affirmed", "placed on watch",
               "assigned", "maintained", "raised", "lowered"]
    templates = [
        "S&P {action} {org} to {rating} with a stable outlook .",
        "Moody's {action} {org} 's credit rating to {rating} .",
        "{org} received a {rating} credit rating from S&P .",
        "The {rating} rating reflects {org} 's strong {metric} .",
        "Following the {event} , {org} was {action} to {rating} .",
        "Fitch {action} {org} 's long-term rating to {rating} , citing {pct} {metric} growth .",
        "{org} 's {rating} rating remains investment grade .",
        "The {instrument} from {org} carries a {rating} rating .",
        "Credit analysts expect {org} to be {action} to {rating} after the {event} .",
        "S&P revised {org} 's outlook to negative at {rating} .",
    ]
    samples = []
    for _ in range(count):
        org = rng.choice(ORGS)
        use_moodys = rng.random() < 0.3
        rating = rng.choice(MOODYS_RATINGS if use_moodys else SP_RATINGS)
        action = rng.choice(actions)
        metric = rng.choice(METRICS)
        event = rng.choice(EVENTS)
        pct = rng.choice(PERCENTAGES)
        instrument = rng.choice(INSTRUMENTS)
        tmpl = rng.choice(templates)
        text = tmpl.format(org=org, rating=rating, action=action, metric=metric,
                           event=event, pct=pct, instrument=instrument)
        entities = [
            (org, "ORG"), (rating, "credit_rating"),
            (metric, "financial_metric"), (event, "financial_event"),
            (pct, "PERCENT"), (instrument, "financial_instrument"),
        ]
        entities = [(e, l) for e, l in entities if e in text]
        samples.append(_create_bio_sample(text, entities))
    return samples


def _gen_fixed_income_sentences(rng: random.Random, count: int) -> List[Dict]:
    """Fixed income market context."""
    templates = [
        "The {fi_term} of the {instrument} was {pct} as of {period} .",
        "{org} 's {instrument} has a {fi_term} of {pct} .",
        "The {fi_term} widened to {pct} amid market volatility .",
        "Analysts expect the {fi_term} to reach {pct} by {period} .",
        "{org} issued a {instrument} with a {fi_term} of {pct} .",
        "The benchmark {fi_term} rose to {pct} following {regulator} 's announcement .",
        "Portfolio managers adjusted {fi_term} exposure after the {fi_term2} moved to {pct} .",
        "{org} 's {instrument} offers {pct} above the {fi_term} .",
        "The {fi_term} curve inverted in {period} , signaling recession fears .",
        "Fixed income traders monitor the {fi_term} closely for signals .",
    ]
    samples = []
    for _ in range(count):
        fi_term = rng.choice(FIXED_INCOME)
        fi_term2 = rng.choice(FIXED_INCOME)
        instrument = rng.choice(INSTRUMENTS)
        org = rng.choice(ORGS)
        pct = rng.choice(PERCENTAGES)
        period = rng.choice(FISCAL_PERIODS)
        regulator = rng.choice(REGULATORS)
        tmpl = rng.choice(templates)
        text = tmpl.format(fi_term=fi_term, fi_term2=fi_term2, instrument=instrument,
                           org=org, pct=pct, period=period, regulator=regulator)
        entities = [
            (fi_term, "financial_metric"), (instrument, "financial_instrument"),
            (org, "ORG"), (pct, "PERCENT"), (period, "fiscal_period"),
            (regulator, "regulatory_body"),
        ]
        # Only include fi_term2 if it's different and present
        if fi_term2 != fi_term and fi_term2 in text:
            entities.append((fi_term2, "financial_metric"))
        entities = [(e, l) for e, l in entities if e in text]
        samples.append(_create_bio_sample(text, entities))
    return samples


def _gen_insurance_sentences(rng: random.Random, count: int) -> List[Dict]:
    """Insurance industry context."""
    templates = [
        "{org} reported a {ins_term} of {pct} in {period} .",
        "The {ins_term} increased to {money} after the catastrophe event .",
        "{org} 's {ins_term} practices were reviewed by {regulator} .",
        "Industry experts project {ins_term} growth of {pct} for {period} .",
        "{org} established a {ins_term} of {money} for pending claims .",
        "The {ins_term} for {org} 's portfolio exceeded {money} .",
        "{regulator} revised {ins_term} standards for property and casualty carriers .",
        "{org} 's {ins_term} improved from {pct} to {pct2} year over year .",
        "Reinsurers increased {ins_term} rates by {pct} in {period} .",
        "The {ins_term} was calculated at {money} based on actuarial analysis .",
    ]
    samples = []
    for _ in range(count):
        ins_term = rng.choice(INSURANCE)
        org = rng.choice(ORGS)
        money = rng.choice(MONEY_AMOUNTS)
        pct = rng.choice(PERCENTAGES)
        pct2 = rng.choice(PERCENTAGES)
        period = rng.choice(FISCAL_PERIODS)
        regulator = rng.choice(REGULATORS)
        tmpl = rng.choice(templates)
        text = tmpl.format(ins_term=ins_term, org=org, money=money, pct=pct,
                           pct2=pct2, period=period, regulator=regulator)
        entities = [
            (ins_term, "insurance_term"), (org, "ORG"), (money, "MONEY"),
            (pct, "PERCENT"), (period, "fiscal_period"),
            (regulator, "regulatory_body"),
        ]
        entities = [(e, l) for e, l in entities if e in text]
        samples.append(_create_bio_sample(text, entities))
    return samples


def _gen_esg_sentences(rng: random.Random, count: int) -> List[Dict]:
    """ESG reporting context."""
    templates = [
        "{org} achieved a {esg_term} improvement of {pct} in {period} .",
        "The {esg_term} framework requires disclosure of {esg_term2} metrics .",
        "{org} committed to {esg_term} by 2050 .",
        "{esg_term} reporting showed {org} reduced emissions by {pct} .",
        "Investors increasingly use {esg_term} data when evaluating {org} .",
        "{org} issued a {instrument} to fund {esg_term} initiatives .",
        "The {esg_term} of {org} placed it in the top {pct} of peers .",
        "{regulator} mandated {esg_term} disclosures starting in {period} .",
        "{org} 's {esg_term} commitments were validated by third-party auditors .",
        "Asset managers screened {org} based on {esg_term} criteria .",
    ]
    samples = []
    for _ in range(count):
        esg_term = rng.choice(ESG)
        esg_term2 = rng.choice(ESG)
        org = rng.choice(ORGS)
        pct = rng.choice(PERCENTAGES)
        period = rng.choice(FISCAL_PERIODS)
        instrument = rng.choice(INSTRUMENTS)
        regulator = rng.choice(REGULATORS)
        tmpl = rng.choice(templates)
        text = tmpl.format(esg_term=esg_term, esg_term2=esg_term2, org=org,
                           pct=pct, period=period, instrument=instrument,
                           regulator=regulator)
        entities = [
            (esg_term, "esg_metric"), (org, "ORG"), (pct, "PERCENT"),
            (period, "fiscal_period"), (instrument, "financial_instrument"),
            (regulator, "regulatory_body"),
        ]
        if esg_term2 != esg_term and esg_term2 in text:
            entities.append((esg_term2, "esg_metric"))
        entities = [(e, l) for e, l in entities if e in text]
        samples.append(_create_bio_sample(text, entities))
    return samples


def _gen_valuation_sentences(rng: random.Random, count: int) -> List[Dict]:
    """Valuation context."""
    templates = [
        "The {valuation} analysis valued {org} at {money} .",
        "Using {valuation} , analysts estimated {org} 's {metric} at {money} .",
        "{org} 's {valuation} implied a {metric} of {money} .",
        "The {valuation} approach yielded a {money} price target for {org} .",
        "Bankers used {valuation} and {valuation2} to arrive at a {money} valuation .",
        "{org} was valued at {money} based on {valuation} methodology .",
        "The {metric} from the {valuation} model was {pct} above consensus .",
        "Investment banks applied {valuation} to {org} 's {period} financials .",
        "The {valuation} indicated {org} was trading at a {pct} discount to intrinsic value .",
        "{org} 's {metric} of {money} was derived using {valuation} .",
    ]
    samples = []
    for _ in range(count):
        valuation = rng.choice(VALUATION)
        valuation2 = rng.choice(VALUATION)
        org = rng.choice(ORGS)
        money = rng.choice(MONEY_AMOUNTS)
        metric = rng.choice(METRICS)
        pct = rng.choice(PERCENTAGES)
        period = rng.choice(FISCAL_PERIODS)
        tmpl = rng.choice(templates)
        text = tmpl.format(valuation=valuation, valuation2=valuation2, org=org,
                           money=money, metric=metric, pct=pct, period=period)
        entities = [
            (valuation, "financial_metric"), (org, "ORG"), (money, "MONEY"),
            (metric, "financial_metric"), (pct, "PERCENT"),
            (period, "fiscal_period"),
        ]
        if valuation2 != valuation and valuation2 in text:
            entities.append((valuation2, "financial_metric"))
        entities = [(e, l) for e, l in entities if e in text]
        samples.append(_create_bio_sample(text, entities))
    return samples


def _gen_mixed_financial_sentences(rng: random.Random, count: int) -> List[Dict]:
    """Mixed financial narrative with 3-4 entity types per sentence."""
    templates = [
        "In {period} , {org} reported {metric} of {money} , a {pct} increase year-over-year , while {regulator} reviewed their {compliance} compliance .",
        "{org} 's {form} revealed a {metric} of {money} and a credit rating of {rating} from S&P .",
        "The {event} of {org} for {money} was subject to {regulator} approval under {compliance} regulations .",
        "{org} 's {instrument} portfolio generated {pct} returns in {period} , outperforming the {metric} benchmark .",
        "Following the {rating} downgrade , {org} 's {instrument} widened by {pct} .",
        "{regulator} fined {org} {money} for {compliance} violations discovered during the {period} audit .",
        "Per {gaap_ref} , {org} recognized {money} in {metric} for {period} .",
        "{org} raised {money} through a {instrument} offering to fund the {event} of {org2} .",
        "The {risk} model showed {org} 's portfolio had {pct} exposure to {esg_term} factors .",
        "{org} 's {ins_term} of {pct} exceeded the industry average as reported in {period} .",
        "Analysts applied {valuation} to {org} 's {period} {form} , arriving at {money} {metric} .",
        "{org} 's board approved a {money} {event} , contingent on {regulator} clearance under {compliance} .",
        "The {fi_term} on {org} 's {instrument} tightened to {pct} after the {rating} upgrade .",
        "{org} disclosed {money} in {ins_term} reserves in their {form} for {period} .",
        "Under {gaap_ref} , {org} recorded a {money} impairment on {metric} .",
    ]
    samples = []
    for _ in range(count):
        org, org2 = rng.sample(ORGS, 2)
        metric = rng.choice(METRICS)
        money = rng.choice(MONEY_AMOUNTS)
        pct = rng.choice(PERCENTAGES)
        period = rng.choice(FISCAL_PERIODS)
        regulator = rng.choice(REGULATORS)
        compliance = rng.choice(COMPLIANCE)
        form = rng.choice(SEC_FORMS)
        rating = rng.choice(SP_RATINGS)
        event = rng.choice(EVENTS)
        instrument = rng.choice(INSTRUMENTS)
        gaap_ref = rng.choice(GAAP_REFS)
        risk = rng.choice(RISK)
        esg_term = rng.choice(ESG)
        ins_term = rng.choice(INSURANCE)
        valuation = rng.choice(VALUATION)
        fi_term = rng.choice(FIXED_INCOME)
        tmpl = rng.choice(templates)
        text = tmpl.format(
            org=org, org2=org2, metric=metric, money=money, pct=pct,
            period=period, regulator=regulator, compliance=compliance,
            form=form, rating=rating, event=event, instrument=instrument,
            gaap_ref=gaap_ref, risk=risk, esg_term=esg_term,
            ins_term=ins_term, valuation=valuation, fi_term=fi_term,
        )
        entities = [
            (org, "ORG"), (org2, "ORG"), (metric, "financial_metric"),
            (money, "MONEY"), (pct, "PERCENT"), (period, "fiscal_period"),
            (regulator, "regulatory_body"), (compliance, "compliance_term"),
            (form, "tax_form"), (rating, "credit_rating"),
            (event, "financial_event"), (instrument, "financial_instrument"),
            (gaap_ref, "gaap_term"), (risk, "financial_ratio"),
            (esg_term, "esg_metric"), (ins_term, "insurance_term"),
            (valuation, "financial_metric"), (fi_term, "financial_metric"),
        ]
        entities = [(e, l) for e, l in entities if e in text]
        samples.append(_create_bio_sample(text, entities))
    return samples


def generate_financial_synthetic(
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    target_count: int = 2500,
    seed: int = 42,
) -> Path:
    """Generate synthetic financial training data.

    Args:
        output_dir: Output directory for JSONL file.
        target_count: Target number of sentences.
        seed: Random seed for reproducibility.

    Returns:
        Path to generated JSONL file.
    """
    rng = random.Random(seed)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Distribute count across 9 categories
    per_cat = target_count // 9
    remainder = target_count - per_cat * 9

    logger.info(f"Generating ~{target_count} synthetic financial sentences...")
    all_samples = []

    generators = [
        ("instruments", _gen_instrument_sentences, per_cat + (1 if remainder > 0 else 0)),
        ("corporate_actions", _gen_corporate_action_sentences, per_cat + (1 if remainder > 1 else 0)),
        ("regulatory", _gen_regulatory_sentences, per_cat + (1 if remainder > 2 else 0)),
        ("credit_rating", _gen_credit_rating_sentences, per_cat + (1 if remainder > 3 else 0)),
        ("fixed_income", _gen_fixed_income_sentences, per_cat + (1 if remainder > 4 else 0)),
        ("insurance", _gen_insurance_sentences, per_cat + (1 if remainder > 5 else 0)),
        ("esg", _gen_esg_sentences, per_cat + (1 if remainder > 6 else 0)),
        ("valuation", _gen_valuation_sentences, per_cat + (1 if remainder > 7 else 0)),
        ("mixed", _gen_mixed_financial_sentences, per_cat),
    ]

    for name, gen_fn, count in generators:
        samples = gen_fn(rng, count)
        all_samples.extend(samples)
        logger.info(f"  {name}: {len(samples)} sentences")

    # Shuffle
    rng.shuffle(all_samples)

    # Write JSONL
    output_path = output_dir / "synthetic_financial.jsonl"
    with open(output_path, "w") as f:
        for sample in all_samples:
            f.write(json.dumps(sample) + "\n")

    # Stats
    label_counts: Dict[str, int] = {}
    for sample in all_samples:
        for label in sample["labels"]:
            if label != "O":
                tag = label.split("-", 1)[1]
                label_counts[tag] = label_counts.get(tag, 0) + 1

    logger.info(f"\n=== Synthetic Financial Data Summary ===")
    logger.info(f"  Total sentences: {len(all_samples)}")
    logger.info(f"  Output: {output_path}")
    logger.info(f"  Entity tag distribution:")
    for tag, count in sorted(label_counts.items(), key=lambda x: -x[1]):
        logger.info(f"    {tag}: {count}")

    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic financial NER training data")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--count", type=int, default=2500)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    generate_financial_synthetic(args.output_dir, args.count, args.seed)


if __name__ == "__main__":
    main()
