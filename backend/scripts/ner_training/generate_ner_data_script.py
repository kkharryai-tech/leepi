import os
import json
import random

random.seed(42)

out_dir = "/Users/harrykk/llm-4/backend/scripts/ner_training/data/mapped"
os.makedirs(out_dir, exist_ok=True)

# Entities
tickers = ["AAPL", "TSLA", "RELIANCE.NSE", "TCS.BSE", "MSFT", "GOOGL", "AMZN", "INFY.NSE", "HDFCBANK.NSE", "META", "NVDA", "WIPRO.NSE", "ITC.NSE", "SBI.NSE", "IBM", "ORCL", "CSCO", "NIFTY", "SENSEX"]
exchanges = ["NYSE", "NASDAQ", "NSE", "BSE", "London Stock Exchange", "LSE", "Tokyo Stock Exchange", "Frankfurt Stock Exchange", "Shanghai Stock Exchange", "Hong Kong Stock Exchange", "Euronext"]
periods = ["Q3 2024", "FY2023-24", "first quarter", "H1 2025", "Q1", "Q2 2023", "the second quarter", "FY 2022", "the fourth quarter of 2023", "Q4", "H2 2024", "fiscal 2024", "the first half of 2025", "Q3", "FY24", "FY25"]
insurance = ["premium", "deductible", "underwriting", "copay", "actuary", "policyholder", "claims reserve", "reinsurance", "coinsurance", "out-of-pocket maximum", "liability coverage", "subrogation", "indemnity", "exclusion limit", "actuarial tables"]

symptoms = ["fever", "nausea", "chest pain", "shortness of breath", "fatigue", "headache", "dizziness", "abdominal pain", "cough", "joint stiffness", "blurred vision", "loss of appetite", "sweating", "chills", "vomiting", "muscle cramps", "sore throat", "wheezing", "back pain", "numbness", "palpitations", "syncope", "diarrhea", "constipation", "rash", "weight loss", "night sweats", "malaise", "insomnia", "tinnitus"]

def tokenize_with_tags(sentence_template, entity_map):
    tokens = []
    labels = []
    # simple whitespace tokenizer for the generated string
    words = sentence_template.split()
    for w in words:
        if w.startswith("{") and w.endswith("}"):
            ent_key = w[1:-1]
            if ent_key in entity_map:
                ent_text, ent_type = entity_map[ent_key]
                ent_tokens = ent_text.split()
                for i, et in enumerate(ent_tokens):
                    tokens.append(et)
                    if i == 0:
                        labels.append("B-" + ent_type)
                    else:
                        labels.append("I-" + ent_type)
            else:
                tokens.append(w)
                labels.append("O")
        else:
            tokens.append(w)
            labels.append("O")
    return tokens, labels

fin_templates = {
    "ticker": [
        "Shares of {ticker} opened significantly higher today .",
        "Analysts heavily upgraded {ticker} after the recent earnings beat .",
        "Unusually high trading volume was observed early for {ticker} .",
        "{ticker} is expected to underperform the broader market averages .",
        "The CEO of {ticker} aggressively sold a million shares yesterday .",
        "Institutional investors are quietly accumulating positions in {ticker} .",
        "{ticker} hit a new 52-week high after the product launch .",
        "Securities and Exchange Commission filings reveal major insider buying at {ticker} .",
        "Our portfolio manager decided to trim the allocation for {ticker} .",
        "We are closely monitoring {ticker} for a potential breakout pattern ."
    ],
    "exchange": [
        "The {exchange} saw a massive tech sector sell-off this morning .",
        "Regulators abruptly halted trading on the {exchange} for two hours .",
        "Many emerging Indian startups actively prioritize listing on the {exchange} .",
        "The {exchange} benchmark index fell nearly 2% during afternoon trading .",
        "A highly anticipated new IPO is scheduled to debut on the {exchange} tomorrow .",
        "Trading operations on the {exchange} will be fully closed for the national holiday .",
        "The {exchange} provides robust liquidity explicitly tailored for mega-cap stocks .",
        "Retail investors flocked to the {exchange} via zero-fee discount brokers .",
        "Compliance with {exchange} listing standards requires rigorous quarterly disclosures .",
        "Due to network issues , the {exchange} suspended all limit orders temporarily ."
    ],
    "period": [
        "Consolidated total revenue grew an impressive 12% in {period} .",
        "The management team confidently raised its official guidance for {period} .",
        "Operating margins unexpectedly slumped during {period} due to supply chain inflation .",
        "The highly anticipated {period} earnings conference call will take place next week .",
        "We fundamentally expect a significant macroeconomic rebound in {period} .",
        "Corporate capital expenditures historically peaked sometime in {period} .",
        "The mandatory regulatory SEC filing for {period} was inexplicably delayed .",
        "Gross profitability and operating margins both expanded nicely in {period} .",
        "Looking forward to {period} , the board of directors remains extremely cautious .",
        "Sales figures for {period} clearly demonstrate a robust recovery trajectory ."
    ],
    "insurance": [
        "The standard annual {insurance} for the comprehensive policy is typically around $1,200 .",
        "The mandatory {insurance} must be completely met before full coverage kicks in .",
        "The complex {insurance} calculation strictly requires a highly certified professional .",
        "A relatively high {insurance} often means noticeably lower monthly billing costs .",
        "Please respectfully review your {insurance} contractual provisions extremely carefully .",
        "Following the catastrophic events , the {insurance} capital pool remains well funded .",
        "We urgently need an independent expert in {insurance} to thoroughly evaluate this specific situation .",
        "Our internal corporate {insurance} underwriting guidelines have been comprehensively updated .",
        "The baseline {insurance} monetary amount is strictly fixed for the entire contract duration .",
        "The broker successfully negotiated a much lower {insurance} for our group health plan ."
    ]
}

mixed_fin_templates = [
    "In {period} , {ticker} proudly listed its ordinary shares on the {exchange} .",
    "{ticker} publicly reported incredibly strong {period} financial results , ultimately boosting the entire {exchange} .",
    "The projected {insurance} costs for the employees of {ticker} increased dramatically in {period} .",
    "Among all equities trading on the {exchange} , {ticker} firmly remains a top strategic pick for {period} .",
    "Due to unexpectedly high {insurance} compensation payouts , {ticker} deliberately lowered its {period} financial guidance .",
    "Following the initial public offering on the {exchange} , {ticker} significantly lowered its base {insurance} prices ."
]

med_templates = [
    "The clinical patient successfully presented with {symptom} and acute {symptom} .",
    "She verbally reported experiencing persistent {symptom} for the last three consecutive days .",
    "He completely denies any underlying {symptom} or secondary {symptom} .",
    "The primary diagnostic complaint is severe and debilitating {symptom} .",
    "Documented clinical symptoms clearly include {symptom} , {symptom} , and mild {symptom} .",
    "Please properly monitor the admitted patient for any emerging signs of {symptom} .",
    "The terrifying {symptom} started somewhat abruptly late yesterday afternoon .",
    "This particular patient takes common over-the-counter ibuprofen for occasional mild {symptom} .",
    "We must carefully rule out acute myocardial infarction given the intense {symptom} .",
    "The entirely sudden and unexpected onset of {symptom} is deeply concerning .",
    "She sadly has an extensively documented medical history of chronic {symptom} .",
    "Absolutely no {symptom} was medically noted during the thorough physical examination .",
    "He constantly complains of {symptom} significantly worsening at night .",
    "Fortunately , the {symptom} typically responds extremely well to simple bed rest .",
    "She was urgently admitted to the ER due to intractable and severe {symptom} .",
    "Secondary tests reveal that the {symptom} is accompanied by varying degrees of {symptom} .",
    "A thorough differential diagnosis is absolutely required for a patient exhibiting {symptom} .",
    "The prescribed oral medication effectively targets the {symptom} but ignores the underlying cause .",
    "The recurring episodes of {symptom} have severely impacted the overall quality of life .",
    "Despite aggressive treatments , the {symptom} frustratingly continues to persistently linger ."
]

financial_data = []

# Generate elements: ~50 of each type
for _ in range(35):
    t = random.choice(fin_templates["ticker"])
    ent_map = {"ticker": (random.choice(tickers), "stock_ticker")}
    toks, labs = tokenize_with_tags(t, ent_map)
    financial_data.append({"tokens": toks, "labels": labs, "source": "synthetic_financial"})

for _ in range(35):
    t = random.choice(fin_templates["exchange"])
    ent_map = {"exchange": (random.choice(exchanges), "stock_exchange")}
    toks, labs = tokenize_with_tags(t, ent_map)
    financial_data.append({"tokens": toks, "labels": labs, "source": "synthetic_financial"})

for _ in range(35):
    t = random.choice(fin_templates["period"])
    ent_map = {"period": (random.choice(periods), "fiscal_period")}
    toks, labs = tokenize_with_tags(t, ent_map)
    financial_data.append({"tokens": toks, "labels": labs, "source": "synthetic_financial"})

for _ in range(35):
    t = random.choice(fin_templates["insurance"])
    ent_map = {"insurance": (random.choice(insurance), "insurance_term")}
    toks, labs = tokenize_with_tags(t, ent_map)
    financial_data.append({"tokens": toks, "labels": labs, "source": "synthetic_financial"})

mixed = []
for _ in range(60): # Bring it to 200
    t = random.choice(mixed_fin_templates)
    ent_map = {}
    if "{ticker}" in t: ent_map["ticker"] = (random.choice(tickers), "stock_ticker")
    if "{exchange}" in t: ent_map["exchange"] = (random.choice(exchanges), "stock_exchange")
    if "{period}" in t: ent_map["period"] = (random.choice(periods), "fiscal_period")
    if "{insurance}" in t: ent_map["insurance"] = (random.choice(insurance), "insurance_term")
    toks, labs = tokenize_with_tags(t, ent_map)
    mixed.append({"tokens": toks, "labels": labs, "source": "synthetic_financial"})

financial_data.extend(mixed)
random.shuffle(financial_data)
# Make exactly 200
financial_data = financial_data[:200]

medical_data = []
for _ in range(100):
    t = random.choice(med_templates)
    words = t.split()
    toks = []
    labs = []
    for w in words:
        if w == "{symptom}":
            sym = random.choice(symptoms)
            sym_words = sym.split()
            for i, sw in enumerate(sym_words):
                toks.append(sw)
                if i == 0:
                    labs.append("B-symptom")
                else:
                    labs.append("I-symptom")
        else:
            toks.append(w)
            labs.append("O")
            
    medical_data.append({"tokens": toks, "labels": labs, "source": "synthetic_medical"})

with open(os.path.join(out_dir, "synthetic_financial.jsonl"), "w") as f:
    for d in financial_data:
        f.write(json.dumps(d) + "\n")

with open(os.path.join(out_dir, "synthetic_medical.jsonl"), "w") as f:
    for d in medical_data:
        f.write(json.dumps(d) + "\n")

print(f"Generated {len(financial_data)} financial sentences and {len(medical_data)} medical sentences.")
