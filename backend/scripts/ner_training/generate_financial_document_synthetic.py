"""
Generate synthetic NER training data from financial DOCUMENTS.

Covers entity types found in 1099s, account statements, invoices, and
brokerage reports — dollar amounts, dates (all formats), phone numbers,
SSN/EIN, box references, CUSIPs, and mixed financial document sentences.

Different from generate_financial_synthetic.py which covers financial
NARRATIVES (corporate actions, ESG, credit ratings, etc.).

Output: data/raw/llm_annotated/synthetic_financial_documents.jsonl
Automatically picked up by prepare_training_data.py via _collect_all_samples().

Usage:
    python -m backend.scripts.ner_training.generate_financial_document_synthetic \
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
# Entity pools
# ─────────────────────────────────────────────────

BROKERAGES = [
    "Charles Schwab & Co.", "Robinhood Securities LLC", "Fidelity Investments",
    "TD Ameritrade", "E*TRADE Securities", "Interactive Brokers",
    "Merrill Lynch", "Vanguard Brokerage", "Morgan Stanley",
    "JPMorgan Securities", "Goldman Sachs", "UBS Financial Services",
    "Raymond James", "Edward Jones", "Ameriprise Financial",
    "LPL Financial", "Wells Fargo Advisors", "Stifel Financial",
]

BANKS = [
    "Chase Bank", "Bank of America", "Wells Fargo Bank",
    "Citibank", "US Bank", "PNC Bank", "Truist Bank",
    "Capital One", "TD Bank", "Citizens Bank", "Fifth Third Bank",
    "KeyBank", "Regions Bank", "M&T Bank", "Huntington Bank",
]

PERSONS = [
    "HARSHAD KULKARNI", "JOHN SMITH", "JANE DOE", "MICHAEL JOHNSON",
    "SARAH WILLIAMS", "ROBERT BROWN", "EMILY DAVIS", "DAVID WILSON",
    "JESSICA MARTINEZ", "WILLIAM ANDERSON", "ASHLEY THOMAS",
    "JAMES TAYLOR", "JENNIFER GARCIA", "CHRISTOPHER LEE",
    "AMANDA RODRIGUEZ", "MATTHEW HERNANDEZ", "STEPHANIE MOORE",
]

CITIES_STATES = [
    ("MILPITAS", "CA", "95035"), ("NEW YORK", "NY", "10001"),
    ("SAN FRANCISCO", "CA", "94104"), ("CHICAGO", "IL", "60601"),
    ("HOUSTON", "TX", "77001"), ("PHOENIX", "AZ", "85001"),
    ("PHILADELPHIA", "PA", "19101"), ("SAN ANTONIO", "TX", "78201"),
    ("DALLAS", "TX", "75201"), ("AUSTIN", "TX", "73301"),
    ("JACKSONVILLE", "FL", "32099"), ("COLUMBUS", "OH", "43004"),
    ("INDIANAPOLIS", "IN", "46201"), ("CHARLOTTE", "NC", "28201"),
    ("SEATTLE", "WA", "98101"), ("DENVER", "CO", "80201"),
    ("BOSTON", "MA", "02101"), ("NASHVILLE", "TN", "37201"),
    ("PORTLAND", "OR", "97201"), ("LAS VEGAS", "NV", "89101"),
    ("WESTLAKE", "TX", "76262"), ("LONE TREE", "CO", "80124"),
    ("LAKE MARY", "FL", "32746"), ("MENLO PARK", "CA", "94025"),
]

STOCK_SYMBOLS = [
    "AAPL", "GOOG", "MSFT", "AMZN", "TSLA", "NVDA", "META",
    "NFLX", "AMD", "INTC", "AVGO", "CRM", "ORCL", "ADBE",
    "PYPL", "SQ", "UBER", "COIN", "HOOD", "SOFI", "MARA",
    "V", "MA", "JPM", "BAC", "GS", "WFC", "C", "MS",
]

STOCK_NAMES = [
    "Alphabet Inc Class C", "Apple Inc", "Microsoft Corp",
    "Amazon.com Inc", "Tesla Inc", "NVIDIA Corp", "Meta Platforms Inc",
    "Netflix Inc", "Advanced Micro Devices", "Intel Corp",
    "Broadcom Inc", "Salesforce Inc", "Visa Inc", "Mastercard Inc",
    "JPMorgan Chase & Co", "Bank of America Corp", "Goldman Sachs Group",
]

CUSIPS = [
    "02079K107", "037833100", "594918104", "023135106",
    "88160R101", "67066G104", "30303M102", "64110L106",
    "78433H675", "007903107", "46625H100", "17275R102",
    "92826C839", "585055106", "459200101", "166764100",
]

TAX_FORMS = [
    "Form 1099", "Form 1099-B", "Form 1099-DIV", "Form 1099-INT",
    "Form 1099-MISC", "Form 1099-R", "Form 1099-NEC",
    "Form 1040", "Form W-2", "Form W-9", "Form 8949",
    "Schedule B", "Schedule D", "Form 1099-K",
]

IRS_BOXES = [
    "Box 1a", "Box 1b", "Box 1c", "Box 1d", "Box 1e", "Box 1f",
    "Box 2a", "Box 2b", "Box 2c", "Box 2d", "Box 2e", "Box 2f",
    "Box 3", "Box 4", "Box 5", "Box 6", "Box 7", "Box 8",
    "Box 9", "Box 10", "Box 11", "Box 12", "Box 13", "Box 14",
    "Box 15", "Box 16",
]

FEDERAL_AGENCIES = ["IRS", "Internal Revenue Service", "FINRA", "FDIC", "SEC", "SIPC"]

MONTHS_FULL = [
    "January", "February", "March", "April", "May", "June",
    "July", "August", "September", "October", "November", "December",
]

PHONE_PREFIXES = ["1-800", "1-888", "1-877", "1-866", "800", "888", "877", "866"]


def _tokenize(text: str) -> List[str]:
    """Simple whitespace + punctuation tokenizer for BIO tagging."""
    import re
    raw_tokens = text.split()
    tokens = []
    for tok in raw_tokens:
        m = re.match(r'^([(\["\']*)(.+)$', tok)
        if m and m.group(1):
            tokens.extend(list(m.group(1)))
            tok = m.group(2)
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
    source: str = "synthetic_financial_documents",
) -> Dict:
    """Create a BIO-tagged sample from text and entity annotations."""
    tokens = _tokenize(text)
    labels = ["O"] * len(tokens)

    for entity_text, label in entities:
        entity_tokens = _tokenize(entity_text)
        if not entity_tokens:
            continue
        ent_lower = [t.lower() for t in entity_tokens]
        for i in range(len(tokens) - len(entity_tokens) + 1):
            window = [t.lower() for t in tokens[i:i + len(entity_tokens)]]
            if window == ent_lower and labels[i] == "O":
                labels[i] = f"B-{label}"
                for j in range(1, len(entity_tokens)):
                    labels[i + j] = f"I-{label}"
                break

    return {"tokens": tokens, "labels": labels, "source": source}


# ─────────────────────────────────────────────────
# Amount generators
# ─────────────────────────────────────────────────

def _rand_amount(rng: random.Random, low: float = 0.0, high: float = 999999.99) -> str:
    """Generate a random dollar amount string."""
    val = round(rng.uniform(low, high), 2)
    if val >= 1000:
        return f"{val:,.2f}"
    return f"{val:.2f}"


def _rand_dollar(rng: random.Random, low: float = 0.0, high: float = 999999.99) -> str:
    """Generate $X,XXX.XX format."""
    return "$" + _rand_amount(rng, low, high)


def _rand_date_iso(rng: random.Random) -> str:
    y = rng.choice([2023, 2024, 2025, 2026])
    m = rng.randint(1, 12)
    d = rng.randint(1, 28)
    return f"{y}-{m:02d}-{d:02d}"


def _rand_date_short(rng: random.Random) -> str:
    m = rng.randint(1, 12)
    d = rng.randint(1, 28)
    if rng.random() < 0.5:
        y = rng.choice([24, 25, 26])
        return f"{m:02d}/{d:02d}/{y:02d}"
    else:
        y = rng.choice([2023, 2024, 2025, 2026])
        return f"{m:02d}/{d:02d}/{y}"


def _rand_date_full(rng: random.Random) -> str:
    month = rng.choice(MONTHS_FULL)
    d = rng.randint(1, 28)
    y = rng.choice([2023, 2024, 2025, 2026])
    if rng.random() < 0.5:
        return f"{month} {d}, {y}"
    return f"{month} {d} , {y}"


def _rand_phone(rng: random.Random) -> str:
    prefix = rng.choice(PHONE_PREFIXES)
    mid = rng.randint(200, 999)
    end = rng.randint(1000, 9999)
    return f"{prefix}-{mid}-{end}"


def _rand_ssn_masked(rng: random.Random) -> str:
    last4 = rng.randint(1000, 9999)
    return f"XXX-XX-{last4}"


def _rand_ein(rng: random.Random) -> str:
    prefix = rng.randint(10, 99)
    suffix = rng.randint(1000000, 9999999)
    return f"{prefix}-{suffix}"


def _rand_cusip(rng: random.Random) -> str:
    return rng.choice(CUSIPS)


# ─────────────────────────────────────────────────
# Category generators
# ─────────────────────────────────────────────────

def _gen_money_sentences(rng: random.Random, count: int) -> List[Dict]:
    """Dollar amounts in financial document context."""
    templates = [
        "Total ordinary dividends : {amt} .",
        "Federal income tax withheld : {amt} .",
        "The account balance was {damt} as of {date} .",
        "Gross proceeds of {damt} were reported for tax year 2025 .",
        "{box} shows {amt} in qualified dividends .",
        "Net realized gain ( loss ) : {damt} .",
        "Cost or other basis : {amt} .",
        "Accrued market discount : {amt} .",
        "Total capital gain distributions : {damt} .",
        "You received {damt} in interest income during the period .",
        "Wash sale loss disallowed : {amt} .",
        "{org} reported {damt} in nondividend distributions .",
        "Aggregate profit or loss : {amt} .",
        "The closing value of your account was {damt} on {date} .",
        "Foreign tax paid : {amt} .",
        "Section 199A dividends : {damt} .",
        "Exempt-interest dividends : {amt} .",
        "Market value : {damt} .",
        "Beginning balance : {damt} . Ending balance : {damt2} .",
        "Dividend reinvestment : {damt} on {date} .",
    ]
    samples = []
    for _ in range(count):
        amt = _rand_amount(rng)
        damt = _rand_dollar(rng)
        damt2 = _rand_dollar(rng)
        date = _rand_date_short(rng)
        box = rng.choice(IRS_BOXES)
        org = rng.choice(BROKERAGES)
        tmpl = rng.choice(templates)
        text = tmpl.format(amt=amt, damt=damt, damt2=damt2, date=date, box=box, org=org)
        entities = [
            (amt, "MONEY"), (damt, "MONEY"), (damt2, "MONEY"),
            (date, "DATE"), (box, "form_field"), (org, "ORG"),
        ]
        entities = [(e, l) for e, l in entities if e in text]
        samples.append(_create_bio_sample(text, entities))
    return samples


def _gen_date_sentences(rng: random.Random, count: int) -> List[Dict]:
    """Dates in all formats within financial document context."""
    templates_iso = [
        "Transaction date : {date} . Settlement date : {date2} .",
        "Date acquired : {date} . Date sold : {date2} .",
        "As of {date} , the portfolio value was {damt} .",
        "The dividend was paid on {date} for record date {date2} .",
        "Trade executed on {date} at market price .",
    ]
    templates_short = [
        "Date acquired : {date} . Date sold or disposed : {date2} .",
        "Statement period : {date} to {date2} .",
        "Dividend paid on {date} . Ex-dividend date : {date2} .",
        "Settlement date : {date} . Trade date : {date2} .",
        "The payment of {damt} was processed on {date} .",
        "Purchased 10 shares on {date} at {damt} per share .",
        "Record date : {date} . Payment date : {date2} .",
        "Sold on {date} . Proceeds : {damt} .",
        "{date} - Dividend reinvestment : {damt} .",
        "Activity for {date} through {date2} .",
    ]
    templates_full = [
        "This statement covers the period ending {date} .",
        "Sincerely , {org} . Prepared {date} .",
        "As of {date} , your account balance was {damt} .",
        "Form 1099 for the calendar year ending {date} .",
        "Report generated on {date} by {org} .",
        "The merger was completed on {date} .",
        "{org} prepared this statement on {date} .",
        "Interest accrued from {date} to {date2} .",
        "Sincerely , Tax Department . Date : {date} .",
        "You must file by {date} to avoid penalties .",
    ]
    samples = []
    per_format = count // 3

    # ISO dates
    for _ in range(per_format):
        date = _rand_date_iso(rng)
        date2 = _rand_date_iso(rng)
        damt = _rand_dollar(rng)
        tmpl = rng.choice(templates_iso)
        text = tmpl.format(date=date, date2=date2, damt=damt)
        entities = [(date, "DATE"), (date2, "DATE"), (damt, "MONEY")]
        entities = [(e, l) for e, l in entities if e in text]
        samples.append(_create_bio_sample(text, entities))

    # Short dates
    for _ in range(per_format):
        date = _rand_date_short(rng)
        date2 = _rand_date_short(rng)
        damt = _rand_dollar(rng)
        org = rng.choice(BROKERAGES)
        tmpl = rng.choice(templates_short)
        text = tmpl.format(date=date, date2=date2, damt=damt, org=org)
        entities = [(date, "DATE"), (date2, "DATE"), (damt, "MONEY"), (org, "ORG")]
        entities = [(e, l) for e, l in entities if e in text]
        samples.append(_create_bio_sample(text, entities))

    # Full dates
    for _ in range(count - 2 * per_format):
        date = _rand_date_full(rng)
        date2 = _rand_date_full(rng)
        damt = _rand_dollar(rng)
        org = rng.choice(BROKERAGES + BANKS)
        tmpl = rng.choice(templates_full)
        text = tmpl.format(date=date, date2=date2, damt=damt, org=org)
        entities = [(date, "DATE"), (date2, "DATE"), (damt, "MONEY"), (org, "ORG")]
        entities = [(e, l) for e, l in entities if e in text]
        samples.append(_create_bio_sample(text, entities))

    return samples


def _gen_phone_sentences(rng: random.Random, count: int) -> List[Dict]:
    """Phone numbers in financial document context."""
    templates = [
        "For questions , call {phone} .",
        "Contact us at {phone} , available 24 hours a day .",
        "Call {phone} to speak with a tax advisor .",
        "{org} customer service : {phone} .",
        "For account inquiries , please call {phone} .",
        "If you have questions about this form , contact {agency} at {phone} .",
        "Telephone : {phone} . Fax : {phone2} .",
        "Call {phone} or visit our website for more information .",
        "To report discrepancies , contact {org} at {phone} .",
        "Customer support is available at {phone} Monday through Friday .",
    ]
    samples = []
    for _ in range(count):
        phone = _rand_phone(rng)
        phone2 = _rand_phone(rng)
        org = rng.choice(BROKERAGES + BANKS)
        agency = rng.choice(FEDERAL_AGENCIES)
        tmpl = rng.choice(templates)
        text = tmpl.format(phone=phone, phone2=phone2, org=org, agency=agency)
        entities = [
            (phone, "phone_number"), (phone2, "phone_number"),
            (org, "ORG"), (agency, "federal_agency"),
        ]
        entities = [(e, l) for e, l in entities if e in text]
        samples.append(_create_bio_sample(text, entities))
    return samples


def _gen_ssn_ein_sentences(rng: random.Random, count: int) -> List[Dict]:
    """SSN and EIN in financial document context."""
    templates = [
        "Payer 's TIN : {ein} .",
        "Recipient 's identification number : {ssn} .",
        "PAYER 'S federal identification number ( TIN ) : {ein} .",
        "RECIPIENT 'S identification number : {ssn} .",
        "{org} . EIN : {ein} .",
        "Your Social Security number : {ssn} .",
        "Taxpayer identification number : {ein} . Account number : {acct} .",
        "SSN : {ssn} . Name : {person} .",
        "{org} ( EIN {ein} ) is the payer of record .",
        "Employer identification number : {ein} .",
        "Payer : {org} ( {ein} ) . Recipient : {person} ( {ssn} ) .",
        "TIN : {ein} . Address : {city} , {state} {zip} .",
    ]
    samples = []
    for _ in range(count):
        ssn = _rand_ssn_masked(rng)
        ein = _rand_ein(rng)
        org = rng.choice(BROKERAGES + BANKS)
        person = rng.choice(PERSONS)
        city, state, zipcode = rng.choice(CITIES_STATES)
        acct = f"{rng.randint(1000, 9999)}-{rng.randint(1000, 9999)}"
        tmpl = rng.choice(templates)
        text = tmpl.format(
            ssn=ssn, ein=ein, org=org, person=person,
            city=city, state=state, zip=zipcode, acct=acct,
        )
        entities = [
            (ssn, "ssn_pattern"), (ein, "ein_pattern"),
            (org, "ORG"), (person, "PERSON"),
            (city, "GPE"), (zipcode, "zip_code"),
        ]
        entities = [(e, l) for e, l in entities if e in text]
        samples.append(_create_bio_sample(text, entities))
    return samples


def _gen_box_ref_sentences(rng: random.Random, count: int) -> List[Dict]:
    """IRS box references in financial document context."""
    box_descriptions = [
        "total ordinary dividends", "qualified dividends",
        "total capital gain distributions", "unrecaptured Section 1250 gain",
        "nondividend distributions", "federal income tax withheld",
        "foreign tax paid", "cash liquidation distributions",
        "noncash liquidation distributions", "exempt-interest dividends",
        "specified private activity bond interest dividends",
        "investment expenses", "gross proceeds", "cost or other basis",
        "wash sale loss disallowed", "market discount",
        "accrued market discount", "federal income tax withheld",
    ]
    templates = [
        "{box} : {amt} . {desc} .",
        "See {box} for {desc} .",
        "{box} shows {amt} in {desc} .",
        "Report the amount in {box} on your {form} .",
        "The amount in {box} ( {desc} ) is {amt} .",
        "If {box} is blank , no {desc} were reported .",
        "{box} and {box2} represent your {desc} .",
        "Enter the total from {box} on line 3a of {form} .",
        "{box} - {desc} : {amt} . {box2} - federal income tax withheld : {amt2} .",
        "The amount reported in {box} includes {amt} of {desc} .",
    ]
    samples = []
    for _ in range(count):
        box = rng.choice(IRS_BOXES)
        box2 = rng.choice(IRS_BOXES)
        amt = _rand_amount(rng, 0, 50000)
        amt2 = _rand_amount(rng, 0, 10000)
        desc = rng.choice(box_descriptions)
        form = rng.choice(TAX_FORMS[:4])
        tmpl = rng.choice(templates)
        text = tmpl.format(box=box, box2=box2, amt=amt, amt2=amt2, desc=desc, form=form)
        entities = [
            (box, "form_field"), (box2, "form_field"),
            (amt, "MONEY"), (amt2, "MONEY"),
            (form, "tax_form"),
        ]
        entities = [(e, l) for e, l in entities if e in text]
        samples.append(_create_bio_sample(text, entities))
    return samples


def _gen_cusip_sentences(rng: random.Random, count: int) -> List[Dict]:
    """CUSIP and security identifiers in context."""
    templates = [
        "CUSIP : {cusip} . {stock_name} .",
        "{symbol} / CUSIP {cusip} . Shares : {qty} . Proceeds : {damt} .",
        "Security : {stock_name} ( {symbol} ) . CUSIP {cusip} .",
        "{cusip} - {stock_name} . Quantity sold : {qty} .",
        "CUSIP number : {cusip} . Description : {stock_name} .",
        "{org} reports the following for CUSIP {cusip} .",
        "Sold {qty} shares of {symbol} ( CUSIP {cusip} ) for {damt} .",
        "{stock_name} . Symbol : {symbol} . CUSIP : {cusip} . Proceeds : {damt} .",
        "The security identified by CUSIP {cusip} had dividends of {damt} .",
        "CUSIP {cusip} . {box} : {amt} .",
    ]
    samples = []
    for _ in range(count):
        cusip = _rand_cusip(rng)
        idx = rng.randint(0, min(len(STOCK_SYMBOLS), len(STOCK_NAMES)) - 1)
        symbol = STOCK_SYMBOLS[idx]
        stock_name = STOCK_NAMES[idx % len(STOCK_NAMES)]
        qty = str(rng.randint(1, 500))
        damt = _rand_dollar(rng, 100, 500000)
        amt = _rand_amount(rng, 0, 50000)
        org = rng.choice(BROKERAGES)
        box = rng.choice(IRS_BOXES[:8])
        tmpl = rng.choice(templates)
        text = tmpl.format(
            cusip=cusip, symbol=symbol, stock_name=stock_name,
            qty=qty, damt=damt, amt=amt, org=org, box=box,
        )
        entities = [
            (cusip, "security_identifier"), (symbol, "stock_ticker"),
            (stock_name, "ORG"), (damt, "MONEY"), (amt, "MONEY"),
            (org, "ORG"), (box, "form_field"),
        ]
        entities = [(e, l) for e, l in entities if e in text]
        samples.append(_create_bio_sample(text, entities))
    return samples


def _gen_account_statement_sentences(rng: random.Random, count: int) -> List[Dict]:
    """Account statement header and summary sentences."""
    templates = [
        "{person} . {city} , {state} {zip} . Account ending {acct} .",
        "Account statement for {person} . Period : {date} to {date2} .",
        "{org} . {city} , {state} {zip} . Phone : {phone} .",
        "Account number : {acct} . Account holder : {person} .",
        "{org} account statement . {person} . Statement date : {date} .",
        "Total account value as of {date} : {damt} . {org} .",
        "Your {org} account ending in {acct} had a balance of {damt} on {date} .",
        "{person} . Account : {acct} . {city} , {state} {zip} .",
        "Brokerage account summary for {person} . Period ending {date} .",
        "Previous balance : {damt} . Current balance : {damt2} . As of {date} .",
        "{org} . Member {agency} and {agency2} .",
        "Account activity for {person} from {date} to {date2} . {org} .",
    ]
    samples = []
    for _ in range(count):
        person = rng.choice(PERSONS)
        city, state, zipcode = rng.choice(CITIES_STATES)
        org = rng.choice(BROKERAGES + BANKS)
        acct = str(rng.randint(1000, 9999))
        date = _rand_date_short(rng)
        date2 = _rand_date_short(rng)
        damt = _rand_dollar(rng, 1000, 999999)
        damt2 = _rand_dollar(rng, 1000, 999999)
        phone = _rand_phone(rng)
        agency = rng.choice(FEDERAL_AGENCIES[:3])
        agency2 = rng.choice(FEDERAL_AGENCIES[3:])
        tmpl = rng.choice(templates)
        text = tmpl.format(
            person=person, city=city, state=state, zip=zipcode,
            org=org, acct=acct, date=date, date2=date2,
            damt=damt, damt2=damt2, phone=phone,
            agency=agency, agency2=agency2,
        )
        entities = [
            (person, "PERSON"), (city, "GPE"), (zipcode, "zip_code"),
            (org, "ORG"), (date, "DATE"), (date2, "DATE"),
            (damt, "MONEY"), (damt2, "MONEY"), (phone, "phone_number"),
            (agency, "federal_agency"), (agency2, "federal_agency"),
        ]
        entities = [(e, l) for e, l in entities if e in text]
        samples.append(_create_bio_sample(text, entities))
    return samples


def _gen_1099_form_sentences(rng: random.Random, count: int) -> List[Dict]:
    """1099 form specific sentences combining multiple entity types."""
    templates = [
        "{form} . Payer : {org} ( {ein} ) . Recipient : {person} ( {ssn} ) .",
        "Copy B of {form} . For recipient 's records . Tax year 2025 .",
        "{agency} . Department of the Treasury . {form} .",
        "{form} . {box} : {amt} . {box2} : {amt2} . {box3} : {amt3} .",
        "This is important tax information and is being furnished to {agency} .",
        "CORRECTED ( if checked ) . {form} . OMB No . 1545-0715 .",
        "For calendar year 2025 . {form} . {org} .",
        "File this form with your {form2} . See instructions on back .",
        "Payer : {org} . {city} , {state} {zip} . TIN : {ein} .",
        "2025 {form} . Proceeds from Broker and Barter Exchange Transactions .",
        "{form} . Dividends and Distributions . Copy A for {agency} .",
        "Report these amounts on your {form2} . Consult your tax advisor .",
    ]
    samples = []
    for _ in range(count):
        form = rng.choice(TAX_FORMS[:7])
        form2 = rng.choice(TAX_FORMS[7:11])
        org = rng.choice(BROKERAGES)
        ein = _rand_ein(rng)
        person = rng.choice(PERSONS)
        ssn = _rand_ssn_masked(rng)
        agency = rng.choice(FEDERAL_AGENCIES[:2])
        box = rng.choice(IRS_BOXES[:6])
        box2 = rng.choice(IRS_BOXES[6:12])
        box3 = rng.choice(IRS_BOXES[12:])
        amt = _rand_amount(rng, 0, 50000)
        amt2 = _rand_amount(rng, 0, 10000)
        amt3 = _rand_amount(rng, 0, 5000)
        city, state, zipcode = rng.choice(CITIES_STATES)
        tmpl = rng.choice(templates)
        text = tmpl.format(
            form=form, form2=form2, org=org, ein=ein, person=person,
            ssn=ssn, agency=agency, box=box, box2=box2, box3=box3,
            amt=amt, amt2=amt2, amt3=amt3, city=city, state=state, zip=zipcode,
        )
        entities = [
            (form, "tax_form"), (form2, "tax_form"), (org, "ORG"),
            (ein, "ein_pattern"), (person, "PERSON"), (ssn, "ssn_pattern"),
            (agency, "federal_agency"), (box, "form_field"), (box2, "form_field"),
            (box3, "form_field"), (amt, "MONEY"), (amt2, "MONEY"), (amt3, "MONEY"),
            (city, "GPE"), (zipcode, "zip_code"),
        ]
        entities = [(e, l) for e, l in entities if e in text]
        samples.append(_create_bio_sample(text, entities))
    return samples


def _gen_brokerage_transaction_sentences(rng: random.Random, count: int) -> List[Dict]:
    """Brokerage transaction lines."""
    templates = [
        "{symbol} . Bought {qty} shares on {date} at {damt} per share .",
        "Sold {qty} shares of {stock_name} ( {symbol} ) on {date} for {damt} .",
        "{date} . {symbol} . Buy . {qty} shares . {damt} . CUSIP {cusip} .",
        "Dividend : {symbol} . {damt} . Payment date : {date} .",
        "{stock_name} . {date} acquired . {date2} sold . Proceeds : {damt} . Cost basis : {damt2} .",
        "{symbol} . {qty} shares . Date acquired : {date} . Date sold : {date2} .",
        "Gain ( loss ) on {symbol} : {damt} . Short-term . Reported on {form} .",
        "{date} . Reinvested dividend of {damt} in {symbol} .",
        "{stock_name} ( {symbol} ) . CUSIP : {cusip} . {box} : {damt} .",
        "Closing price of {symbol} on {date} : {damt} per share .",
    ]
    samples = []
    for _ in range(count):
        idx = rng.randint(0, min(len(STOCK_SYMBOLS), len(STOCK_NAMES)) - 1)
        symbol = STOCK_SYMBOLS[idx]
        stock_name = STOCK_NAMES[idx % len(STOCK_NAMES)]
        qty = str(rng.randint(1, 500))
        date = _rand_date_short(rng)
        date2 = _rand_date_short(rng)
        damt = _rand_dollar(rng, 10, 500000)
        damt2 = _rand_dollar(rng, 10, 500000)
        cusip = _rand_cusip(rng)
        form = rng.choice(TAX_FORMS[:4])
        box = rng.choice(IRS_BOXES[:8])
        tmpl = rng.choice(templates)
        text = tmpl.format(
            symbol=symbol, stock_name=stock_name, qty=qty,
            date=date, date2=date2, damt=damt, damt2=damt2,
            cusip=cusip, form=form, box=box,
        )
        entities = [
            (symbol, "stock_ticker"), (stock_name, "ORG"),
            (date, "DATE"), (date2, "DATE"),
            (damt, "MONEY"), (damt2, "MONEY"),
            (cusip, "security_identifier"), (form, "tax_form"),
            (box, "form_field"),
        ]
        entities = [(e, l) for e, l in entities if e in text]
        samples.append(_create_bio_sample(text, entities))
    return samples


def _gen_tax_instruction_sentences(rng: random.Random, count: int) -> List[Dict]:
    """Tax instruction/regulatory language with mixed entities."""
    templates = [
        "You must report {box} amounts on {form} . Contact {agency} at {phone} for assistance .",
        "Under {compliance} , {org} is required to report {box} to {agency} .",
        "If the amount in {box} exceeds {damt} , you may owe additional tax .",
        "Consult your tax advisor or call {phone} if you have questions about {form} .",
        "{agency} requires that backup withholding of 28% be applied if no TIN is provided .",
        "The recipient must furnish a correct TIN to {org} by filing {form} .",
        "For more information , see the {form} instructions or call {agency} at {phone} .",
        "Report the gain or loss from {box} on your {form} . See {form2} instructions .",
        "{org} will furnish a copy of this {form} to {agency} on or before {date} .",
        "If this form is incorrect or has been issued in error , contact {org} at {phone} .",
        "You are not required to file an information return if the total is less than {damt} .",
        "Under penalty of perjury , {person} certifies the TIN {ein} is correct .",
    ]
    compliance_terms = ["FATCA", "KYC", "AML", "Dodd-Frank", "Sarbanes-Oxley"]
    samples = []
    for _ in range(count):
        box = rng.choice(IRS_BOXES)
        form = rng.choice(TAX_FORMS[:7])
        form2 = rng.choice(TAX_FORMS[7:])
        agency = rng.choice(FEDERAL_AGENCIES[:2])
        phone = _rand_phone(rng)
        org = rng.choice(BROKERAGES + BANKS)
        damt = _rand_dollar(rng, 100, 100000)
        compliance = rng.choice(compliance_terms)
        person = rng.choice(PERSONS)
        ein = _rand_ein(rng)
        date = _rand_date_full(rng)
        tmpl = rng.choice(templates)
        text = tmpl.format(
            box=box, form=form, form2=form2, agency=agency,
            phone=phone, org=org, damt=damt, compliance=compliance,
            person=person, ein=ein, date=date,
        )
        entities = [
            (box, "form_field"), (form, "tax_form"), (form2, "tax_form"),
            (agency, "federal_agency"), (phone, "phone_number"),
            (org, "ORG"), (damt, "MONEY"), (compliance, "compliance_term"),
            (person, "PERSON"), (ein, "ein_pattern"), (date, "DATE"),
        ]
        entities = [(e, l) for e, l in entities if e in text]
        samples.append(_create_bio_sample(text, entities))
    return samples


def generate_financial_document_synthetic(
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    target_count: int = 5000,
    seed: int = 42,
) -> Path:
    """Generate synthetic financial document training data."""
    rng = random.Random(seed)
    output_dir.mkdir(parents=True, exist_ok=True)

    per_cat = target_count // 10
    remainder = target_count - per_cat * 10

    logger.info(f"Generating ~{target_count} synthetic financial document sentences...")
    all_samples: List[Dict] = []

    generators = [
        ("money_amounts", _gen_money_sentences, per_cat + (1 if remainder > 0 else 0)),
        ("dates_all_formats", _gen_date_sentences, per_cat + (1 if remainder > 1 else 0)),
        ("phone_numbers", _gen_phone_sentences, per_cat + (1 if remainder > 2 else 0)),
        ("ssn_ein", _gen_ssn_ein_sentences, per_cat + (1 if remainder > 3 else 0)),
        ("box_references", _gen_box_ref_sentences, per_cat + (1 if remainder > 4 else 0)),
        ("cusip_identifiers", _gen_cusip_sentences, per_cat + (1 if remainder > 5 else 0)),
        ("account_statements", _gen_account_statement_sentences, per_cat + (1 if remainder > 6 else 0)),
        ("1099_forms", _gen_1099_form_sentences, per_cat + (1 if remainder > 7 else 0)),
        ("brokerage_transactions", _gen_brokerage_transaction_sentences, per_cat + (1 if remainder > 8 else 0)),
        ("tax_instructions", _gen_tax_instruction_sentences, per_cat),
    ]

    for name, gen_fn, count in generators:
        samples = gen_fn(rng, count)
        all_samples.extend(samples)
        logger.info(f"  {name}: {len(samples)} sentences")

    rng.shuffle(all_samples)

    output_path = output_dir / "synthetic_financial_documents.jsonl"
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

    logger.info(f"\n=== Synthetic Financial Document Data Summary ===")
    logger.info(f"  Total sentences: {len(all_samples)}")
    logger.info(f"  Output: {output_path}")
    logger.info(f"  Entity tag distribution:")
    for tag, count in sorted(label_counts.items(), key=lambda x: -x[1]):
        logger.info(f"    {tag}: {count}")

    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate synthetic financial document NER training data"
    )
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--count", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    generate_financial_document_synthetic(args.output_dir, args.count, args.seed)


if __name__ == "__main__":
    main()
