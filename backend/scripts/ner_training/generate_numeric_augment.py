"""
Generate synthetic DATE, CARDINAL, and ORDINAL training examples.

Produces BIO-tagged JSONL sentences with diverse real-world patterns for:
- DATE: calendar dates, relative dates, decades, fiscal periods, ranges
- CARDINAL: counts, measurements, statistics, population, quantities
- ORDINAL: rankings, positions, editions, sequential ordering

Sentences mix numeric entities with PERSON/ORG/GPE to teach the model
to differentiate in context (Wikipedia/news-style text).

Usage:
    python -m backend.scripts.ner_training.generate_numeric_augment \
        [--output-dir DIR] [--count N] [--seed S]
"""

import argparse
import json
import random
from pathlib import Path
from typing import Dict, List, Tuple

DEFAULT_OUTPUT_DIR = Path(__file__).parent / "data" / "mapped"

# ─────────────────────────────────────────────────
# Template pools for diverse patterns
# ─────────────────────────────────────────────────

MONTHS = [
    "January", "February", "March", "April", "May", "June",
    "July", "August", "September", "October", "November", "December",
]
MONTH_ABBRS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]

DAYS_ORDINAL = [
    "1st", "2nd", "3rd", "4th", "5th", "6th", "7th", "8th", "9th", "10th",
    "11th", "12th", "13th", "14th", "15th", "16th", "17th", "18th", "19th", "20th",
    "21st", "22nd", "23rd", "24th", "25th", "26th", "27th", "28th", "29th", "30th", "31st",
]

YEARS = [str(y) for y in range(1900, 2027)]
DECADES = ["the 1920s", "the 1930s", "the 1940s", "the 1950s", "the 1960s",
           "the 1970s", "the 1980s", "the 1990s", "the 2000s", "the 2010s", "the 2020s"]
CENTURIES = ["the 18th century", "the 19th century", "the 20th century", "the 21st century",
             "the 15th century", "the 16th century", "the 17th century"]

RELATIVE_DATES = [
    "last year", "next year", "last month", "next month",
    "last week", "yesterday", "today", "tomorrow",
    "this year", "this month", "this week",
    "two years ago", "three years ago", "five years ago",
    "a decade ago", "several years ago",
]

SEASONS = ["spring", "summer", "autumn", "fall", "winter"]

WEEKDAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]

PERSONS = [
    "Albert Einstein", "Marie Curie", "Isaac Newton", "Charles Darwin",
    "Nikola Tesla", "Leonardo da Vinci", "Mahatma Gandhi", "Nelson Mandela",
    "Abraham Lincoln", "Winston Churchill", "Queen Elizabeth", "Napoleon Bonaparte",
    "Alexander Hamilton", "Benjamin Franklin", "Thomas Edison", "Mark Twain",
    "George Washington", "Martin Luther King", "Rosa Parks", "Amelia Earhart",
    "Barack Obama", "Angela Merkel", "Elon Musk", "Steve Jobs",
    "Bill Gates", "Jeff Bezos", "Oprah Winfrey", "Warren Buffett",
]

ORGS = [
    "Google", "Microsoft", "Apple", "Amazon", "NASA",
    "the United Nations", "the World Bank", "the European Union",
    "Harvard University", "Stanford University", "MIT",
    "the Red Cross", "the FBI", "the WHO",
    "Toyota", "Samsung", "Tesla", "SpaceX",
    "Goldman Sachs", "JPMorgan Chase", "the Federal Reserve",
]

GPES = [
    "New York", "London", "Tokyo", "Paris", "Berlin",
    "Sydney", "Mumbai", "Beijing", "Moscow", "Cairo",
    "Los Angeles", "Chicago", "Toronto", "Singapore", "Dubai",
    "Brazil", "Germany", "India", "China", "Japan",
    "Australia", "France", "Canada", "Mexico", "Egypt",
    "the United States", "the United Kingdom", "South Korea",
]

ORDINALS_WORD = [
    "first", "second", "third", "fourth", "fifth",
    "sixth", "seventh", "eighth", "ninth", "tenth",
    "eleventh", "twelfth", "thirteenth", "fourteenth", "fifteenth",
    "twentieth", "thirtieth", "fiftieth", "hundredth",
]

ORDINALS_NUM = [
    "1st", "2nd", "3rd", "4th", "5th", "6th", "7th", "8th", "9th", "10th",
    "11th", "12th", "13th", "14th", "15th", "16th", "17th", "18th", "19th", "20th",
    "21st", "22nd", "23rd", "24th", "25th", "30th", "40th", "50th", "100th",
]

CARDINAL_WORDS = [
    "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
    "eleven", "twelve", "thirteen", "fifteen", "twenty", "thirty", "fifty", "hundred",
    "thousand", "million", "billion",
]

CARDINAL_NUMS_SMALL = [str(n) for n in range(1, 100)]
CARDINAL_NUMS_MEDIUM = [str(n) for n in [100, 150, 200, 250, 300, 400, 500, 750, 1000, 1500, 2000, 5000, 10000]]
CARDINAL_NUMS_LARGE = [
    "1.5 million", "2 million", "3.7 million", "10 million", "50 million",
    "100 million", "1 billion", "3.5 billion", "7.8 billion",
    "1.2 trillion", "2.5 trillion",
]
CARDINAL_COMPOUND = [
    "two million", "three billion", "five hundred", "ten thousand",
    "twenty thousand", "fifty million", "three hundred",
    "seven hundred", "four thousand", "six million",
]


def _bio(tokens: List[str], entities: List[Tuple[int, int, str]]) -> Dict:
    """Build a BIO-tagged sample from tokens and (start_idx, end_idx, label) spans."""
    labels = ["O"] * len(tokens)
    for start, end, label in entities:
        if start >= len(tokens) or end > len(tokens):
            continue
        labels[start] = f"B-{label}"
        for i in range(start + 1, end):
            labels[i] = f"I-{label}"
    return {"tokens": tokens, "labels": labels, "source": "numeric_augment"}


# ─────────────────────────────────────────────────
# DATE generators
# ─────────────────────────────────────────────────

def _gen_date_full_calendar(rng: random.Random) -> Dict:
    """'January 15 , 2024' or 'March 3 , 1998'"""
    month = rng.choice(MONTHS)
    day = str(rng.randint(1, 28))
    year = rng.choice(YEARS[-50:])
    person = rng.choice(PERSONS)
    p_tokens = person.split()

    templates = [
        # "On January 15, 2024, Albert Einstein published his paper."
        lambda: (
            ["On"] + [month, day, ",", year, ","] + p_tokens + ["published", "a", "paper", "."],
            [(1, 5, "DATE"), (6, 6 + len(p_tokens), "PERSON")],
        ),
        # "The event took place on March 3, 1998 in New York."
        lambda: (
            ["The", "event", "took", "place", "on"] + [month, day, ",", year] + ["in"] + rng.choice(GPES).split() + ["."],
            [(5, 9, "DATE"), (10, 10 + len(rng.choice(GPES).split()), "GPE")],
        ),
        # "Albert Einstein was born on January 15, 2024."
        lambda: (
            p_tokens + ["was", "born", "on"] + [month, day, ",", year, "."],
            [(0, len(p_tokens), "PERSON"), (len(p_tokens) + 3, len(p_tokens) + 7, "DATE")],
        ),
    ]
    tokens, ents = rng.choice(templates)()
    return _bio(tokens, ents)


def _gen_date_month_year(rng: random.Random) -> Dict:
    """'In September 2023, Google announced...'"""
    month = rng.choice(MONTHS)
    year = rng.choice(YEARS[-30:])
    org = rng.choice(ORGS)
    org_tokens = org.split()

    verbs = ["announced", "launched", "released", "reported", "opened", "acquired", "published"]
    objects = ["a new product", "its annual report", "record profits", "a major update",
               "a partnership deal", "its quarterly earnings", "expansion plans"]

    tokens = ["In", month, year, ","] + org_tokens + [rng.choice(verbs)] + rng.choice(objects).split() + ["."]
    ents = [
        (1, 3, "DATE"),
        (4, 4 + len(org_tokens), "ORG"),
    ]
    return _bio(tokens, ents)


def _gen_date_year_only(rng: random.Random) -> Dict:
    """'In 1969, NASA landed on the Moon.'"""
    year = rng.choice(YEARS)
    org = rng.choice(ORGS)
    org_tokens = org.split()
    gpe = rng.choice(GPES)
    gpe_tokens = gpe.split()

    templates = [
        # "In 1969, NASA landed on the Moon."
        lambda: (
            ["In", year, ","] + org_tokens + ["achieved", "a", "major", "milestone", "."],
            [(1, 2, "DATE"), (3, 3 + len(org_tokens), "ORG")],
        ),
        # "The city was founded in 1845."
        lambda: (
            gpe_tokens + ["was", "founded", "in", year, "."],
            [(0, len(gpe_tokens), "GPE"), (len(gpe_tokens) + 3, len(gpe_tokens) + 4, "DATE")],
        ),
        # "By 2025, the population had reached 10 million."
        lambda: (
            ["By", year, ",", "the", "population", "had", "reached"] +
            rng.choice(CARDINAL_NUMS_LARGE).split() + ["."],
            [(1, 2, "DATE"),
             (7, 7 + len(rng.choice(CARDINAL_NUMS_LARGE).split()), "CARDINAL")],
        ),
    ]
    tokens, ents = rng.choice(templates)()
    return _bio(tokens, ents)


def _gen_date_relative(rng: random.Random) -> Dict:
    """'Last year, the company reported revenue of $5 billion.'"""
    rel = rng.choice(RELATIVE_DATES)
    rel_tokens = rel.split()
    org = rng.choice(ORGS)
    org_tokens = org.split()

    templates = [
        lambda: (
            rel_tokens + [","] + org_tokens + ["expanded", "its", "operations", "."],
            [(0, len(rel_tokens), "DATE"), (len(rel_tokens) + 1, len(rel_tokens) + 1 + len(org_tokens), "ORG")],
        ),
        lambda: (
            ["The", "agreement", "was", "signed"] + rel_tokens + ["."],
            [(4, 4 + len(rel_tokens), "DATE")],
        ),
    ]
    tokens, ents = rng.choice(templates)()
    return _bio(tokens, ents)


def _gen_date_decade_century(rng: random.Random) -> Dict:
    """'During the 1990s, the internet transformed communication.'"""
    period = rng.choice(DECADES + CENTURIES)
    period_tokens = period.split()

    topics = [
        ["the", "internet", "transformed", "communication"],
        ["globalization", "accelerated", "rapidly"],
        ["major", "technological", "advances", "occurred"],
        ["the", "economy", "experienced", "rapid", "growth"],
        ["population", "growth", "slowed", "significantly"],
        ["scientific", "discoveries", "reshaped", "medicine"],
    ]

    tokens = ["During"] + period_tokens + [","] + rng.choice(topics) + ["."]
    ents = [(1, 1 + len(period_tokens), "DATE")]
    return _bio(tokens, ents)


def _gen_date_range(rng: random.Random) -> Dict:
    """'From 2010 to 2020, the population grew by 15%.'"""
    y1 = str(rng.randint(1950, 2020))
    y2 = str(int(y1) + rng.randint(5, 30))

    templates = [
        lambda: (
            ["From", y1, "to", y2, ",", "the", "population", "grew", "significantly", "."],
            [(1, 2, "DATE"), (3, 4, "DATE")],
        ),
        lambda: (
            ["Between", y1, "and", y2, ","] + rng.choice(ORGS).split() + ["doubled", "its", "revenue", "."],
            [(1, 2, "DATE"), (3, 4, "DATE"),
             (5, 5 + len(rng.choice(ORGS).split()), "ORG")],
        ),
    ]
    tokens, ents = rng.choice(templates)()
    return _bio(tokens, ents)


def _gen_date_weekday(rng: random.Random) -> Dict:
    """'On Tuesday, the president addressed the nation.'"""
    day = rng.choice(WEEKDAYS)
    person = rng.choice(PERSONS)
    p_tokens = person.split()

    tokens = ["On", day, ","] + p_tokens + ["delivered", "a", "speech", "."]
    ents = [(1, 2, "DATE"), (3, 3 + len(p_tokens), "PERSON")]
    return _bio(tokens, ents)


def _gen_date_season(rng: random.Random) -> Dict:
    """'In the spring of 2023, Google launched a new product.'"""
    season = rng.choice(SEASONS)
    year = rng.choice(YEARS[-20:])
    org = rng.choice(ORGS)
    org_tokens = org.split()

    tokens = (["In", "the", season, "of", year, ","] + org_tokens +
              ["launched", "a", "new", "initiative", "."])
    ents = [
        (2, 5, "DATE"),
        (6, 6 + len(org_tokens), "ORG"),
    ]
    return _bio(tokens, ents)


def _gen_date_fiscal(rng: random.Random) -> Dict:
    """'In Q3 2023, revenue increased by 15%.'"""
    quarter = rng.choice(["Q1", "Q2", "Q3", "Q4"])
    year = rng.choice(YEARS[-10:])
    pct = str(rng.randint(1, 50))

    tokens = ["In", quarter, year, ",", "revenue", "increased", "by", pct, "%", "."]
    ents = [(1, 3, "DATE"), (7, 9, "PERCENT")]
    return _bio(tokens, ents)


# ─────────────────────────────────────────────────
# CARDINAL generators
# ─────────────────────────────────────────────────

def _gen_cardinal_count(rng: random.Random) -> Dict:
    """'The company has 500 employees across 12 countries.'"""
    num1 = rng.choice(CARDINAL_NUMS_MEDIUM + CARDINAL_NUMS_SMALL)
    num2 = rng.choice(CARDINAL_NUMS_SMALL[:30])
    org = rng.choice(ORGS)
    org_tokens = org.split()

    templates = [
        lambda: (
            org_tokens + ["has", num1, "employees", "across", num2, "countries", "."],
            [(0, len(org_tokens), "ORG"),
             (len(org_tokens) + 1, len(org_tokens) + 2, "CARDINAL"),
             (len(org_tokens) + 4, len(org_tokens) + 5, "CARDINAL")],
        ),
        lambda: (
            ["There", "are", num1, "species", "of", "birds", "in"] + rng.choice(GPES).split() + ["."],
            [(2, 3, "CARDINAL"),
             (7, 7 + len(rng.choice(GPES).split()), "GPE")],
        ),
    ]
    tokens, ents = rng.choice(templates)()
    return _bio(tokens, ents)


def _gen_cardinal_large(rng: random.Random) -> Dict:
    """'The city has a population of 3.5 million people.'"""
    num = rng.choice(CARDINAL_NUMS_LARGE + CARDINAL_COMPOUND)
    num_tokens = num.split()
    gpe = rng.choice(GPES)
    gpe_tokens = gpe.split()

    templates = [
        lambda: (
            gpe_tokens + ["has", "a", "population", "of"] + num_tokens + ["people", "."],
            [(0, len(gpe_tokens), "GPE"),
             (len(gpe_tokens) + 4, len(gpe_tokens) + 4 + len(num_tokens), "CARDINAL")],
        ),
        lambda: (
            ["The", "company", "serves"] + num_tokens + ["customers", "worldwide", "."],
            [(3, 3 + len(num_tokens), "CARDINAL")],
        ),
        lambda: (
            ["Approximately"] + num_tokens + ["people", "attended", "the", "event", "."],
            [(1, 1 + len(num_tokens), "CARDINAL")],
        ),
    ]
    tokens, ents = rng.choice(templates)()
    return _bio(tokens, ents)


def _gen_cardinal_measurement(rng: random.Random) -> Dict:
    """'The bridge spans 1,200 meters across the river.'"""
    num = rng.choice(CARDINAL_NUMS_SMALL + CARDINAL_NUMS_MEDIUM)
    units = ["meters", "kilometers", "miles", "feet", "acres", "hectares",
             "square kilometers", "tons", "kilograms", "pounds"]
    unit = rng.choice(units)
    unit_tokens = unit.split()

    templates = [
        lambda: (
            ["The", "bridge", "spans", num] + unit_tokens + ["across", "the", "river", "."],
            [(3, 4, "CARDINAL")],
        ),
        lambda: (
            ["The", "area", "covers"] + [num] + unit_tokens + ["."],
            [(3, 4, "CARDINAL")],
        ),
        lambda: (
            ["At", num] + unit_tokens + [",", "it", "is", "the", "longest", "in"] + rng.choice(GPES).split() + ["."],
            [(1, 2, "CARDINAL"),
             (2 + len(unit_tokens) + 6, 2 + len(unit_tokens) + 6 + len(rng.choice(GPES).split()), "GPE")],
        ),
    ]
    tokens, ents = rng.choice(templates)()
    return _bio(tokens, ents)


def _gen_cardinal_word(rng: random.Random) -> Dict:
    """'Three of the five candidates were selected.'"""
    n1 = rng.choice(CARDINAL_WORDS[:10])
    n2 = rng.choice(CARDINAL_WORDS[:10])

    templates = [
        lambda: (
            [n1.capitalize(), "of", "the", n2, "candidates", "were", "selected", "."],
            [(0, 1, "CARDINAL"), (3, 4, "CARDINAL")],
        ),
        lambda: (
            ["There", "were", n1, "major", "events", "during", "the", "year", "."],
            [(2, 3, "CARDINAL")],
        ),
        lambda: (
            ["Only", n1, "countries", "participated", "in", "the", "agreement", "."],
            [(1, 2, "CARDINAL")],
        ),
    ]
    tokens, ents = rng.choice(templates)()
    return _bio(tokens, ents)


def _gen_cardinal_statistic(rng: random.Random) -> Dict:
    """'About 42 percent of voters supported the measure.'"""
    num = str(rng.randint(1, 99))
    pct = str(rng.randint(1, 99))

    templates = [
        lambda: (
            ["About", num, "percent", "of", "voters", "supported", "the", "measure", "."],
            [(1, 2, "CARDINAL")],
        ),
        lambda: (
            [num, "out", "of", str(rng.randint(50, 200)), "participants", "completed", "the", "study", "."],
            [(0, 1, "CARDINAL"), (3, 4, "CARDINAL")],
        ),
        lambda: (
            ["The", "survey", "included", num, "respondents", "from", num, "states", "."],
            [(3, 4, "CARDINAL"), (6, 7, "CARDINAL")],
        ),
    ]
    tokens, ents = rng.choice(templates)()
    return _bio(tokens, ents)


def _gen_cardinal_age(rng: random.Random) -> Dict:
    """'At age 35, she became the youngest CEO.'"""
    age = str(rng.randint(18, 90))
    person = rng.choice(PERSONS)
    p_tokens = person.split()

    templates = [
        lambda: (
            ["At", "age", age, ","] + p_tokens + ["achieved", "international", "fame", "."],
            [(2, 3, "CARDINAL"), (4, 4 + len(p_tokens), "PERSON")],
        ),
        lambda: (
            p_tokens + [",", "aged", age, ",", "retired", "from", "public", "life", "."],
            [(0, len(p_tokens), "PERSON"), (len(p_tokens) + 2, len(p_tokens) + 3, "CARDINAL")],
        ),
    ]
    tokens, ents = rng.choice(templates)()
    return _bio(tokens, ents)


# ─────────────────────────────────────────────────
# ORDINAL generators
# ─────────────────────────────────────────────────

def _gen_ordinal_ranking(rng: random.Random) -> Dict:
    """'It is the third largest city in Japan.'"""
    ord_word = rng.choice(ORDINALS_WORD)
    gpe = rng.choice(GPES)
    gpe_tokens = gpe.split()
    adjectives = ["largest", "smallest", "most populous", "oldest", "richest",
                  "busiest", "fastest growing", "tallest", "longest"]
    adj = rng.choice(adjectives)
    adj_tokens = adj.split()

    tokens = (["It", "is", "the", ord_word] + adj_tokens + ["city", "in"] +
              gpe_tokens + ["."])
    ents = [
        (3, 4, "ORDINAL"),
        (4 + len(adj_tokens) + 2, 4 + len(adj_tokens) + 2 + len(gpe_tokens), "GPE"),
    ]
    return _bio(tokens, ents)


def _gen_ordinal_numeric(rng: random.Random) -> Dict:
    """'She finished in 2nd place at the Olympics.'"""
    ord_num = rng.choice(ORDINALS_NUM)
    person = rng.choice(PERSONS)
    p_tokens = person.split()

    templates = [
        lambda: (
            p_tokens + ["finished", "in", ord_num, "place", "at", "the", "competition", "."],
            [(0, len(p_tokens), "PERSON"), (len(p_tokens) + 2, len(p_tokens) + 3, "ORDINAL")],
        ),
        lambda: (
            ["The", ord_num, "edition", "of", "the", "conference", "was", "held", "in"] +
            rng.choice(GPES).split() + ["."],
            [(1, 2, "ORDINAL"),
             (9, 9 + len(rng.choice(GPES).split()), "GPE")],
        ),
    ]
    tokens, ents = rng.choice(templates)()
    return _bio(tokens, ents)


def _gen_ordinal_sequence(rng: random.Random) -> Dict:
    """'The first chapter covers history, the second focuses on science.'"""
    o1 = rng.choice(ORDINALS_WORD[:5])
    o2 = rng.choice(ORDINALS_WORD[1:6])
    while o2 == o1:
        o2 = rng.choice(ORDINALS_WORD[1:6])

    subjects = [
        ("chapter", "covers", "history"),
        ("phase", "involves", "planning"),
        ("section", "discusses", "methodology"),
        ("stage", "focuses", "on", "implementation"),
        ("round", "eliminated", "several", "contestants"),
    ]
    s1 = rng.choice(subjects)
    s2 = rng.choice(subjects)

    tokens = ["The", o1] + list(s1) + [",", "while", "the", o2] + list(s2) + ["."]
    ents = [
        (1, 2, "ORDINAL"),
        (2 + len(s1) + 3, 2 + len(s1) + 4, "ORDINAL"),
    ]
    return _bio(tokens, ents)


def _gen_ordinal_with_date(rng: random.Random) -> Dict:
    """'The 23rd annual conference was held on September 15, 2023.'"""
    ord_num = rng.choice(ORDINALS_NUM[5:])
    month = rng.choice(MONTHS)
    day = str(rng.randint(1, 28))
    year = rng.choice(YEARS[-20:])

    nouns = ["annual conference", "summit meeting", "world championship",
             "international symposium", "anniversary celebration"]
    noun = rng.choice(nouns)
    noun_tokens = noun.split()

    tokens = (["The", ord_num] + noun_tokens + ["was", "held", "on", month, day, ",", year, "."])
    ents = [
        (1, 2, "ORDINAL"),
        (2 + len(noun_tokens) + 3, 2 + len(noun_tokens) + 7, "DATE"),
    ]
    return _bio(tokens, ents)


def _gen_ordinal_superlative(rng: random.Random) -> Dict:
    """'India is the second most populous country in the world.'"""
    ord_word = rng.choice(ORDINALS_WORD[:6])
    gpe = rng.choice(GPES)
    gpe_tokens = gpe.split()
    superlatives = [
        "most populous country", "largest economy", "biggest producer",
        "highest mountain", "longest river", "most visited destination",
    ]
    sup = rng.choice(superlatives)
    sup_tokens = sup.split()

    tokens = gpe_tokens + ["is", "the", ord_word] + sup_tokens + ["in", "the", "world", "."]
    ents = [
        (0, len(gpe_tokens), "GPE"),
        (len(gpe_tokens) + 2, len(gpe_tokens) + 3, "ORDINAL"),
    ]
    return _bio(tokens, ents)


# ─────────────────────────────────────────────────
# Mixed type generators (DATE + CARDINAL + ORDINAL together)
# ─────────────────────────────────────────────────

def _gen_mixed_date_cardinal(rng: random.Random) -> Dict:
    """'In 2023, the company hired 500 new employees.'"""
    year = rng.choice(YEARS[-20:])
    num = rng.choice(CARDINAL_NUMS_MEDIUM + CARDINAL_NUMS_SMALL[10:])
    org = rng.choice(ORGS)
    org_tokens = org.split()

    templates = [
        lambda: (
            ["In", year, ","] + org_tokens + ["hired", num, "new", "employees", "."],
            [(1, 2, "DATE"), (3, 3 + len(org_tokens), "ORG"),
             (3 + len(org_tokens) + 1, 3 + len(org_tokens) + 2, "CARDINAL")],
        ),
        lambda: (
            ["Since", year, ",", "over", num, "people", "have", "visited", "the", "site", "."],
            [(1, 2, "DATE"), (4, 5, "CARDINAL")],
        ),
    ]
    tokens, ents = rng.choice(templates)()
    return _bio(tokens, ents)


def _gen_mixed_all_three(rng: random.Random) -> Dict:
    """'In 2023, the third edition attracted over 5,000 attendees.'"""
    year = rng.choice(YEARS[-20:])
    ord_word = rng.choice(ORDINALS_WORD[:10])
    num = rng.choice(CARDINAL_NUMS_MEDIUM)

    templates = [
        lambda: (
            ["In", year, ",", "the", ord_word, "edition", "attracted", "over", num, "attendees", "."],
            [(1, 2, "DATE"), (4, 5, "ORDINAL"), (8, 9, "CARDINAL")],
        ),
        lambda: (
            ["By", year, ",", "the", ord_word, "largest", "city", "had", num, "residents", "."],
            [(1, 2, "DATE"), (4, 5, "ORDINAL"), (8, 9, "CARDINAL")],
        ),
    ]
    tokens, ents = rng.choice(templates)()
    return _bio(tokens, ents)


def _gen_mixed_date_ordinal(rng: random.Random) -> Dict:
    """'On January 5, 2024, she won her third championship.'"""
    month = rng.choice(MONTHS)
    day = str(rng.randint(1, 28))
    year = rng.choice(YEARS[-20:])
    ord_word = rng.choice(ORDINALS_WORD[:8])
    person = rng.choice(PERSONS)
    p_tokens = person.split()

    tokens = (["On", month, day, ",", year, ","] + p_tokens +
              ["won", "the", ord_word, "title", "."])
    ents = [
        (1, 5, "DATE"),
        (6, 6 + len(p_tokens), "PERSON"),
        (6 + len(p_tokens) + 2, 6 + len(p_tokens) + 3, "ORDINAL"),
    ]
    return _bio(tokens, ents)


def _gen_mixed_cardinal_ordinal(rng: random.Random) -> Dict:
    """'The first 50 applicants received scholarships.'"""
    ord_word = rng.choice(ORDINALS_WORD[:5])
    num = rng.choice(CARDINAL_NUMS_SMALL[10:])

    templates = [
        lambda: (
            ["The", ord_word, num, "applicants", "received", "scholarships", "."],
            [(1, 2, "ORDINAL"), (2, 3, "CARDINAL")],
        ),
        lambda: (
            ["In", "the", ord_word, "round", ",", num, "teams", "were", "eliminated", "."],
            [(2, 3, "ORDINAL"), (5, 6, "CARDINAL")],
        ),
    ]
    tokens, ents = rng.choice(templates)()
    return _bio(tokens, ents)


def _gen_date_monthday_ordinal(rng: random.Random) -> Dict:
    """'April 3rd marked the beginning of the festival.'"""
    month = rng.choice(MONTHS)
    day_ord = rng.choice(DAYS_ORDINAL[:28])

    tokens = [month, day_ord, "marked", "the", "beginning", "of", "the", "festival", "."]
    ents = [(0, 2, "DATE")]
    return _bio(tokens, ents)


def _gen_date_written_out(rng: random.Random) -> Dict:
    """'The treaty was signed on the fifteenth of June , 1870 .'"""
    day_word = rng.choice(ORDINALS_WORD[:20])
    month = rng.choice(MONTHS)
    year = rng.choice(YEARS)

    tokens = ["The", "treaty", "was", "signed", "on", "the", day_word, "of", month, ",", year, "."]
    # The whole "the fifteenth of June , 1870" is the DATE
    ents = [(5, 11, "DATE")]
    return _bio(tokens, ents)


def _gen_cardinal_percent_context(rng: random.Random) -> Dict:
    """'Revenue grew 12 percent to $3.5 billion in 2023.'"""
    pct_num = str(rng.randint(1, 50))
    amount = rng.choice(CARDINAL_NUMS_LARGE)
    amount_tokens = amount.split()
    year = rng.choice(YEARS[-10:])

    tokens = (["Revenue", "grew", pct_num, "percent", "to", "$"] + amount_tokens +
              ["in", year, "."])
    ents = [
        (2, 3, "CARDINAL"),
        (5, 5 + 1 + len(amount_tokens), "MONEY"),
        (5 + 1 + len(amount_tokens) + 1, 5 + 1 + len(amount_tokens) + 2, "DATE"),
    ]
    return _bio(tokens, ents)


# ─────────────────────────────────────────────────
# Wikipedia-style complex sentences
# ─────────────────────────────────────────────────

def _gen_wiki_biographical(rng: random.Random) -> Dict:
    """'Born on March 14, 1879, Albert Einstein was a theoretical physicist.'"""
    month = rng.choice(MONTHS)
    day = str(rng.randint(1, 28))
    year = rng.choice(YEARS[:100])
    person = rng.choice(PERSONS)
    p_tokens = person.split()

    professions = ["a theoretical physicist", "a renowned author", "a political leader",
                   "an acclaimed artist", "a military general", "a Nobel laureate",
                   "an influential philosopher"]
    prof = rng.choice(professions)
    prof_tokens = prof.split()

    tokens = (["Born", "on", month, day, ",", year, ","] + p_tokens +
              ["was"] + prof_tokens + ["."])
    ents = [
        (2, 6, "DATE"),
        (7, 7 + len(p_tokens), "PERSON"),
    ]
    return _bio(tokens, ents)


def _gen_wiki_city(rng: random.Random) -> Dict:
    """'Tokyo has a population of 13.96 million and is the capital of Japan.'"""
    gpe1 = rng.choice(GPES[:15])
    gpe1_tokens = gpe1.split()
    pop = rng.choice(CARDINAL_NUMS_LARGE[:5])
    pop_tokens = pop.split()
    gpe2 = rng.choice(GPES[15:])
    gpe2_tokens = gpe2.split()

    tokens = (gpe1_tokens + ["has", "a", "population", "of"] + pop_tokens +
              ["and", "is", "the", "capital", "of"] + gpe2_tokens + ["."])
    ents = [
        (0, len(gpe1_tokens), "GPE"),
        (len(gpe1_tokens) + 4, len(gpe1_tokens) + 4 + len(pop_tokens), "CARDINAL"),
        (len(gpe1_tokens) + 4 + len(pop_tokens) + 5,
         len(gpe1_tokens) + 4 + len(pop_tokens) + 5 + len(gpe2_tokens), "GPE"),
    ]
    return _bio(tokens, ents)


def _gen_wiki_event(rng: random.Random) -> Dict:
    """'The 2024 Olympics were held in Paris with 10,500 athletes from 206 countries.'"""
    year = rng.choice(YEARS[-10:])
    gpe = rng.choice(GPES[:15])
    gpe_tokens = gpe.split()
    n1 = rng.choice(CARDINAL_NUMS_MEDIUM)
    n2 = str(rng.randint(50, 250))

    events = ["Olympics", "World Cup", "Summit", "Forum", "Games", "Championship"]
    event = rng.choice(events)

    tokens = (["The", year, event, "were", "held", "in"] + gpe_tokens +
              ["with", n1, "participants", "from", n2, "countries", "."])
    ents = [
        (1, 3, "EVENT"),
        (6, 6 + len(gpe_tokens), "GPE"),
        (6 + len(gpe_tokens) + 1, 6 + len(gpe_tokens) + 2, "CARDINAL"),
        (6 + len(gpe_tokens) + 4, 6 + len(gpe_tokens) + 5, "CARDINAL"),
    ]
    return _bio(tokens, ents)


def _gen_wiki_historical(rng: random.Random) -> Dict:
    """'The war lasted from 1914 to 1918 and resulted in over 20 million casualties.'"""
    y1 = str(rng.randint(1800, 2000))
    y2 = str(int(y1) + rng.randint(1, 10))
    num = rng.choice(CARDINAL_COMPOUND)
    num_tokens = num.split()

    tokens = (["The", "war", "lasted", "from", y1, "to", y2, "and", "resulted", "in", "over"] +
              num_tokens + ["casualties", "."])
    ents = [
        (4, 5, "DATE"),
        (6, 7, "DATE"),
        (11, 11 + len(num_tokens), "CARDINAL"),
    ]
    return _bio(tokens, ents)


# ─────────────────────────────────────────────────
# Generator dispatch
# ─────────────────────────────────────────────────

DATE_GENERATORS = [
    _gen_date_full_calendar,
    _gen_date_month_year,
    _gen_date_year_only,
    _gen_date_relative,
    _gen_date_decade_century,
    _gen_date_range,
    _gen_date_weekday,
    _gen_date_season,
    _gen_date_fiscal,
    _gen_date_monthday_ordinal,
    _gen_date_written_out,
]

CARDINAL_GENERATORS = [
    _gen_cardinal_count,
    _gen_cardinal_large,
    _gen_cardinal_measurement,
    _gen_cardinal_word,
    _gen_cardinal_statistic,
    _gen_cardinal_age,
    _gen_cardinal_percent_context,
]

ORDINAL_GENERATORS = [
    _gen_ordinal_ranking,
    _gen_ordinal_numeric,
    _gen_ordinal_sequence,
    _gen_ordinal_with_date,
    _gen_ordinal_superlative,
]

MIXED_GENERATORS = [
    _gen_mixed_date_cardinal,
    _gen_mixed_all_three,
    _gen_mixed_date_ordinal,
    _gen_mixed_cardinal_ordinal,
]

WIKI_GENERATORS = [
    _gen_wiki_biographical,
    _gen_wiki_city,
    _gen_wiki_event,
    _gen_wiki_historical,
]


def generate(count: int = 5000, seed: int = 42) -> List[Dict]:
    """Generate synthetic DATE/CARDINAL/ORDINAL training samples.

    Distribution: ~35% DATE, ~30% CARDINAL, ~15% ORDINAL, ~10% mixed, ~10% wiki-style.

    Args:
        count: Number of samples to generate.
        seed: Random seed for reproducibility.

    Returns:
        List of BIO-tagged samples {"tokens": [...], "labels": [...], "source": "numeric_augment"}.
    """
    rng = random.Random(seed)
    samples: List[Dict] = []

    n_date = int(count * 0.35)
    n_cardinal = int(count * 0.30)
    n_ordinal = int(count * 0.15)
    n_mixed = int(count * 0.10)
    n_wiki = count - n_date - n_cardinal - n_ordinal - n_mixed

    for _ in range(n_date):
        gen = rng.choice(DATE_GENERATORS)
        samples.append(gen(rng))

    for _ in range(n_cardinal):
        gen = rng.choice(CARDINAL_GENERATORS)
        samples.append(gen(rng))

    for _ in range(n_ordinal):
        gen = rng.choice(ORDINAL_GENERATORS)
        samples.append(gen(rng))

    for _ in range(n_mixed):
        gen = rng.choice(MIXED_GENERATORS)
        samples.append(gen(rng))

    for _ in range(n_wiki):
        gen = rng.choice(WIKI_GENERATORS)
        samples.append(gen(rng))

    rng.shuffle(samples)
    return samples


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate DATE/CARDINAL/ORDINAL training data")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--count", type=int, default=5000,
                        help="Number of samples to generate (default: 5000)")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    samples = generate(count=args.count, seed=args.seed)

    # Validate all samples
    valid = []
    invalid = 0
    for s in samples:
        tokens = s.get("tokens", [])
        labels = s.get("labels", [])
        if len(tokens) == len(labels) and tokens:
            valid.append(s)
        else:
            invalid += 1

    # Write JSONL
    output_path = args.output_dir / "numeric_augment.jsonl"
    with open(output_path, "w") as f:
        for s in valid:
            f.write(json.dumps(s) + "\n")

    # Statistics
    from collections import Counter
    entity_counts: Counter = Counter()
    for s in valid:
        for label in s["labels"]:
            if label.startswith("B-"):
                entity_counts[label[2:]] += 1

    print(f"Generated {len(valid)} valid samples ({invalid} invalid)")
    print(f"Output: {output_path}")
    print(f"\nEntity distribution:")
    for label, cnt in entity_counts.most_common():
        print(f"  {label}: {cnt}")


if __name__ == "__main__":
    main()
