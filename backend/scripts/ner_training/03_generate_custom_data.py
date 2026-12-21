"""
Step 3: Generate custom training data for domains with no public datasets.

Generates template-based NER examples for:
  - Indian real estate terms (2BHK, carpet area, RERA, etc.)
  - INR currency amounts (₹, Rs., lakhs, crores, etc.)
  - Standard entities (DATE, MONEY, CARDINAL, ORG, GPE combinations)
  - Education domain (institutions, degrees, courses, academic terms)
  - Real estate expansion (more property types, amenities, developers)
  - CS/Tech domain (programming languages, frameworks, tech companies)

Output: models/datasets/custom/train.jsonl, models/datasets/custom/validation.jsonl

These are deterministic template expansions with precise entity offsets.
No LLM calls — pure str.replace() + random.choice(). Zero hallucination risk.

Requirements: None (standard library only)
"""

import json
import random
from pathlib import Path

DATASETS_DIR = Path(__file__).resolve().parent.parent.parent / "models" / "datasets"
OUTPUT_DIR = DATASETS_DIR / "custom"

SEED = 42

# ============================================================================
# Indian Real Estate vocabulary
# ============================================================================

PROPERTY_TYPES = [
    "1BHK flat", "2BHK flat", "3BHK flat", "4BHK flat",
    "1BHK apartment", "2BHK apartment", "3BHK apartment",
    "studio apartment", "penthouse", "row house", "duplex",
    "villa", "bungalow", "farmhouse", "plot",
    "1 RK", "2 RK", "commercial shop", "office space",
]

AREA_TYPES = [
    "carpet area", "built-up area", "super built-up area",
    "plot area", "floor area", "saleable area",
]

RERA_TERMS = [
    "RERA registered", "RERA approved", "RERA compliant",
    "RERA number", "RERA certificate", "RERA act",
    "carpet area", "stamp duty", "registration charges",
    "conveyance deed", "sale deed", "possession certificate",
    "occupancy certificate", "completion certificate",
    "floor space index", "FSI", "FAR", "TDR",
    "undivided share", "society formation", "mutation entry",
]

LOCATIONS = [
    "Andheri East", "Andheri West", "Bandra", "Powai", "Thane",
    "Worli", "Lower Parel", "Goregaon", "Malad", "Borivali",
    "Koramangala", "HSR Layout", "Whitefield", "Electronic City",
    "Indiranagar", "Jayanagar", "BTM Layout", "Marathahalli",
    "Gurgaon", "Noida", "Greater Noida", "Dwarka", "Rohini",
    "Vasant Kunj", "Saket", "Hauz Khas", "Rajouri Garden",
    "Hinjewadi", "Kharadi", "Wakad", "Baner", "Aundh",
    "Viman Nagar", "Kothrud", "Hadapsar", "Magarpatta",
    "Salt Lake", "New Town", "Rajarhat", "Park Street",
    "Anna Nagar", "Adyar", "T Nagar", "Velachery", "OMR",
]

FEATURES = [
    "modular kitchen", "swimming pool", "gymnasium", "parking",
    "24/7 security", "power backup", "children's play area",
    "landscaped garden", "clubhouse", "CCTV surveillance",
    "lift", "intercom", "piped gas", "rainwater harvesting",
]

# ============================================================================
# INR Currency vocabulary
# ============================================================================

INR_PREFIXES = ["₹", "Rs.", "Rs", "INR", "Rs "]

INR_AMOUNTS = [
    # Lakh-crore format
    "5,00,000", "12,50,000", "25,00,000", "45,00,000", "75,00,000",
    "1,00,00,000", "2,50,00,000", "3,75,00,000", "5,00,00,000",
    "10,00,00,000", "15,00,00,000", "50,00,00,000",
    # Simple numbers
    "10,000", "15,000", "20,000", "25,000", "30,000", "45,000",
    "50,000", "75,000", "1,00,000", "1,50,000", "2,00,000",
    "3,00,000", "5,00,000", "8,00,000",
]

INR_LAKH_CRORE = [
    "5 lakhs", "8 lakhs", "10 lakhs", "12 lakhs", "15 lakhs",
    "20 lakhs", "25 lakhs", "30 lakhs", "45 lakhs", "50 lakhs",
    "75 lakhs", "80 lakhs", "90 lakhs", "1 crore", "1.2 crores",
    "1.5 crores", "2 crores", "2.5 crores", "3 crores", "3.5 crores",
    "5 crores", "7.5 crores", "10 crores", "15 crores", "25 crores",
    "50 crores", "100 crores",
]


# ============================================================================
# Template generators
# ============================================================================

def generate_real_estate_templates():
    """Generate real estate NER training sentences."""
    templates = []

    # Property listing templates
    listing_templates = [
        ("A {prop} is available for sale in {loc}.", ["PROPERTY_TYPE", "LOC"]),
        ("This {prop} in {loc} has {area} of {size} sq ft.", ["PROPERTY_TYPE", "LOC", "RERA_TERM"]),
        ("Spacious {prop} with {feature} in {loc}.", ["PROPERTY_TYPE", "LOC"]),
        ("{prop} for rent in {loc} near metro station.", ["PROPERTY_TYPE", "LOC"]),
        ("New {prop} project in {loc} is {rera}.", ["PROPERTY_TYPE", "LOC", "RERA_TERM"]),
        ("Premium {prop} available in {loc} with {feature} and {feature2}.", ["PROPERTY_TYPE", "LOC"]),
        ("The {prop} located in {loc} offers excellent connectivity.", ["PROPERTY_TYPE", "LOC"]),
        ("Fully furnished {prop} in {loc} available for immediate possession.", ["PROPERTY_TYPE", "LOC"]),
        ("Under-construction {prop} in {loc} expected completion by 2027.", ["PROPERTY_TYPE", "LOC"]),
    ]

    # Legal / RERA templates
    legal_templates = [
        ("The {rera1} for this project is MH12345.", ["RERA_TERM"]),
        ("Buyers should verify the {rera1} before purchasing.", ["RERA_TERM"]),
        ("The {rera1} of the flat is 850 sq ft while {rera2} is 1100 sq ft.", ["RERA_TERM", "RERA_TERM"]),
        ("{rera1} must be paid at the time of registration.", ["RERA_TERM"]),
        ("The developer has obtained the {rera1} from the authorities.", ["RERA_TERM"]),
        ("As per {rera1}, the developer must disclose the {rera2}.", ["RERA_TERM", "RERA_TERM"]),
        ("The {rera1} of this property is 2.5 which is standard for the area.", ["RERA_TERM"]),
        ("Make sure to check the {rera1} and {rera2} before signing.", ["RERA_TERM", "RERA_TERM"]),
    ]

    random.seed(SEED)
    records = []

    # Generate listing sentences
    for _ in range(400):
        tpl, labels = random.choice(listing_templates)
        prop = random.choice(PROPERTY_TYPES)
        loc = random.choice(LOCATIONS)
        area = random.choice(AREA_TYPES)
        feature = random.choice(FEATURES)
        feature2 = random.choice([f for f in FEATURES if f != feature])
        rera = random.choice(RERA_TERMS[:3])  # Only "RERA registered/approved/compliant"
        size = str(random.randint(400, 3000))

        text = tpl.format(
            prop=prop, loc=loc, area=area, feature=feature,
            feature2=feature2, rera=rera, size=size,
        )

        entities = []
        for label in labels:
            if label == "PROPERTY_TYPE":
                idx = text.find(prop)
                if idx >= 0:
                    entities.append({"start": idx, "end": idx + len(prop), "label": "PROPERTY_TYPE", "text": prop})
            elif label == "LOC":
                idx = text.find(loc)
                if idx >= 0:
                    entities.append({"start": idx, "end": idx + len(loc), "label": "LOC", "text": loc})
            elif label == "RERA_TERM":
                target = area if "area" in tpl else rera
                idx = text.find(target)
                if idx >= 0:
                    entities.append({"start": idx, "end": idx + len(target), "label": "RERA_TERM", "text": target})

        if entities:
            records.append({"text": text, "entities": entities})

    # Generate legal sentences
    for _ in range(200):
        tpl, labels = random.choice(legal_templates)
        rera1 = random.choice(RERA_TERMS)
        rera2 = random.choice([r for r in RERA_TERMS if r != rera1])

        text = tpl.format(rera1=rera1, rera2=rera2)

        entities = []
        used_positions = set()
        for label in labels:
            target = rera1 if "rera1" in str(labels.index(label)) or not entities else rera2
            # Find target, avoiding already-annotated spans
            search_start = 0
            while True:
                idx = text.find(target, search_start)
                if idx < 0:
                    break
                if idx not in used_positions:
                    entities.append({"start": idx, "end": idx + len(target), "label": "RERA_TERM", "text": target})
                    used_positions.add(idx)
                    break
                search_start = idx + 1

        if entities:
            records.append({"text": text, "entities": entities})

    return records


def generate_inr_templates():
    """Generate INR currency NER training sentences."""
    templates = [
        ("The property costs {amount}.", ["INR_AMOUNT"]),
        ("Total investment of {amount} is required for this project.", ["INR_AMOUNT"]),
        ("Monthly rent is {amount} per month.", ["INR_AMOUNT"]),
        ("Registration charges are {amount}.", ["INR_AMOUNT"]),
        ("The flat is priced at {amount} with {amount2} as down payment.", ["INR_AMOUNT", "INR_AMOUNT"]),
        ("EMI starts from {amount} per month for a 20-year loan.", ["INR_AMOUNT"]),
        ("The builder quoted {amount} for the 2BHK apartment.", ["INR_AMOUNT"]),
        ("Maintenance charges are {amount} per month.", ["INR_AMOUNT"]),
        ("Stamp duty of {amount} applies to this transaction.", ["INR_AMOUNT"]),
        ("The company reported revenue of {amount} in Q3 2025.", ["INR_AMOUNT"]),
        ("Annual salary package of {amount} offered to the candidate.", ["INR_AMOUNT"]),
        ("The government allocated {amount} for infrastructure development.", ["INR_AMOUNT"]),
        ("Insurance premium is {amount} per year.", ["INR_AMOUNT"]),
        ("The project received funding of {amount} from investors.", ["INR_AMOUNT"]),
        ("GST of {amount} is applicable on this purchase.", ["INR_AMOUNT"]),
    ]

    random.seed(SEED + 1)
    records = []

    for _ in range(500):
        tpl, labels = random.choice(templates)

        # Decide amount format: prefix+number or lakh/crore
        if random.random() < 0.5:
            # Prefix format: ₹5,00,000
            prefix = random.choice(INR_PREFIXES)
            number = random.choice(INR_AMOUNTS)
            amount1 = f"{prefix}{number}"
        else:
            # Lakh/crore format: Rs. 5 lakhs
            prefix = random.choice(INR_PREFIXES) if random.random() < 0.6 else ""
            lc = random.choice(INR_LAKH_CRORE)
            amount1 = f"{prefix}{lc}" if prefix else lc

        # Second amount (smaller, for down payment etc.)
        if random.random() < 0.5:
            prefix2 = random.choice(INR_PREFIXES)
            number2 = random.choice(INR_AMOUNTS[:8])  # Smaller amounts
            amount2 = f"{prefix2}{number2}"
        else:
            prefix2 = random.choice(INR_PREFIXES) if random.random() < 0.6 else ""
            lc2 = random.choice(INR_LAKH_CRORE[:10])
            amount2 = f"{prefix2}{lc2}" if prefix2 else lc2

        text = tpl.format(amount=amount1, amount2=amount2)

        entities = []
        used_positions = set()
        for i, label in enumerate(labels):
            target = amount1 if i == 0 else amount2
            search_start = 0
            while True:
                idx = text.find(target, search_start)
                if idx < 0:
                    break
                if idx not in used_positions:
                    entities.append({
                        "start": idx,
                        "end": idx + len(target),
                        "label": "INR_AMOUNT",
                        "text": target,
                    })
                    used_positions.add(idx)
                    break
                search_start = idx + 1

        if entities:
            records.append({"text": text, "entities": entities})

    return records


def generate_standard_entity_templates():
    """Generate training sentences for DATE, MONEY, CARDINAL, GPE, PERCENT, TIME, ORDINAL.

    These supplement OntoNotes data and serve as a safety net to ensure
    standard entity types are never lost during training.
    """
    random.seed(SEED + 2)
    records = []

    # === DATE templates ===
    dates = [
        "January 15, 2026", "March 2024", "October 26, 2018", "December 31, 2025",
        "February 14", "June 2023", "last year", "next Tuesday", "Q3 2025",
        "the 1990s", "November 8, 2024", "April 1, 2023", "September 2022",
        "July 4th", "May 15, 2020", "2019", "Monday", "last month",
        "next week", "yesterday", "this morning", "the third quarter",
        "August 2021", "the fiscal year 2025", "early 2024", "late 2023",
    ]
    date_templates = [
        ("The meeting is scheduled for {date}.", ["DATE"]),
        ("Founded in {date}, the company has grown rapidly.", ["DATE"]),
        ("{date} was a historic day for the organization.", ["DATE"]),
        ("The report was published on {date}.", ["DATE"]),
        ("Sales increased significantly since {date}.", ["DATE"]),
        ("The contract expires on {date}.", ["DATE"]),
        ("The company went public in {date}.", ["DATE"]),
        ("Starting from {date}, new regulations will apply.", ["DATE"]),
        ("Revenue grew 20% in {date} compared to the previous period.", ["DATE"]),
        ("The deadline has been extended to {date}.", ["DATE"]),
    ]
    for _ in range(300):
        tpl, labels = random.choice(date_templates)
        date = random.choice(dates)
        text = tpl.format(date=date)
        idx = text.find(date)
        if idx >= 0:
            records.append({
                "text": text,
                "entities": [{"start": idx, "end": idx + len(date), "label": "DATE", "text": date}],
            })

    # === MONEY templates ===
    money_amounts = [
        "$5.2 million", "$94.8 billion", "$450", "$12.5 million", "$7.5 billion",
        "$500,000", "$2.3 trillion", "$100", "$1.8 billion", "$250 million",
        "$3,500", "$50,000", "$15 billion", "$8.7 million", "$650,000",
        "$42 billion", "$175 million", "$22,000", "$1.2 million", "$300",
        "$75 billion", "$4.5 million", "$890,000", "$6.3 billion", "$18,500",
    ]
    money_templates = [
        ("The company reported revenue of {money} in Q4.", ["MONEY"]),
        ("They raised {money} in their Series B funding round.", ["MONEY"]),
        ("The acquisition was valued at {money}.", ["MONEY"]),
        ("Annual salary of {money} offered to the executive.", ["MONEY"]),
        ("The project costs approximately {money}.", ["MONEY"]),
        ("Profits exceeded {money} for the first time.", ["MONEY"]),
        ("The government allocated {money} for infrastructure.", ["MONEY"]),
        ("Market capitalization reached {money}.", ["MONEY"]),
        ("The fine was set at {money} by the regulator.", ["MONEY"]),
        ("Total investment of {money} is required.", ["MONEY"]),
    ]
    for _ in range(300):
        tpl, labels = random.choice(money_templates)
        money = random.choice(money_amounts)
        text = tpl.format(money=money)
        idx = text.find(money)
        if idx >= 0:
            records.append({
                "text": text,
                "entities": [{"start": idx, "end": idx + len(money), "label": "MONEY", "text": money}],
            })

    # === CARDINAL templates ===
    cardinals = [
        "500,000", "4.3 billion", "12", "150", "2,500", "45", "1.2 million",
        "3,000", "78", "250,000", "15", "10,000", "1,500", "8.5 million",
        "100", "50,000", "7", "25,000", "300", "5,000", "2.1 billion",
        "42", "175", "900", "60,000", "three", "two hundred", "six",
    ]
    cardinal_templates = [
        ("The company has {num} employees worldwide.", ["CARDINAL"]),
        ("Population reached {num} in the latest census.", ["CARDINAL"]),
        ("{num} units were sold in the first quarter.", ["CARDINAL"]),
        ("The city has approximately {num} residents.", ["CARDINAL"]),
        ("Over {num} people attended the event.", ["CARDINAL"]),
        ("The factory produces {num} vehicles annually.", ["CARDINAL"]),
        ("They processed {num} applications this month.", ["CARDINAL"]),
        ("The network serves {num} customers.", ["CARDINAL"]),
        ("There are {num} schools in the district.", ["CARDINAL"]),
        ("About {num} students enrolled this year.", ["CARDINAL"]),
    ]
    for _ in range(300):
        tpl, labels = random.choice(cardinal_templates)
        num = random.choice(cardinals)
        text = tpl.format(num=num)
        idx = text.find(num)
        if idx >= 0:
            records.append({
                "text": text,
                "entities": [{"start": idx, "end": idx + len(num), "label": "CARDINAL", "text": num}],
            })

    # === Mixed templates (DATE + MONEY + ORG + GPE combinations) ===
    orgs = [
        "Google", "Microsoft", "Apple", "Amazon", "Tesla", "Meta",
        "Samsung", "Toyota", "Netflix", "Spotify", "Uber", "Airbnb",
        "Goldman Sachs", "JPMorgan", "IBM", "Intel", "Oracle", "Salesforce",
    ]
    gpes = [
        "San Francisco", "New York", "London", "Tokyo", "Mumbai",
        "Beijing", "Berlin", "Paris", "Singapore", "Sydney",
        "California", "Texas", "India", "China", "United States",
        "Germany", "Japan", "Brazil", "Canada", "Australia",
    ]
    mixed_templates = [
        ("{org} reported revenue of {money} on {date}.", ["ORG", "MONEY", "DATE"]),
        ("The {org} headquarters in {gpe} employs {num} workers.", ["ORG", "GPE", "CARDINAL"]),
        ("{org} acquired the startup for {money} in {date}.", ["ORG", "MONEY", "DATE"]),
        ("In {gpe}, {org} opened a new office with {num} employees.", ["GPE", "ORG", "CARDINAL"]),
        ("{org} plans to invest {money} in {gpe} by {date}.", ["ORG", "MONEY", "GPE", "DATE"]),
    ]
    for _ in range(500):
        tpl, labels = random.choice(mixed_templates)
        org = random.choice(orgs)
        gpe = random.choice(gpes)
        money = random.choice(money_amounts)
        date = random.choice(dates)
        num = random.choice(cardinals)

        text = tpl.format(org=org, gpe=gpe, money=money, date=date, num=num)

        entities = []
        used_positions = set()
        for label in labels:
            if label == "ORG":
                target = org
            elif label == "GPE":
                target = gpe
            elif label == "MONEY":
                target = money
            elif label == "DATE":
                target = date
            elif label == "CARDINAL":
                target = num
            else:
                continue

            idx = text.find(target)
            if idx >= 0 and idx not in used_positions:
                entities.append({
                    "start": idx, "end": idx + len(target),
                    "label": label, "text": target,
                })
                used_positions.add(idx)

        if entities:
            records.append({"text": text, "entities": entities})

    return records


def generate_education_templates():
    """Generate education domain NER training sentences.

    Entity types: ORG (institutions), PERSON (professors), DATE,
    EDUCATION_TERM (degrees, courses, academic concepts).
    """
    random.seed(SEED + 3)
    records = []

    institutions = [
        "Harvard University", "MIT", "Stanford University", "Oxford University",
        "Cambridge University", "IIT Delhi", "IIT Bombay", "IIT Madras",
        "IISc Bangalore", "BITS Pilani", "NIT Trichy", "Delhi University",
        "JNU", "Jawaharlal Nehru University", "Anna University",
        "University of Toronto", "ETH Zurich", "Caltech", "Princeton University",
        "Yale University", "Columbia University", "UC Berkeley",
        "National University of Singapore", "Peking University",
        "University of Melbourne", "Imperial College London",
    ]

    degrees = [
        "BSc", "MSc", "PhD", "MBA", "B.Tech", "M.Tech", "BBA", "MCA",
        "Bachelor of Science", "Master of Science", "Doctor of Philosophy",
        "Bachelor of Arts", "Master of Arts", "Bachelor of Engineering",
        "Master of Engineering", "Bachelor of Commerce", "M.Phil",
        "Diploma in Data Science", "Post Graduate Diploma", "Associate Degree",
    ]

    courses = [
        "Data Science", "Machine Learning", "Artificial Intelligence",
        "Computer Science", "Electrical Engineering", "Mechanical Engineering",
        "Civil Engineering", "Biotechnology", "Physics", "Chemistry",
        "Mathematics", "Economics", "Business Administration",
        "Information Technology", "Software Engineering", "Cybersecurity",
        "Quantum Computing", "Robotics", "Bioinformatics", "Neuroscience",
    ]

    professors = [
        "Prof. Sharma", "Dr. Patel", "Prof. Williams", "Dr. Chen",
        "Prof. Mueller", "Dr. Tanaka", "Prof. Singh", "Dr. Kumar",
        "Prof. Anderson", "Dr. Nakamura", "Prof. Gupta", "Dr. Lee",
        "Prof. Martinez", "Dr. Thompson", "Prof. Reddy", "Dr. Johnson",
    ]

    edu_templates = [
        ("She completed her {degree} from {inst} in {year}.", ["EDUCATION_TERM", "ORG", "DATE"]),
        ("{prof} teaches {course} at {inst}.", ["PERSON", "EDUCATION_TERM", "ORG"]),
        ("The {degree} program at {inst} is ranked among the top 10.", ["EDUCATION_TERM", "ORG"]),
        ("{inst} offers a specialized {course} curriculum.", ["ORG", "EDUCATION_TERM"]),
        ("He enrolled in the {degree} in {course} at {inst}.", ["EDUCATION_TERM", "EDUCATION_TERM", "ORG"]),
        ("Applications for the {degree} program at {inst} are due by {date}.", ["EDUCATION_TERM", "ORG", "DATE"]),
        ("{prof} published groundbreaking research in {course} at {inst}.", ["PERSON", "EDUCATION_TERM", "ORG"]),
        ("The {course} department at {inst} received a grant of $5 million.", ["EDUCATION_TERM", "ORG"]),
        ("{inst} graduated {num} students in {year}.", ["ORG", "CARDINAL", "DATE"]),
        ("The {degree} in {course} requires four years of study.", ["EDUCATION_TERM", "EDUCATION_TERM"]),
    ]

    years = ["2020", "2021", "2022", "2023", "2024", "2025", "2026",
             "September 2024", "June 2025", "January 2026", "March 2023"]
    dates = ["March 15", "September 1", "December 31, 2025", "January 2026",
             "the fall semester", "next academic year"]
    nums = ["500", "1,200", "3,000", "250", "800", "5,000", "150"]

    for _ in range(500):
        tpl, labels = random.choice(edu_templates)
        inst = random.choice(institutions)
        degree = random.choice(degrees)
        course = random.choice(courses)
        prof = random.choice(professors)
        year = random.choice(years)
        date = random.choice(dates)
        num = random.choice(nums)

        text = tpl.format(
            inst=inst, degree=degree, course=course, prof=prof,
            year=year, date=date, num=num,
        )

        entities = []
        used_positions = set()
        for label in labels:
            if label == "ORG":
                target = inst
            elif label == "PERSON":
                target = prof
            elif label == "DATE":
                target = year if "{year}" in tpl else date
            elif label == "CARDINAL":
                target = num
            elif label == "EDUCATION_TERM":
                # First EDUCATION_TERM → degree, second → course
                if not any(e["label"] == "EDUCATION_TERM" for e in entities):
                    target = degree
                else:
                    target = course
            else:
                continue

            idx = text.find(target)
            if idx >= 0 and idx not in used_positions:
                entities.append({
                    "start": idx, "end": idx + len(target),
                    "label": label, "text": target,
                })
                used_positions.add(idx)

        if entities:
            records.append({"text": text, "entities": entities})

    return records


def generate_real_estate_expansion():
    """Generate additional real estate NER sentences beyond the base set.

    Covers: developer names, amenities, more property types, more cities,
    price comparisons, area measurements.
    """
    random.seed(SEED + 4)
    records = []

    developers = [
        "Godrej Properties", "DLF Limited", "Lodha Group", "Sobha Limited",
        "Prestige Estates", "Brigade Group", "Oberoi Realty", "Mahindra Lifespaces",
        "Tata Housing", "L&T Realty", "Shapoorji Pallonji", "Puravankara",
        "Hiranandani", "Runwal Group", "Kalpataru", "Raymond Realty",
    ]

    more_locations = [
        "Navi Mumbai", "Mira Road", "Kandivali", "Mulund", "Chembur",
        "Kharghar", "Panvel", "Dombivli", "Kalyan", "Virar",
        "Hebbal", "Yelahanka", "Sarjapur Road", "Devanahalli", "Kanakapura Road",
        "Sector 150 Noida", "Sector 62 Gurgaon", "New Gurgaon", "Sohna Road",
        "Undri", "Balewadi", "Bavdhan", "Pimple Saudagar", "Ravet",
        "Siruseri", "Sholinganallur", "Perungudi", "Porur", "Tambaram",
    ]

    amenities = [
        "infinity pool", "rooftop garden", "co-working space", "EV charging station",
        "jogging track", "meditation room", "library", "banquet hall",
        "indoor sports arena", "home theatre", "pet park", "organic garden",
        "sky lounge", "squash court", "tennis court", "sauna and steam room",
    ]

    sizes = ["450", "650", "850", "1050", "1200", "1450", "1700", "2000", "2500", "3200"]

    expansion_templates = [
        ("{dev} launched a new {prop} project in {loc}.", ["ORG", "PROPERTY_TYPE", "LOC"]),
        ("The {prop} by {dev} in {loc} offers {amenity}.", ["PROPERTY_TYPE", "ORG", "LOC"]),
        ("{dev} is developing {size} sq ft {prop} units in {loc}.", ["ORG", "PROPERTY_TYPE", "LOC"]),
        ("Upcoming {prop} in {loc} by {dev} features {amenity} and {amenity2}.", ["PROPERTY_TYPE", "LOC", "ORG"]),
        ("The {prop} project in {loc} has {area} of {size} sq ft.", ["PROPERTY_TYPE", "LOC", "RERA_TERM"]),
        ("{dev} announced pre-launch bookings for {prop} in {loc}.", ["ORG", "PROPERTY_TYPE", "LOC"]),
        ("Prices for {prop} in {loc} start from {amount}.", ["PROPERTY_TYPE", "LOC", "INR_AMOUNT"]),
        ("The {prop} near {loc} metro station has excellent connectivity.", ["PROPERTY_TYPE", "LOC"]),
    ]

    for _ in range(500):
        tpl, labels = random.choice(expansion_templates)
        dev = random.choice(developers)
        prop = random.choice(PROPERTY_TYPES)
        loc = random.choice(more_locations + LOCATIONS[:10])
        amenity = random.choice(amenities)
        amenity2 = random.choice([a for a in amenities if a != amenity])
        area = random.choice(AREA_TYPES)
        size = random.choice(sizes)
        prefix = random.choice(INR_PREFIXES)
        lc = random.choice(INR_LAKH_CRORE)
        amount = f"{prefix}{lc}"

        text = tpl.format(
            dev=dev, prop=prop, loc=loc, amenity=amenity, amenity2=amenity2,
            area=area, size=size, amount=amount,
        )

        entities = []
        used_positions = set()
        for label in labels:
            if label == "ORG":
                target = dev
            elif label == "PROPERTY_TYPE":
                target = prop
            elif label == "LOC":
                target = loc
            elif label == "RERA_TERM":
                target = area
            elif label == "INR_AMOUNT":
                target = amount
            else:
                continue

            idx = text.find(target)
            if idx >= 0 and idx not in used_positions:
                entities.append({
                    "start": idx, "end": idx + len(target),
                    "label": label, "text": target,
                })
                used_positions.add(idx)

        if entities:
            records.append({"text": text, "entities": entities})

    return records


def generate_cs_tech_templates():
    """Generate CS/Tech domain NER training sentences.

    Entity types: TECH_TERM (languages, frameworks, concepts), ORG (companies),
    PERSON (tech founders), PRODUCT (software products), DATE.
    """
    random.seed(SEED + 5)
    records = []

    languages = [
        "Python", "JavaScript", "TypeScript", "Rust", "Go", "Java", "C++",
        "Kotlin", "Swift", "Ruby", "Scala", "Haskell", "Elixir", "Dart",
        "R", "Julia", "MATLAB", "PHP", "Perl", "Lua",
    ]

    frameworks = [
        "TensorFlow", "PyTorch", "React", "Angular", "Vue.js", "Django",
        "FastAPI", "Flask", "Spring Boot", "Next.js", "Node.js",
        "Kubernetes", "Docker", "Apache Spark", "Apache Kafka",
        "Redis", "PostgreSQL", "MongoDB", "Elasticsearch", "GraphQL",
    ]

    tech_concepts = [
        "machine learning", "deep learning", "natural language processing",
        "computer vision", "reinforcement learning", "neural networks",
        "transformer architecture", "convolutional neural networks",
        "distributed systems", "microservices", "cloud computing",
        "containerization", "continuous integration", "DevOps",
        "blockchain", "edge computing", "serverless architecture",
        "API gateway", "load balancing", "data pipeline",
    ]

    tech_companies = [
        "Google", "Microsoft", "Apple", "Amazon", "Meta", "Netflix",
        "Nvidia", "OpenAI", "Anthropic", "DeepMind", "Databricks",
        "Snowflake", "Stripe", "Cloudflare", "Vercel", "Supabase",
        "HashiCorp", "Confluent", "Elastic", "JetBrains",
    ]

    products = [
        "ChatGPT", "GitHub Copilot", "AWS Lambda", "Google Cloud Run",
        "Azure Functions", "VS Code", "IntelliJ IDEA", "Chrome",
        "Android", "iOS", "Windows", "Linux", "macOS",
        "Terraform", "Ansible", "Jenkins", "GitLab CI",
    ]

    tech_people = [
        "Linus Torvalds", "Guido van Rossum", "James Gosling",
        "Brendan Eich", "Anders Hejlsberg", "Yann LeCun",
        "Geoffrey Hinton", "Andrew Ng", "Fei-Fei Li", "Demis Hassabis",
        "Sam Altman", "Dario Amodei", "Satya Nadella", "Sundar Pichai",
        "Jensen Huang", "Tim Cook",
    ]

    tech_templates = [
        ("{person} created {lang} at {company}.", ["PERSON", "TECH_TERM", "ORG"]),
        ("{company} released {product} built with {framework}.", ["ORG", "PRODUCT", "TECH_TERM"]),
        ("The {concept} model was trained using {framework} in {lang}.", ["TECH_TERM", "TECH_TERM", "TECH_TERM"]),
        ("{company} uses {framework} for their {concept} infrastructure.", ["ORG", "TECH_TERM", "TECH_TERM"]),
        ("{person} presented new research on {concept} at {company}.", ["PERSON", "TECH_TERM", "ORG"]),
        ("Developers prefer {lang} and {framework} for building {concept} applications.", ["TECH_TERM", "TECH_TERM", "TECH_TERM"]),
        ("{company} announced {product} in {date}.", ["ORG", "PRODUCT", "DATE"]),
        ("The {concept} pipeline uses {lang} with {framework}.", ["TECH_TERM", "TECH_TERM", "TECH_TERM"]),
        ("{person} is the CEO of {company} which develops {product}.", ["PERSON", "ORG", "PRODUCT"]),
        ("{company} migrated from {lang} to {lang2} for better performance.", ["ORG", "TECH_TERM", "TECH_TERM"]),
    ]

    dates = ["2023", "2024", "2025", "January 2025", "March 2024",
             "Q4 2024", "late 2023", "September 2025", "2026"]

    for _ in range(1000):
        tpl, labels = random.choice(tech_templates)
        person = random.choice(tech_people)
        company = random.choice(tech_companies)
        lang = random.choice(languages)
        lang2 = random.choice([l for l in languages if l != lang])
        framework = random.choice(frameworks)
        concept = random.choice(tech_concepts)
        product = random.choice(products)
        date = random.choice(dates)

        text = tpl.format(
            person=person, company=company, lang=lang, lang2=lang2,
            framework=framework, concept=concept, product=product, date=date,
        )

        entities = []
        used_positions = set()
        tech_term_count = 0
        for label in labels:
            if label == "PERSON":
                target = person
            elif label == "ORG":
                target = company
            elif label == "PRODUCT":
                target = product
            elif label == "DATE":
                target = date
            elif label == "TECH_TERM":
                # Cycle through: lang, framework, concept, lang2
                tech_targets = [lang, framework, concept, lang2]
                target = tech_targets[tech_term_count % len(tech_targets)]
                tech_term_count += 1
            else:
                continue

            idx = text.find(target)
            if idx >= 0 and idx not in used_positions:
                entities.append({
                    "start": idx, "end": idx + len(target),
                    "label": label, "text": target,
                })
                used_positions.add(idx)

        if entities:
            records.append({"text": text, "entities": entities})

    return records


def generate_geography_templates():
    """Generate Geography+ NER training sentences.

    Entity types: RIVER, MOUNTAIN, CONTINENT, LANDMARK, GPE, CARDINAL.
    """
    random.seed(SEED + 6)
    records = []

    rivers = [
        "Nile", "Amazon", "Ganges", "Yangtze", "Mississippi", "Thames",
        "Rhine", "Danube", "Mekong", "Volga", "Colorado", "Tigris",
        "Euphrates", "Seine", "Hudson", "Brahmaputra", "Indus", "Niger",
        "Congo", "Murray", "Zambezi", "Rio Grande", "Elbe", "Po", "Oder",
    ]

    mountains = [
        "Everest", "K2", "Kangchenjunga", "Mont Blanc", "Kilimanjaro",
        "Denali", "Matterhorn", "Fuji", "Elbrus", "Aconcagua",
        "Annapurna", "Rainier", "Ben Nevis", "Table Mountain", "Olympus",
        "Vesuvius", "Etna", "Pinatubo", "Krakatoa", "Mauna Kea",
    ]

    continents = [
        "Asia", "Europe", "North America", "South America", "Africa",
        "Antarctica", "Oceania", "Australia",
    ]

    landmarks = [
        "Eiffel Tower", "Taj Mahal", "Great Wall of China", "Colosseum",
        "Machu Picchu", "Statue of Liberty", "Big Ben",
        "Sydney Opera House", "Stonehenge", "Pyramids of Giza",
        "Angkor Wat", "Petra", "Christ the Redeemer", "Burj Khalifa",
        "Golden Gate Bridge", "Tower of London", "Acropolis",
        "Hagia Sophia", "Forbidden City", "Red Fort",
    ]

    gpes = [
        "France", "India", "China", "Italy", "Peru", "Egypt", "Japan",
        "Australia", "England", "Nepal", "Tanzania", "Russia", "Brazil",
        "Argentina", "Germany", "United States", "Kenya", "Mexico",
        "Cambodia", "Jordan", "Turkey", "Greece", "Canada", "Spain",
    ]

    nums = [
        "6,650", "6,400", "2,525", "6,300", "3,730", "346", "1,230",
        "2,860", "4,350", "3,530", "2,330", "1,900", "1,826", "776",
        "8,849", "8,611", "8,586", "4,808", "5,895", "6,190",
    ]

    geo_templates = [
        ("The {river} flows through {gpe} for approximately {num} kilometers.", ["RIVER", "GPE", "CARDINAL"]),
        ("{mountain} in {continent} stands at {num} meters above sea level.", ["MOUNTAIN", "CONTINENT", "CARDINAL"]),
        ("Tourists flock to the {landmark} in {gpe} every year.", ["LANDMARK", "GPE"]),
        ("{river} originates in the {mountain} range and empties into the sea.", ["RIVER", "MOUNTAIN"]),
        ("The {continent} has diverse geography including the {river} basin.", ["CONTINENT", "RIVER"]),
        ("The {landmark} attracts millions of visitors to {gpe}.", ["LANDMARK", "GPE"]),
        ("{mountain} is the highest peak in {continent}.", ["MOUNTAIN", "CONTINENT"]),
        ("The {river} is {num} kilometers long and crosses several countries.", ["RIVER", "CARDINAL"]),
        ("Near the {landmark}, the {river} passes through {gpe}.", ["LANDMARK", "RIVER", "GPE"]),
        ("{gpe} is home to the {landmark} and the {mountain} range.", ["GPE", "LANDMARK", "MOUNTAIN"]),
        ("Explorers crossed the {river} to reach {mountain} in {continent}.", ["RIVER", "MOUNTAIN", "CONTINENT"]),
        ("The {river} delta in {gpe} supports {num} people.", ["RIVER", "GPE", "CARDINAL"]),
        ("{continent} contains famous landmarks such as the {landmark}.", ["CONTINENT", "LANDMARK"]),
        ("The summit of {mountain} in {gpe} was first reached in 1953.", ["MOUNTAIN", "GPE"]),
        ("Climbing {mountain} requires crossing the {river} valley.", ["MOUNTAIN", "RIVER"]),
    ]

    for _ in range(600):
        tpl, labels = random.choice(geo_templates)
        river = random.choice(rivers)
        mountain = random.choice(mountains)
        continent = random.choice(continents)
        landmark = random.choice(landmarks)
        gpe = random.choice(gpes)
        num = random.choice(nums)

        text = tpl.format(
            river=river, mountain=mountain, continent=continent,
            landmark=landmark, gpe=gpe, num=num,
        )

        entities = []
        used_positions = set()
        for label in labels:
            if label == "RIVER":
                target = river
            elif label == "MOUNTAIN":
                target = mountain
            elif label == "CONTINENT":
                target = continent
            elif label == "LANDMARK":
                target = landmark
            elif label == "GPE":
                target = gpe
            elif label == "CARDINAL":
                target = num
            else:
                continue

            idx = text.find(target)
            if idx >= 0 and idx not in used_positions:
                entities.append({
                    "start": idx, "end": idx + len(target),
                    "label": label, "text": target,
                })
                used_positions.add(idx)

        if entities:
            records.append({"text": text, "entities": entities})

    return records


def generate_industry_templates():
    """Generate Industry/Sector NER training sentences.

    Entity types: INDUSTRY_SECTOR, ORG, GPE, MONEY, PERCENT, DATE.
    """
    random.seed(SEED + 7)
    records = []

    sectors = [
        "Technology", "Pharmaceuticals", "Automotive", "Semiconductor",
        "Banking", "Insurance", "Real Estate", "Energy", "Oil and Gas",
        "Consumer Goods", "Retail", "Healthcare", "Aerospace", "Defense",
        "Telecommunications", "Agriculture", "Mining", "Construction",
        "Hospitality", "Education", "Entertainment", "Media", "Logistics",
        "Transportation", "Chemicals", "Biotechnology", "Fintech",
        "Cybersecurity", "Renewable Energy", "Electric Vehicles",
        "Artificial Intelligence", "Cloud Computing", "E-commerce",
        "Gaming", "Food and Beverage",
    ]

    companies = [
        "Google", "Microsoft", "Apple", "Amazon", "Tesla", "Samsung",
        "Toyota", "Pfizer", "JPMorgan", "Goldman Sachs", "Nvidia",
        "Intel", "Boeing", "Lockheed Martin", "AT&T", "Verizon",
        "Walmart", "Johnson & Johnson", "ExxonMobil", "Shell",
    ]

    gpes = [
        "United States", "China", "India", "Germany", "Japan",
        "United Kingdom", "South Korea", "France", "Brazil", "Canada",
        "Singapore", "Australia", "Switzerland", "Israel", "Sweden",
    ]

    percents = [
        "5%", "8.3%", "12%", "15.7%", "3.2%", "22%", "7.5%", "18%",
        "4.1%", "9.8%", "25%", "11.4%", "6.7%", "30%", "2.9%",
    ]

    money_amounts = [
        "$5.2 billion", "$94.8 billion", "$12.5 million", "$450 billion",
        "$7.5 trillion", "$250 million", "$1.8 billion", "$3.5 trillion",
        "$500 million", "$42 billion",
    ]

    dates = [
        "2024", "2025", "2026", "Q3 2025", "Q1 2026", "the fiscal year 2025",
        "January 2026", "March 2025", "last year", "the past decade",
    ]

    industry_templates = [
        ("The {sector} sector grew {percent} in {date}.", ["INDUSTRY_SECTOR", "PERCENT", "DATE"]),
        ("{company} is a leader in the {sector} industry worldwide.", ["ORG", "INDUSTRY_SECTOR"]),
        ("Global {sector} revenue is expected to reach {money} by {date}.", ["INDUSTRY_SECTOR", "MONEY", "DATE"]),
        ("The {sector} and {sector2} industries are converging rapidly.", ["INDUSTRY_SECTOR", "INDUSTRY_SECTOR"]),
        ("Investors are bullish on the {sector} sector in {gpe}.", ["INDUSTRY_SECTOR", "GPE"]),
        ("{gpe} dominates the global {sector} market with {percent} share.", ["GPE", "INDUSTRY_SECTOR", "PERCENT"]),
        ("{company} expanded its {sector} division by {percent} in {date}.", ["ORG", "INDUSTRY_SECTOR", "PERCENT", "DATE"]),
        ("The {sector} industry in {gpe} attracted {money} in investments.", ["INDUSTRY_SECTOR", "GPE", "MONEY"]),
        ("{sector} companies raised {money} in venture funding during {date}.", ["INDUSTRY_SECTOR", "MONEY", "DATE"]),
        ("{company} is pivoting from {sector} to {sector2}.", ["ORG", "INDUSTRY_SECTOR", "INDUSTRY_SECTOR"]),
    ]

    for _ in range(500):
        tpl, labels = random.choice(industry_templates)
        sector = random.choice(sectors)
        sector2 = random.choice([s for s in sectors if s != sector])
        company = random.choice(companies)
        gpe = random.choice(gpes)
        percent = random.choice(percents)
        money = random.choice(money_amounts)
        date = random.choice(dates)

        text = tpl.format(
            sector=sector, sector2=sector2, company=company,
            gpe=gpe, percent=percent, money=money, date=date,
        )

        entities = []
        used_positions = set()
        sector_count = 0
        for label in labels:
            if label == "INDUSTRY_SECTOR":
                target = sector if sector_count == 0 else sector2
                sector_count += 1
            elif label == "ORG":
                target = company
            elif label == "GPE":
                target = gpe
            elif label == "PERCENT":
                target = percent
            elif label == "MONEY":
                target = money
            elif label == "DATE":
                target = date
            else:
                continue

            idx = text.find(target)
            if idx >= 0 and idx not in used_positions:
                entities.append({
                    "start": idx, "end": idx + len(target),
                    "label": label, "text": target,
                })
                used_positions.add(idx)

        if entities:
            records.append({"text": text, "entities": entities})

    return records


def generate_stock_templates():
    """Generate Stock/Ticker NER training sentences.

    Entity types: STOCK_TICKER, STOCK_EXCHANGE, ORG, MONEY, PERCENT, DATE.
    """
    random.seed(SEED + 8)
    records = []

    tickers = [
        "AAPL", "TSLA", "GOOGL", "MSFT", "AMZN", "NVDA", "META", "NFLX",
        "AMD", "INTC", "ORCL", "CRM", "UBER", "ABNB", "SHOP", "SQ",
        "COIN", "PYPL", "JPM", "GS", "BAC", "WMT", "DIS", "BA",
        "F", "GM", "RELIANCE", "TCS", "INFY", "HDFCBANK", "WIPRO",
        "TATAMOTORS", "ASIANPAINTS", "ITC", "BAJFINANCE", "SBIN", "LT",
        "SUNPHARMA",
    ]

    exchanges = [
        "NYSE", "NASDAQ", "BSE", "NSE", "LSE", "TSE", "HKEX",
        "SGX", "ASX", "Euronext", "Shanghai Stock Exchange",
        "Shenzhen Stock Exchange",
    ]

    companies = [
        "Apple", "Tesla", "Alphabet", "Microsoft", "Amazon", "Nvidia",
        "Meta", "Netflix", "AMD", "Intel", "Oracle", "Salesforce",
        "Uber", "Airbnb", "Shopify", "Block", "Coinbase", "PayPal",
        "JPMorgan Chase", "Goldman Sachs", "Bank of America", "Walmart",
        "Disney", "Boeing", "Reliance Industries", "Tata Consultancy",
        "Infosys", "HDFC Bank", "Wipro", "Tata Motors",
    ]

    percents = [
        "2.5%", "5%", "7.3%", "3.8%", "12%", "1.2%", "8.5%", "4.7%",
        "15.3%", "6.1%", "0.8%", "9.2%", "11.5%", "3.4%", "18%",
    ]

    prices = [
        "$185.50", "$245.30", "$142.80", "$378.90", "$175.20",
        "$890.40", "$512.60", "$310.75", "$72.30", "$156.45",
        "$2,450", "$1,890", "$3,200", "$445.80", "$98.60",
    ]

    dates = [
        "today", "Monday", "last week", "Q4 2025", "January 2026",
        "this morning", "after hours", "in early trading", "2025",
        "the past month",
    ]

    stock_templates = [
        ("{ticker} listed on {exchange} surged {percent} after quarterly earnings.", ["STOCK_TICKER", "STOCK_EXCHANGE", "PERCENT"]),
        ("Shares of {ticker} on the {exchange} closed at {price}.", ["STOCK_TICKER", "STOCK_EXCHANGE", "MONEY"]),
        ("{ticker} and {ticker2} were the top gainers on {exchange} {date}.", ["STOCK_TICKER", "STOCK_TICKER", "STOCK_EXCHANGE", "DATE"]),
        ("The {exchange} saw record trading volumes in {date}.", ["STOCK_EXCHANGE", "DATE"]),
        ("{company} trades as {ticker} on the {exchange}.", ["ORG", "STOCK_TICKER", "STOCK_EXCHANGE"]),
        ("{ticker} fell {percent} on the {exchange} {date}.", ["STOCK_TICKER", "PERCENT", "STOCK_EXCHANGE", "DATE"]),
        ("Analysts upgraded {ticker} with a target price of {price}.", ["STOCK_TICKER", "MONEY"]),
        ("{company} ({ticker}) reported revenue beating estimates on the {exchange}.", ["ORG", "STOCK_TICKER", "STOCK_EXCHANGE"]),
        ("The {exchange} index gained {percent} {date}.", ["STOCK_EXCHANGE", "PERCENT", "DATE"]),
        ("{ticker} hit a 52-week high of {price} on the {exchange}.", ["STOCK_TICKER", "MONEY", "STOCK_EXCHANGE"]),
    ]

    for _ in range(500):
        tpl, labels = random.choice(stock_templates)
        ticker = random.choice(tickers)
        ticker2 = random.choice([t for t in tickers if t != ticker])
        exchange = random.choice(exchanges)
        company = random.choice(companies)
        percent = random.choice(percents)
        price = random.choice(prices)
        date = random.choice(dates)

        text = tpl.format(
            ticker=ticker, ticker2=ticker2, exchange=exchange,
            company=company, percent=percent, price=price, date=date,
        )

        entities = []
        used_positions = set()
        ticker_count = 0
        for label in labels:
            if label == "STOCK_TICKER":
                target = ticker if ticker_count == 0 else ticker2
                ticker_count += 1
            elif label == "STOCK_EXCHANGE":
                target = exchange
            elif label == "ORG":
                target = company
            elif label == "PERCENT":
                target = percent
            elif label == "MONEY":
                target = price
            elif label == "DATE":
                target = date
            else:
                continue

            idx = text.find(target)
            if idx >= 0 and idx not in used_positions:
                entities.append({
                    "start": idx, "end": idx + len(target),
                    "label": label, "text": target,
                })
                used_positions.add(idx)

        if entities:
            records.append({"text": text, "entities": entities})

    return records


def generate_scientific_templates():
    """Generate Scientific NER training sentences.

    Entity types: CHEMICAL_FORMULA, UNIT_OF_MEASURE, SCIENTIFIC_TERM, CARDINAL.
    """
    random.seed(SEED + 9)
    records = []

    formulas = [
        "H2O", "CO2", "NaCl", "C6H12O6", "H2SO4", "HCl", "NaOH",
        "CH4", "O2", "N2", "NH3", "C2H5OH", "Fe2O3", "CaCO3",
        "KMnO4", "C3H8", "NO2", "SO2", "HNO3", "Na2CO3", "MgO",
        "Al2O3", "SiO2", "PbO2", "ZnSO4", "CuSO4", "AgNO3",
        "BaSO4", "KCl", "LiOH",
    ]

    units = [
        "kg", "g", "mg", "mol/L", "Pa", "kPa", "atm", "MHz",
        "GHz", "nm", "mm", "cm", "m", "km", "eV", "J", "kJ",
        "W", "kW", "mA", "V", "Hz", "dB", "ppm", "mol",
    ]

    temp_units = [
        "100 degrees Celsius", "25 degrees Celsius", "0 degrees Celsius",
        "-40 degrees Celsius", "500 degrees Celsius", "37 degrees Celsius",
        "1000 degrees Celsius", "200 degrees Celsius", "350 degrees Celsius",
        "77 K", "273 K", "373 K", "4 K", "300 K",
    ]

    terms = [
        "photosynthesis", "mitochondria", "ribosome", "chloroplast",
        "genome", "chromosome", "enzyme", "catalyst", "isotope",
        "polymer", "allotrope", "electrolysis", "osmosis", "diffusion",
        "refraction", "entropy", "enthalpy", "frequency", "wavelength",
        "amplitude", "velocity", "acceleration", "density", "viscosity",
        "conductivity",
    ]

    nums = [
        "5.0", "12.3", "0.5", "100", "250", "3.14", "9.81", "6.022",
        "1.008", "2.71", "0.001", "50", "1000", "8.314", "1.38",
    ]

    sci_templates = [
        ("The reaction of {formula1} and {formula2} produces {formula3} at {temp}.", ["CHEMICAL_FORMULA", "CHEMICAL_FORMULA", "CHEMICAL_FORMULA", "UNIT_OF_MEASURE"]),
        ("The sample weighed {num} {unit} and was heated to {temp}.", ["CARDINAL", "UNIT_OF_MEASURE", "UNIT_OF_MEASURE"]),
        ("{term} occurs in the {term2} of plant cells.", ["SCIENTIFIC_TERM", "SCIENTIFIC_TERM"]),
        ("The concentration was measured at {num} {unit}.", ["CARDINAL", "UNIT_OF_MEASURE"]),
        ("The experiment demonstrated {term} using a {formula} solution.", ["SCIENTIFIC_TERM", "CHEMICAL_FORMULA"]),
        ("{formula} has a molecular weight of {num} {unit}.", ["CHEMICAL_FORMULA", "CARDINAL", "UNIT_OF_MEASURE"]),
        ("The {term} process requires {formula} as a {term2}.", ["SCIENTIFIC_TERM", "CHEMICAL_FORMULA", "SCIENTIFIC_TERM"]),
        ("At {temp}, {formula} decomposes into {formula2}.", ["UNIT_OF_MEASURE", "CHEMICAL_FORMULA", "CHEMICAL_FORMULA"]),
        ("The rate of {term} was {num} {unit} per second.", ["SCIENTIFIC_TERM", "CARDINAL", "UNIT_OF_MEASURE"]),
        ("Dissolving {formula} in {formula2} demonstrates {term}.", ["CHEMICAL_FORMULA", "CHEMICAL_FORMULA", "SCIENTIFIC_TERM"]),
        ("{term} is measured in {unit} using a spectrometer.", ["SCIENTIFIC_TERM", "UNIT_OF_MEASURE"]),
        ("The {formula} crystal has a {term} of {num} {unit}.", ["CHEMICAL_FORMULA", "SCIENTIFIC_TERM", "CARDINAL", "UNIT_OF_MEASURE"]),
    ]

    for _ in range(500):
        tpl, labels = random.choice(sci_templates)
        formula1 = random.choice(formulas)
        formula2 = random.choice([f for f in formulas if f != formula1])
        formula3 = random.choice([f for f in formulas if f not in (formula1, formula2)])
        unit = random.choice(units)
        temp = random.choice(temp_units)
        term = random.choice(terms)
        term2 = random.choice([t for t in terms if t != term])
        num = random.choice(nums)

        text = tpl.format(
            formula1=formula1, formula2=formula2, formula3=formula3,
            formula=formula1, unit=unit, temp=temp,
            term=term, term2=term2, num=num,
        )

        entities = []
        used_positions = set()
        formula_count = 0
        term_count = 0
        unit_count = 0
        for label in labels:
            if label == "CHEMICAL_FORMULA":
                targets = [formula1, formula2, formula3]
                target = targets[formula_count % len(targets)]
                formula_count += 1
            elif label == "UNIT_OF_MEASURE":
                # First UNIT_OF_MEASURE might be temp or unit
                if unit_count == 0 and "{temp}" in tpl and "{unit}" not in tpl:
                    target = temp
                elif unit_count == 0 and "{unit}" in tpl:
                    target = unit
                elif unit_count == 1 and "{temp}" in tpl:
                    target = temp
                else:
                    target = unit
                unit_count += 1
            elif label == "SCIENTIFIC_TERM":
                target = term if term_count == 0 else term2
                term_count += 1
            elif label == "CARDINAL":
                target = num
            else:
                continue

            idx = text.find(target)
            if idx >= 0 and idx not in used_positions:
                entities.append({
                    "start": idx, "end": idx + len(target),
                    "label": label, "text": target,
                })
                used_positions.add(idx)

        if entities:
            records.append({"text": text, "entities": entities})

    return records


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("Generating custom NER training data...")

    print("\n[1/10] Indian real estate terms...")
    re_records = generate_real_estate_templates()
    print(f"  Generated {len(re_records)} real estate sentences")

    print("\n[2/10] INR currency amounts...")
    inr_records = generate_inr_templates()
    print(f"  Generated {len(inr_records)} INR currency sentences")

    print("\n[3/10] Standard entities (DATE, MONEY, CARDINAL, mixed)...")
    std_records = generate_standard_entity_templates()
    print(f"  Generated {len(std_records)} standard entity sentences")

    print("\n[4/10] Education domain (institutions, degrees, courses)...")
    edu_records = generate_education_templates()
    print(f"  Generated {len(edu_records)} education sentences")

    print("\n[5/10] Real estate expansion (developers, amenities, more cities)...")
    re_exp_records = generate_real_estate_expansion()
    print(f"  Generated {len(re_exp_records)} expanded real estate sentences")

    print("\n[6/10] CS/Tech domain (languages, frameworks, companies)...")
    tech_records = generate_cs_tech_templates()
    print(f"  Generated {len(tech_records)} CS/tech sentences")

    print("\n[7/10] Geography+ (rivers, mountains, continents, landmarks)...")
    geo_records = generate_geography_templates()
    print(f"  Generated {len(geo_records)} geography sentences")

    print("\n[8/10] Industry/Sector...")
    industry_records = generate_industry_templates()
    print(f"  Generated {len(industry_records)} industry sentences")

    print("\n[9/10] Stock/Ticker (tickers, exchanges)...")
    stock_records = generate_stock_templates()
    print(f"  Generated {len(stock_records)} stock/ticker sentences")

    print("\n[10/10] Scientific (formulas, units, terminology)...")
    science_records = generate_scientific_templates()
    print(f"  Generated {len(science_records)} scientific sentences")

    # Combine and split
    all_records = (
        re_records + inr_records + std_records
        + edu_records + re_exp_records + tech_records
        + geo_records + industry_records + stock_records + science_records
    )
    random.seed(SEED)
    random.shuffle(all_records)

    split_idx = int(len(all_records) * 0.8)
    train_records = all_records[:split_idx]
    dev_records = all_records[split_idx:]

    # Write output
    for split_name, recs in [("train", train_records), ("validation", dev_records)]:
        out_file = OUTPUT_DIR / f"{split_name}.jsonl"
        with open(out_file, "w") as f:
            for rec in recs:
                f.write(json.dumps(rec) + "\n")
        print(f"\n  {split_name}: {len(recs)} records → {out_file}")

    # Print entity distribution
    label_counts = {}
    for rec in all_records:
        for ent in rec["entities"]:
            label_counts[ent["label"]] = label_counts.get(ent["label"], 0) + 1

    print(f"\n{'=' * 60}")
    print("Custom Data Summary")
    print(f"{'=' * 60}")
    print(f"  Total sentences: {len(all_records)}")
    print(f"  Train: {len(train_records)}, Dev: {len(dev_records)}")
    print(f"\n  Entity distribution:")
    for label, count in sorted(label_counts.items(), key=lambda x: -x[1]):
        print(f"    {label:20s}  {count:,}")
    print(f"\nNext step: python 02_convert_to_spacy.py  (re-run to include custom data)")


if __name__ == "__main__":
    main()
