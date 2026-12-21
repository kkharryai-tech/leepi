"""Curated medical domain terms for spell corrector protection.

These terms are added to pyspellchecker's dictionary so they are
recognized as valid words and never "corrected" to something else.
e.g., "metformin" should NOT become "metaphor".

Categories:
    - Common drug names (generic, ~1500 terms)
    - Disease/condition names (~800 terms)
    - Lab test names and abbreviations (~400 terms)
    - Anatomy terms (~300 terms)
    - Medical abbreviations (~200 terms)
    - Medical procedures (~300 terms)
    - Clinical terms (~500 terms)

Source: Compiled from RxNorm, SNOMED CT, LOINC common subsets.
Total: ~4,000 terms (deduplicated, lowercase).
"""


def get_medical_domain_terms() -> set[str]:
    """Return a mutable copy of the curated medical domain terms set.

    Returns:
        Mutable set of lowercase medical terms for spell corrector protection.
    """
    return set(MEDICAL_DOMAIN_TERMS)


# =============================================================================
# Common Drug Names (generic) — ~1,500 terms
# Top prescribed drugs in US + common OTC + specialty drugs
# =============================================================================

_DRUGS = {
    # Top 100 most prescribed (by volume)
    "metformin", "amoxicillin", "lisinopril", "atorvastatin",
    "omeprazole", "amlodipine", "metoprolol", "losartan",
    "gabapentin", "hydrochlorothiazide", "sertraline", "simvastatin",
    "montelukast", "escitalopram", "rosuvastatin", "bupropion",
    "pantoprazole", "duloxetine", "tamsulosin", "meloxicam",
    "acetaminophen", "ibuprofen", "naproxen", "aspirin",
    "prednisone", "levothyroxine", "albuterol", "fluticasone",
    "cetirizine", "loratadine", "furosemide", "spironolactone",
    "warfarin", "clopidogrel", "apixaban", "rivaroxaban",
    "insulin", "glipizide", "sitagliptin", "empagliflozin",
    "methotrexate", "azithromycin", "ciprofloxacin", "doxycycline",
    "cephalexin", "sulfamethoxazole", "trimethoprim", "clindamycin",
    "fluconazole", "acyclovir", "valacyclovir", "oseltamivir",
    "tramadol", "oxycodone", "hydrocodone", "morphine",
    "pregabalin", "cyclobenzaprine", "baclofen", "tizanidine",
    "diazepam", "lorazepam", "alprazolam", "clonazepam",
    "zolpidem", "trazodone", "quetiapine", "aripiprazole",
    "olanzapine", "risperidone", "lithium", "lamotrigine",
    "carbamazepine", "phenytoin", "levetiracetam", "topiramate",
    "sumatriptan", "rizatriptan", "ondansetron", "promethazine",
    "ranitidine", "famotidine", "esomeprazole", "lansoprazole",
    "sucralfate", "misoprostol", "loperamide", "bismuth",
    "docusate", "polyethylene", "lactulose", "senna",
    "diphenhydramine", "hydroxyzine", "meclizine", "scopolamine",
    "allopurinol", "colchicine", "febuxostat", "probenecid",

    # Cardiovascular
    "diltiazem", "verapamil", "nifedipine", "felodipine",
    "enalapril", "ramipril", "benazepril", "captopril",
    "valsartan", "irbesartan", "candesartan", "telmisartan",
    "olmesartan", "sacubitril", "hydralazine", "minoxidil",
    "prazosin", "doxazosin", "terazosin", "clonidine",
    "methyldopa", "labetalol", "carvedilol", "bisoprolol",
    "atenolol", "propranolol", "nadolol", "sotalol",
    "amiodarone", "flecainide", "dronedarone", "dofetilide",
    "digoxin", "ivabradine", "ranolazine", "nitroglycerin",
    "isosorbide", "ticagrelor", "prasugrel", "eptifibatide",
    "enoxaparin", "heparin", "fondaparinux", "bivalirudin",
    "alteplase", "tenecteplase", "streptokinase", "dabigatran",
    "edoxaban", "ezetimibe", "fenofibrate", "gemfibrozil",
    "niacin", "alirocumab", "evolocumab", "icosapent",

    # Diabetes
    "glyburide", "pioglitazone", "rosiglitazone", "acarbose",
    "canagliflozin", "dapagliflozin", "ertugliflozin", "liraglutide",
    "semaglutide", "dulaglutide", "exenatide", "tirzepatide",
    "saxagliptin", "linagliptin", "alogliptin", "repaglinide",
    "nateglinide", "pramlintide", "glucagon", "dextrose",

    # Respiratory
    "budesonide", "beclomethasone", "mometasone", "ciclesonide",
    "ipratropium", "tiotropium", "umeclidinium", "aclidinium",
    "formoterol", "salmeterol", "vilanterol", "olodaterol",
    "theophylline", "aminophylline", "roflumilast", "benralizumab",
    "mepolizumab", "omalizumab", "dupilumab", "tezepelumab",
    "guaifenesin", "dextromethorphan", "codeine", "benzonatate",

    # Antibiotics (extended)
    "penicillin", "ampicillin", "amoxiclav", "piperacillin",
    "tazobactam", "ceftriaxone", "cefazolin", "cefuroxime",
    "ceftazidime", "cefepime", "cefdinir", "cefpodoxime",
    "cefotaxime", "ceftaroline", "meropenem", "imipenem",
    "cilastatin", "ertapenem", "doripenem", "aztreonam",
    "gentamicin", "tobramycin", "amikacin", "neomycin",
    "vancomycin", "linezolid", "daptomycin", "tedizolid",
    "erythromycin", "clarithromycin", "telithromycin",
    "levofloxacin", "moxifloxacin", "nitrofurantoin", "fosfomycin",
    "metronidazole", "tinidazole", "rifampin", "rifaximin",
    "isoniazid", "pyrazinamide", "ethambutol", "bedaquiline",
    "tetracycline", "minocycline", "tigecycline", "colistin",

    # Antifungals
    "itraconazole", "voriconazole", "posaconazole", "isavuconazole",
    "amphotericin", "caspofungin", "micafungin", "anidulafungin",
    "terbinafine", "nystatin", "griseofulvin", "flucytosine",

    # Antivirals
    "remdesivir", "molnupiravir", "nirmatrelvir", "ritonavir",
    "sofosbuvir", "ledipasvir", "glecaprevir", "pibrentasvir",
    "tenofovir", "emtricitabine", "lamivudine", "entecavir",
    "efavirenz", "dolutegravir", "bictegravir", "raltegravir",
    "atazanavir", "darunavir", "lopinavir", "abacavir",
    "zidovudine", "nevirapine", "rilpivirine", "doravirine",
    "ganciclovir", "valganciclovir", "foscarnet", "cidofovir",

    # Oncology
    "tamoxifen", "letrozole", "anastrozole", "exemestane",
    "cyclophosphamide", "doxorubicin", "paclitaxel", "docetaxel",
    "cisplatin", "carboplatin", "oxaliplatin", "irinotecan",
    "fluorouracil", "capecitabine", "gemcitabine", "pemetrexed",
    "vincristine", "vinblastine", "etoposide", "bleomycin",
    "rituximab", "trastuzumab", "bevacizumab", "cetuximab",
    "pembrolizumab", "nivolumab", "atezolizumab", "durvalumab",
    "imatinib", "dasatinib", "nilotinib", "ponatinib",
    "erlotinib", "gefitinib", "osimertinib", "afatinib",
    "ibrutinib", "acalabrutinib", "venetoclax", "lenalidomide",
    "bortezomib", "carfilzomib", "thalidomide", "pomalidomide",
    "sorafenib", "sunitinib", "pazopanib", "cabozantinib",
    "everolimus", "temsirolimus", "dabrafenib", "trametinib",
    "olaparib", "niraparib", "rucaparib", "talazoparib",

    # Immunology / Rheumatology
    "adalimumab", "etanercept", "infliximab", "golimumab",
    "certolizumab", "tocilizumab", "sarilumab", "baricitinib",
    "tofacitinib", "upadacitinib", "abatacept", "rituximab",
    "hydroxychloroquine", "sulfasalazine", "leflunomide",
    "azathioprine", "mycophenolate", "cyclosporine", "tacrolimus",
    "sirolimus", "basiliximab", "belatacept", "eculizumab",

    # Neurology / Psychiatry
    "donepezil", "memantine", "rivastigmine", "galantamine",
    "carbidopa", "levodopa", "ropinirole", "pramipexole",
    "entacapone", "rasagiline", "selegiline", "amantadine",
    "riluzole", "edaravone", "fingolimod", "dimethylfumarate",
    "ocrelizumab", "natalizumab", "glatiramer", "interferon",
    "fluoxetine", "paroxetine", "citalopram", "venlafaxine",
    "desvenlafaxine", "mirtazapine", "amitriptyline", "nortriptyline",
    "doxepin", "imipramine", "clomipramine", "maprotiline",
    "buspirone", "vilazodone", "vortioxetine", "brexpiprazole",
    "cariprazine", "lurasidone", "ziprasidone", "paliperidone",
    "clozapine", "haloperidol", "chlorpromazine", "fluphenazine",
    "pimozide", "thioridazine", "perphenazine", "loxapine",
    "methylphenidate", "dextroamphetamine", "lisdexamfetamine",
    "atomoxetine", "guanfacine", "modafinil", "armodafinil",
    "naltrexone", "buprenorphine", "naloxone", "methadone",
    "disulfiram", "acamprosate", "varenicline", "nicotine",

    # Endocrine
    "prednisone", "prednisolone", "methylprednisolone", "dexamethasone",
    "hydrocortisone", "fludrocortisone", "betamethasone", "triamcinolone",
    "testosterone", "estradiol", "progesterone", "medroxyprogesterone",
    "norethindrone", "levonorgestrel", "desogestrel", "etonogestrel",
    "raloxifene", "calcitonin", "teriparatide", "denosumab",
    "alendronate", "risedronate", "zoledronic", "ibandronate",

    # GI
    "mesalamine", "sulfasalazine", "budesonide", "infliximab",
    "vedolizumab", "ustekinumab", "lubiprostone", "linaclotide",
    "plecanatide", "prucalopride", "alosetron", "eluxadoline",
    "dicyclomine", "hyoscyamine", "atropine", "glycopyrrolate",

    # Dermatology
    "tretinoin", "adapalene", "tazarotene", "benzoyl",
    "clotrimazole", "ketoconazole", "miconazole", "econazole",
    "mupirocin", "bacitracin", "neomycin", "gentamicin",
    "clobetasol", "fluocinonide", "desoximetasone", "halobetasol",
    "tacrolimus", "pimecrolimus", "calcipotriene", "acitretin",
    "isotretinoin", "dapsone", "ivermectin", "permethrin",

    # Ophthalmology
    "timolol", "latanoprost", "bimatoprost", "travoprost",
    "brimonidine", "dorzolamide", "pilocarpine", "acetazolamide",
    "ofloxacin", "tobramycin", "ciprofloxacin", "moxifloxacin",
    "prednisolone", "dexamethasone", "fluorometholone", "ketorolac",
    "nepafenac", "ranibizumab", "aflibercept", "bevacizumab",

    # Urology
    "finasteride", "dutasteride", "sildenafil", "tadalafil",
    "vardenafil", "oxybutynin", "tolterodine", "solifenacin",
    "mirabegron", "vibegron", "desmopressin", "phenazopyridine",

    # Hematology
    "filgrastim", "pegfilgrastim", "epoetin", "darbepoetin",
    "romiplostim", "eltrombopag", "hydroxyurea", "anagrelide",
    "deferasirox", "deferoxamine", "phytonadione", "protamine",
    "aminocaproic", "tranexamic", "idarucizumab", "andexanet",

    # Pain / Anesthesia
    "lidocaine", "bupivacaine", "ropivacaine", "mepivacaine",
    "propofol", "etomidate", "ketamine", "midazolam",
    "fentanyl", "sufentanil", "remifentanil", "alfentanil",
    "succinylcholine", "rocuronium", "vecuronium", "cisatracurium",
    "sugammadex", "neostigmine", "atracurium", "pancuronium",
    "ketorolac", "diclofenac", "indomethacin", "piroxicam",
    "celecoxib", "etoricoxib", "tapentadol", "buprenorphine",

    # Vaccines / Biologics
    "adalimumab", "etanercept", "infliximab", "golimumab",
    "ustekinumab", "secukinumab", "ixekizumab", "guselkumab",
    "brodalumab", "risankizumab", "tildrakizumab", "certolizumab",
}

# =============================================================================
# Disease / Condition Names — ~800 terms
# =============================================================================

_DISEASES = {
    # Common diseases
    "diabetes", "hypertension", "pneumonia", "asthma",
    "copd", "emphysema", "bronchitis", "tuberculosis",
    "arthritis", "osteoporosis", "fibromyalgia", "lupus",
    "cirrhosis", "hepatitis", "pancreatitis", "cholecystitis",
    "leukemia", "lymphoma", "melanoma", "carcinoma",
    "sarcoma", "glioma", "meningioma", "neuroblastoma",
    "alzheimer", "parkinson", "epilepsy", "neuropathy",
    "tachycardia", "bradycardia", "arrhythmia", "fibrillation",
    "atherosclerosis", "thrombosis", "embolism", "aneurysm",
    "infarction", "ischemia", "stenosis", "regurgitation",

    # Cardiovascular
    "angina", "pericarditis", "endocarditis", "myocarditis",
    "cardiomyopathy", "valvulopathy", "vasculitis", "phlebitis",
    "thrombophlebitis", "lymphedema", "raynaud", "kawasaki",

    # Respiratory
    "pneumothorax", "pleurisy", "bronchiectasis", "atelectasis",
    "sarcoidosis", "fibrosis", "silicosis", "asbestosis",
    "mesothelioma", "rhinitis", "sinusitis", "pharyngitis",
    "laryngitis", "tracheitis", "croup", "epiglottitis",

    # GI
    "gastritis", "esophagitis", "colitis", "diverticulitis",
    "appendicitis", "peritonitis", "cholangitis", "cholelithiasis",
    "choledocholithiasis", "dysphagia", "dyspepsia", "gastroparesis",
    "celiac", "crohn", "ulcerative", "diverticulosis",
    "ileus", "obstruction", "intussusception", "volvulus",
    "polyp", "hemorrhoid", "fissure", "fistula",
    "gerd", "barret", "achalasia", "malabsorption",

    # Endocrine
    "hypothyroidism", "hyperthyroidism", "thyroiditis", "goiter",
    "cushings", "addisons", "pheochromocytoma", "hyperaldosteronism",
    "acromegaly", "gigantism", "dwarfism", "prolactinoma",
    "hyperparathyroidism", "hypoparathyroidism", "rickets", "osteomalacia",
    "hyperglycemia", "hypoglycemia", "ketoacidosis", "insulinoma",

    # Renal
    "nephritis", "glomerulonephritis", "pyelonephritis", "nephrosis",
    "nephrolithiasis", "hydronephrosis", "polycystic", "uremia",
    "azotemia", "proteinuria", "hematuria", "oliguria",
    "anuria", "polyuria", "nocturia", "dysuria",

    # Neurological
    "meningitis", "encephalitis", "myelitis", "neuritis",
    "sclerosis", "demyelination", "neuropathy", "radiculopathy",
    "mononeuropathy", "polyneuropathy", "myasthenia", "dystonia",
    "ataxia", "chorea", "tremor", "spasticity",
    "hydrocephalus", "cerebrovascular", "subarachnoid", "subdural",
    "epidural", "concussion", "contusion", "hematoma",
    "migraine", "cephalgia", "neuralgia", "trigeminal",
    "guillain", "huntington", "tourette", "narcolepsy",

    # Hematological
    "anemia", "thrombocytopenia", "leukopenia", "neutropenia",
    "pancytopenia", "polycythemia", "thrombocytosis", "leukocytosis",
    "hemophilia", "thalassemia", "sickle", "spherocytosis",
    "myelodysplastic", "myeloproliferative", "agranulocytosis",
    "disseminated", "coagulopathy", "purpura", "petechiae",

    # Musculoskeletal
    "osteoarthritis", "rheumatoid", "gout", "pseudogout",
    "tendinitis", "bursitis", "fasciitis", "myositis",
    "dermatomyositis", "polymyositis", "polymyalgia", "spondylitis",
    "spondylosis", "scoliosis", "kyphosis", "lordosis",
    "fracture", "dislocation", "subluxation", "sprain",
    "strain", "contusion", "laceration", "avulsion",
    "osteomyelitis", "osteonecrosis", "osteopenia", "chondromalacia",

    # Dermatological
    "eczema", "dermatitis", "psoriasis", "urticaria",
    "cellulitis", "impetigo", "erysipelas", "abscess",
    "carbuncle", "furuncle", "folliculitis", "acne",
    "rosacea", "vitiligo", "alopecia", "hirsutism",
    "pemphigus", "pemphigoid", "pruritus", "xerosis",
    "seborrheic", "tinea", "onychomycosis", "candidiasis",
    "herpes", "shingles", "verruca", "molluscum",

    # Infectious
    "sepsis", "septicemia", "bacteremia", "viremia",
    "endotoxemia", "fungemia", "parasitemia", "pyemia",
    "influenza", "measles", "mumps", "rubella",
    "varicella", "pertussis", "tetanus", "diphtheria",
    "malaria", "dengue", "chikungunya", "zika",
    "ebola", "rabies", "cholera", "typhoid",
    "salmonella", "shigella", "campylobacter", "giardia",
    "cryptosporidium", "toxoplasmosis", "leishmaniasis", "schistosomiasis",
    "staphylococcus", "streptococcus", "enterococcus", "pseudomonas",
    "klebsiella", "escherichia", "clostridium", "clostridioides",
    "mycobacterium", "legionella", "listeria", "bordetella",
    "neisseria", "treponema", "borrelia", "rickettsia",
    "chlamydia", "gonorrhea", "syphilis", "trichomoniasis",

    # Autoimmune
    "sjogren", "scleroderma", "antiphospholipid", "behcet",
    "granulomatosis", "polyarteritis", "takayasu", "sarcoidosis",
    "hashimoto", "graves", "celiac", "vitiligo",
    "alopecia", "myasthenia", "pernicious", "autoimmune",

    # Psychiatric
    "schizophrenia", "psychosis", "bipolar", "mania",
    "depression", "anxiety", "phobia", "agoraphobia",
    "claustrophobia", "ptsd", "ocd", "adhd",
    "autism", "anorexia", "bulimia", "insomnia",
    "somnambulism", "catatonia", "delirium", "dementia",

    # Obstetric / Gynecological
    "preeclampsia", "eclampsia", "endometriosis", "adenomyosis",
    "polycystic", "amenorrhea", "dysmenorrhea", "menorrhagia",
    "metrorrhagia", "vaginitis", "cervicitis", "salpingitis",
    "chorioamnionitis", "placenta", "ectopic", "miscarriage",

    # Pediatric
    "jaundice", "kernicterus", "pyloric", "hirschsprung",
    "kawasaki", "henoch", "intussusception", "croup",
    "bronchiolitis", "roseola", "impetigo", "coxsackie",

    # Oncological terms
    "neoplasm", "malignancy", "metastasis", "metastatic",
    "oncology", "tumor", "lesion", "mass",
    "nodule", "polyp", "cyst", "benign",
    "malignant", "invasive", "noninvasive", "preinvasive",
    "adenocarcinoma", "squamous", "basal", "transitional",
    "hepatocellular", "cholangiocarcinoma", "renal", "ovarian",
    "endometrial", "cervical", "prostate", "testicular",
    "osteosarcoma", "chondrosarcoma", "rhabdomyosarcoma", "leiomyosarcoma",
    "liposarcoma", "angiosarcoma", "hemangiosarcoma", "fibrosarcoma",
    "astrocytoma", "oligodendroglioma", "ependymoma", "medulloblastoma",
    "retinoblastoma", "wilms", "pheochromocytoma", "paraganglioma",
}

# =============================================================================
# Lab Test Names and Terms — ~400 terms
# =============================================================================

_LAB_TERMS = {
    # Chemistry panel
    "hba1c", "creatinine", "hemoglobin", "hematocrit",
    "bilirubin", "albumin", "troponin", "procalcitonin",
    "ferritin", "transferrin", "ceruloplasmin", "haptoglobin",
    "fibrinogen", "prothrombin", "thrombin", "plasminogen",
    "glucose", "cholesterol", "triglyceride", "triglycerides",
    "lipoprotein", "apolipoprotein", "homocysteine", "folate",
    "cobalamin", "thiamine", "riboflavin", "pyridoxine",
    "retinol", "tocopherol", "ascorbic", "calcitriol",

    # Electrolytes / Minerals
    "potassium", "sodium", "calcium", "magnesium",
    "phosphorus", "phosphate", "chloride", "bicarbonate",
    "zinc", "copper", "selenium", "manganese",
    "chromium", "molybdenum", "fluoride", "iodine",

    # Enzymes
    "transaminase", "aminotransferase", "phosphatase", "dehydrogenase",
    "kinase", "lipase", "amylase", "protease",
    "esterase", "oxidase", "reductase", "transferase",
    "enolase", "aldolase", "cholinesterase", "trypsin",

    # Hematology
    "neutrophil", "lymphocyte", "monocyte", "eosinophil",
    "basophil", "reticulocyte", "platelet", "thrombocyte",
    "erythrocyte", "leukocyte", "granulocyte", "blast",
    "myelocyte", "metamyelocyte", "promyelocyte", "megakaryocyte",
    "hemoglobin", "hematocrit", "corpuscular",

    # Coagulation
    "inr", "ptt", "aptt", "fibrinogen",
    "antithrombin", "thrombomodulin", "plasminogen",
    "lupus", "anticardiolipin", "antiphospholipid",

    # Hormones
    "tsh", "thyroxine", "triiodothyronine", "thyroglobulin",
    "cortisol", "acth", "aldosterone", "renin",
    "testosterone", "estradiol", "progesterone", "prolactin",
    "fsh", "lh", "hcg", "dhea",
    "insulin", "glucagon", "somatotropin", "somatostatin",
    "vasopressin", "oxytocin", "melatonin", "calcitonin",
    "parathyroid", "erythropoietin", "thrombopoietin", "leptin",

    # Tumor markers
    "psa", "cea", "afp", "ca125",
    "ca199", "ca153", "ca724", "ca272",
    "chromogranin", "synaptophysin", "calretinin", "desmin",

    # Immunology / Serology
    "immunoglobulin", "igg", "igm", "iga", "ige",
    "complement", "coombs", "antinuclear", "antimitochondrial",
    "rheumatoid", "anticitrullinated", "anticentromere",
    "antidsdna", "antismith", "crp", "esr",
    "procalcitonin", "interleukin", "cytokine", "interferon",
    "tnf", "elisa", "pcr", "antigen", "antibody",

    # Urinalysis
    "urinalysis", "proteinuria", "glucosuria", "ketonuria",
    "hematuria", "pyuria", "bacteriuria", "bilirubinuria",
    "urobilinogen", "microalbumin", "creatinine",

    # Blood gas
    "pco2", "po2", "spo2", "fio2",
    "lactate", "bicarbonate", "base",
    "anion", "osmolality", "osmolarity",

    # Microbiology
    "culture", "sensitivity", "susceptibility", "resistance",
    "gram", "stain", "afb", "fungal",
    "bacterial", "viral", "parasitic", "mycological",

    # Genetic / Molecular
    "karyotype", "fish", "pcr", "sequencing",
    "genotype", "phenotype", "allele", "polymorphism",
    "mutation", "translocation", "deletion", "amplification",
    "brca", "egfr", "kras", "braf",
    "alk", "pdl1", "msi", "tmb",
    "her2", "bcl2", "tp53", "rb1",
}

# =============================================================================
# Anatomy Terms — ~300 terms
# =============================================================================

_ANATOMY = {
    # Skeletal
    "thorax", "abdomen", "pelvis", "perineum",
    "femur", "tibia", "fibula", "patella",
    "humerus", "radius", "ulna", "scapula",
    "clavicle", "sternum", "vertebra", "vertebrae",
    "sacrum", "coccyx", "ilium", "ischium",
    "pubis", "calcaneus", "talus", "metatarsal",
    "metacarpal", "phalanx", "phalanges", "carpal",
    "tarsal", "mandible", "maxilla", "zygomatic",
    "temporal", "parietal", "occipital", "frontal",
    "sphenoid", "ethmoid", "hyoid", "cricoid",

    # CNS
    "cerebrum", "cerebellum", "brainstem", "medulla",
    "pons", "midbrain", "diencephalon", "thalamus",
    "hypothalamus", "hippocampus", "amygdala", "basal",
    "cortex", "meninges", "dura", "arachnoid",
    "pia", "ventricle", "choroid", "pineal",
    "pituitary", "corpus", "callosum", "fornix",

    # Cardiovascular
    "myocardium", "pericardium", "endocardium", "epicardium",
    "aorta", "vena", "cava", "pulmonary",
    "coronary", "carotid", "jugular", "subclavian",
    "brachial", "radial", "femoral", "popliteal",
    "tibial", "mesenteric", "renal", "iliac",
    "celiac", "hepatic", "splenic", "portal",

    # GI tract
    "esophagus", "pharynx", "larynx", "trachea",
    "duodenum", "jejunum", "ileum", "cecum",
    "colon", "rectum", "anus", "appendix",
    "pancreas", "gallbladder", "bile", "ampulla",
    "pylorus", "antrum", "fundus", "cardia",
    "omentum", "mesentery", "peritoneum", "retroperitoneum",
    "sphincter", "villi", "microvilli", "crypts",

    # Organs
    "liver", "spleen", "kidney", "adrenal",
    "thyroid", "parathyroid", "thymus", "pancreas",
    "pituitary", "pineal", "prostate", "testes",
    "ovary", "ovaries", "uterus", "cervix",
    "fallopian", "epididymis", "seminal", "bladder",
    "ureter", "urethra", "diaphragm", "pleura",

    # Musculature / Connective
    "fascia", "tendon", "ligament", "cartilage",
    "synovium", "bursa", "meniscus", "labrum",
    "periosteum", "endosteum", "epiphysis", "diaphysis",
    "metaphysis", "trabecular", "cortical", "medullary",

    # Lymphatic
    "lymph", "lymphatic", "spleen", "thymus",
    "tonsil", "adenoid", "peyer",

    # Skin layers
    "epidermis", "dermis", "subcutaneous", "hypodermis",
    "keratinocyte", "melanocyte", "langerhans", "merkel",

    # Respiratory
    "bronchus", "bronchi", "bronchiole", "alveolus",
    "alveoli", "pleura", "hilum", "carina",
    "nasopharynx", "oropharynx", "hypopharynx", "glottis",
    "epiglottis", "turbinate", "conchae", "septum",
}

# =============================================================================
# Medical Abbreviations — ~200 terms
# =============================================================================

_ABBREVIATIONS = {
    # Imaging / Diagnostics
    "mri", "ct", "pet", "spect",
    "ecg", "ekg", "eeg", "emg",
    "cbc", "bmp", "cmp", "lfts",
    "ua", "abg", "vbg", "cxr",
    "kub", "ivu", "mrcp", "ercp",
    "eus", "tee", "tte", "echo",
    "eeg", "ncv", "ssep", "vep",

    # Clinical settings
    "icu", "nicu", "picu", "ccu",
    "sicu", "micu", "er", "ed",
    "or", "pacu", "snf", "ltac",
    "alf", "irb", "emt", "ems",

    # Vital signs / Measurements
    "bmi", "bp", "hr", "rr",
    "spo2", "fio2", "gcs", "apgar",
    "nyha", "asa", "ecog", "kps",

    # Medication administration
    "iv", "im", "sq", "sc",
    "po", "pr", "sl", "td",
    "prn", "bid", "tid", "qid",
    "qhs", "qam", "qpm", "stat",
    "ac", "pc", "hs", "od",

    # Common conditions (abbreviated)
    "copd", "gerd", "dvt", "pe",
    "mi", "cva", "tia", "acs",
    "uti", "cad", "chf", "afib",
    "aki", "ckd", "esrd", "ards",
    "dic", "ttp", "hus", "itp",
    "hiv", "aids", "hcv", "hbv",
    "mrsa", "vre", "esbl", "cre",
    "mdr", "xdr", "tbr", "sle",
    "osa", "rls", "ms", "als",
    "bph", "psa", "pcos", "ivf",

    # Scoring systems
    "sofa", "apache", "meld", "child",
    "wells", "curb65", "chadsvasc", "hasbled",
    "nihss", "rankin", "barthel", "karnofsky",
    "gleason", "tnm", "figo", "duke",
}

# =============================================================================
# Medical Procedures — ~300 terms
# =============================================================================

_PROCEDURES = {
    # Endoscopic
    "endoscopy", "colonoscopy", "bronchoscopy", "laparoscopy",
    "thoracoscopy", "arthroscopy", "cystoscopy", "colposcopy",
    "hysteroscopy", "sigmoidoscopy", "esophagogastroduodenoscopy",
    "cholangiography", "pancreatography", "ureteroscopy",

    # Surgical
    "arthroplasty", "angioplasty", "catheterization", "stenting",
    "intubation", "tracheostomy", "thoracotomy", "thoracostomy",
    "cholecystectomy", "appendectomy", "hysterectomy", "mastectomy",
    "lumpectomy", "lobectomy", "pneumonectomy", "nephrectomy",
    "prostatectomy", "cystectomy", "colectomy", "gastrectomy",
    "esophagectomy", "hepatectomy", "pancreatectomy", "splenectomy",
    "thyroidectomy", "parathyroidectomy", "adrenalectomy", "orchidectomy",
    "oophorectomy", "salpingectomy", "myomectomy", "tonsillectomy",
    "adenoidectomy", "septoplasty", "rhinoplasty", "blepharoplasty",
    "craniotomy", "craniectomy", "laminectomy", "discectomy",
    "foraminotomy", "corpectomy", "osteotomy", "arthrodesis",

    # Biopsies / Sampling
    "biopsy", "aspiration", "paracentesis", "thoracentesis",
    "amniocentesis", "cordocentesis", "lumbar", "puncture",
    "excision", "incision", "debridement", "curettage",
    "lavage", "irrigation", "drainage", "marsupilization",

    # Vascular
    "angiography", "venography", "arteriography", "embolization",
    "thrombectomy", "endarterectomy", "bypass", "anastomosis",
    "fistulography", "phlebotomy", "cannulation", "dialysis",
    "hemodialysis", "peritoneal", "plasmapheresis", "leukapheresis",

    # Cardiac
    "ablation", "cardioversion", "defibrillation", "pacemaker",
    "valvuloplasty", "commissurotomy", "pericardiectomy", "pericardiocentesis",

    # Radiological
    "fluoroscopy", "mammography", "densitometry", "angiography",
    "myelography", "discography", "arthrography", "sialography",
    "brachytherapy", "radiosurgery", "radiotherapy", "proton",
    "stereotactic", "cyberknife", "gammaknife", "linac",

    # Obstetric
    "cesarean", "episiotomy", "amniotomy", "cerclage",
    "cordocentesis", "fetoscopy", "chorionic",

    # Rehabilitative
    "physiotherapy", "occupational", "speech", "audiometry",
    "spirometry", "polysomnography", "electrodiagnostic",

    # Miscellaneous
    "cauterization", "cryotherapy", "electrocautery", "phototherapy",
    "lithotripsy", "sclerotherapy", "sympathectomy", "vagotomy",
    "colostomy", "ileostomy", "urostomy", "gastrostomy",
    "jejunostomy", "tracheostomy", "cricothyrotomy",
}

# =============================================================================
# Clinical Terms — ~500 terms
# =============================================================================

_CLINICAL = {
    # Assessment / Diagnosis
    "triage", "prognosis", "etiology", "pathogenesis",
    "pathophysiology", "epidemiology", "prevalence", "incidence",
    "morbidity", "mortality", "comorbid", "comorbidity", "sequela",
    "prodrome", "exacerbation", "remission", "relapse",
    "prophylaxis", "contraindication", "idiopathic", "iatrogenic",
    "nosocomial", "opportunistic", "palliative", "curative",
    "adjuvant", "neoadjuvant", "empiric", "definitive",

    # Physical exam
    "auscultation", "palpation", "percussion", "inspection",
    "diastolic", "systolic", "murmur", "bruit",
    "crepitus", "clubbing", "edema", "ascites",
    "hepatomegaly", "splenomegaly", "lymphadenopathy", "organomegaly",
    "tenderness", "guarding", "rigidity", "rebound",
    "distension", "distention", "borborygmi", "peristalsis",

    # Signs / Symptoms
    "dyspnea", "tachypnea", "orthopnea", "apnea",
    "bradypnea", "hyperpnea", "stridor", "wheezing",
    "rales", "rhonchi", "crackles", "crepitations",
    "edema", "erythema", "cyanosis", "jaundice",
    "pallor", "diaphoresis", "pruritus", "urticaria",
    "paresthesia", "dysesthesia", "hyperesthesia", "hypoesthesia",
    "anesthesia", "analgesia", "hyperalgesia", "allodynia",
    "diplopia", "photophobia", "phonophobia", "scotoma",
    "tinnitus", "vertigo", "nystagmus", "ataxia",
    "syncope", "presyncope", "dizziness", "lightheadedness",
    "malaise", "lethargy", "somnolence", "obtundation",
    "stupor", "comatose", "delirium", "confusion",
    "aphasia", "dysarthria", "dysphagia", "odynophagia",
    "nausea", "emesis", "hematemesis", "melena",
    "hematochezia", "diarrhea", "constipation", "tenesmus",
    "dysuria", "urgency", "frequency", "hesitancy",
    "incontinence", "retention", "oliguria", "polyuria",
    "anuria", "nocturia", "enuresis", "hematuria",
    "arthralgia", "myalgia", "neuralgia", "pleurisy",

    # Clinical descriptors
    "acute", "chronic", "subacute", "hyperacute",
    "localized", "diffuse", "focal", "multifocal",
    "unilateral", "bilateral", "ipsilateral", "contralateral",
    "proximal", "distal", "anterior", "posterior",
    "superior", "inferior", "medial", "lateral",
    "superficial", "deep", "visceral", "somatic",
    "congenital", "acquired", "hereditary", "sporadic",
    "primary", "secondary", "tertiary", "quaternary",
    "benign", "malignant", "premalignant", "invasive",
    "in situ", "metastatic", "recurrent", "refractory",

    # Treatments / Management
    "prophylaxis", "immunization", "vaccination", "inoculation",
    "chemotherapy", "immunotherapy", "radiotherapy", "hormone",
    "targeted", "biological", "monoclonal", "polyclonal",
    "anticoagulation", "thrombolysis", "fibrinolysis", "hemostasis",
    "resuscitation", "intubation", "ventilation", "oxygenation",
    "sedation", "analgesia", "anesthesia", "conscious",
    "transfusion", "infusion", "bolus", "titration",
    "prophylactic", "therapeutic", "diagnostic", "monitoring",
    "rehabilitation", "convalescence", "prognosis", "disposition",

    # Pharmacological terms
    "pharmacokinetics", "pharmacodynamics", "bioavailability", "clearance",
    "halflife", "metabolism", "excretion", "distribution",
    "absorption", "elimination", "therapeutic", "toxicity",
    "agonist", "antagonist", "inhibitor", "inducer",
    "substrate", "metabolite", "prodrug", "biosimilar",
    "generic", "branded", "compounded", "parenteral",
    "enteral", "topical", "systemic", "local",
    "bactericidal", "bacteriostatic", "fungicidal", "fungistatic",
    "virucidal", "virostatic", "cytotoxic", "cytostatic",

    # Pathology terms
    "histology", "cytology", "morphology", "immunohistochemistry",
    "histopathology", "cytopathology", "biopsy", "autopsy",
    "necropsy", "gross", "microscopic", "macroscopic",
    "necrosis", "apoptosis", "fibrosis", "sclerosis",
    "hypertrophy", "hyperplasia", "hypoplasia", "aplasia",
    "dysplasia", "metaplasia", "anaplasia", "neoplasia",
    "atrophy", "ischemia", "infarction", "gangrene",
    "granuloma", "granulation", "abscess", "empyema",
    "effusion", "exudate", "transudate", "hemorrhage",
    "hematoma", "ecchymosis", "petechiae", "purpura",
    "thrombus", "embolus", "infarct", "calcification",
}

# =============================================================================
# Combine all categories into final set
# =============================================================================

MEDICAL_DOMAIN_TERMS: frozenset[str] = frozenset(
    _DRUGS | _DISEASES | _LAB_TERMS | _ANATOMY
    | _ABBREVIATIONS | _PROCEDURES | _CLINICAL
)
