#!/usr/bin/env python3
"""
Reranker Benchmark — nDCG@10, MRR@10, latency, RAM, CPU.

Modes:
  --real-docs     : 5 golden domains, 50 QA pairs (default)
  --hotpotqa      : HotpotQA BEIR academic benchmark
  --head-to-head  : Deep 3-model comparison (current vs base vs jina)
                    Tests: real-docs, multilingual, long-context, adversarial,
                    per-domain breakdown + score distribution analysis

Usage:
    python3 backend/scripts/benchmark_rerankers.py --real-docs
    python3 backend/scripts/benchmark_rerankers.py --head-to-head
    python3 backend/scripts/benchmark_rerankers.py --samples 100 --onnx
"""

import argparse
import gc
import json
import math
import os
import sys
import time
from datetime import datetime
from typing import Any

import numpy as np
import psutil

# ---------------------------------------------------------------------------
# Models to benchmark
# ---------------------------------------------------------------------------
MODELS = [
    {
        "name": "BAAI/bge-reranker-v2-m3",
        "label": "bge-v2-m3 (current)",
        "params": "568M",
        "max_length": 512,
    },
    {
        "name": "BAAI/bge-reranker-base",
        "label": "bge-reranker-base",
        "params": "278M",
        "max_length": 512,
    },
    {
        "name": "cross-encoder/ms-marco-MiniLM-L-12-v2",
        "label": "MiniLM-L12",
        "params": "33M",
        "max_length": 512,
    },
    {
        "name": "cross-encoder/ms-marco-MiniLM-L-6-v2",
        "label": "MiniLM-L6",
        "params": "22M",
        "max_length": 512,
    },
    {
        "name": "jinaai/jina-reranker-v2-base-multilingual",
        "label": "jina-v2-multi",
        "params": "278M",
        "max_length": 512,
    },
]


def get_ram_mb() -> float:
    return psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024)


# ---------------------------------------------------------------------------
# HotpotQA data loading — BEIR format from HuggingFace
# ---------------------------------------------------------------------------
def load_hotpotqa_beir(n_queries: int = 500, top_k_initial: int = 20):
    """Load HotpotQA and build (query, candidate passages) pairs.

    Uses TF-IDF as initial retrieval (simulates BM25 first stage).
    Returns list of dicts with query, candidates, qrels.
    """
    from datasets import load_dataset

    print(f"Loading HotpotQA (BEIR format) — {n_queries} queries...")

    ds = load_dataset("hotpot_qa", "fullwiki", split="validation")
    ds = ds.shuffle(seed=42).select(range(min(n_queries, len(ds))))

    benchmarks = []
    skipped = 0

    for item in ds:
        query = item["question"]
        answer = item["answer"]

        titles = item["context"]["title"]
        sentences_list = item["context"]["sentences"]

        passages = []
        relevant_indices = set()

        sf_titles = item["supporting_facts"]["title"]
        sf_indices = item["supporting_facts"]["sent_id"]
        supporting = set(zip(sf_titles, sf_indices))

        for i, (title, sents) in enumerate(zip(titles, sentences_list)):
            paragraph = " ".join(sents).strip()
            if len(paragraph) < 20:
                continue

            is_relevant = any((title, j) in supporting for j in range(len(sents)))
            passage_idx = len(passages)
            passages.append({
                "text": paragraph,
                "title": title,
            })
            if is_relevant:
                relevant_indices.add(passage_idx)

        if not relevant_indices or len(passages) < 3:
            skipped += 1
            continue

        benchmarks.append({
            "query": query,
            "answer": answer,
            "passages": passages,
            "relevant_indices": relevant_indices,
        })

    print(f"  Loaded {len(benchmarks)} queries ({skipped} skipped — too few passages)")
    return benchmarks


# ---------------------------------------------------------------------------
# Real document loading — RAGAS golden docs + 50 QA pairs
# ---------------------------------------------------------------------------

# Import golden docs/QA from ragas_benchmark (inline to avoid heavy deps)
GOLDEN_DOCUMENTS = [
    {
        "id": "solar_system",
        "title": "The Solar System — Complete Guide",
        "content": """THE SOLAR SYSTEM — COMPLETE REFERENCE GUIDE

The Solar System consists of the Sun and everything that orbits it, including eight planets, dwarf planets, moons, asteroids, comets, and other small bodies.

Mercury is the smallest planet and closest to the Sun, with a diameter of 4,879 km. It has no atmosphere and temperatures range from -180°C at night to 430°C during the day. Mercury completes one orbit around the Sun in just 88 Earth days. Despite being closest to the Sun, Mercury is not the hottest planet — Venus holds that distinction.

Venus is the second planet from the Sun and the hottest planet in the Solar System with surface temperatures of about 465°C. This extreme heat is caused by a runaway greenhouse effect from its thick atmosphere of carbon dioxide. Venus rotates in the opposite direction to most planets (retrograde rotation), and a day on Venus (243 Earth days) is longer than its year (225 Earth days). Venus is often called Earth's "sister planet" due to similar size and mass.

Earth is the third planet from the Sun and the only known planet to support life. It has a diameter of 12,742 km, orbits the Sun in 365.25 days, and has one natural satellite — the Moon. Earth's atmosphere is composed of 78% nitrogen, 21% oxygen, and 1% other gases. The planet's axial tilt of 23.5 degrees causes seasons. Earth's magnetic field, generated by its liquid iron outer core, protects the planet from solar wind.

Mars is the fourth planet, known as the Red Planet due to iron oxide (rust) on its surface. Mars has the tallest volcano in the Solar System — Olympus Mons, standing 21.9 km tall (nearly 3 times the height of Mount Everest). Mars has two small moons: Phobos and Deimos. The Martian day (sol) is 24 hours and 37 minutes. Mars has thin atmosphere of 95% carbon dioxide.

Jupiter is the largest planet with a diameter of 139,820 km — more than 11 times Earth's diameter. It has at least 95 known moons, including the four Galilean moons: Io, Europa, Ganymede, and Callisto. The Great Red Spot is a massive storm that has been raging for at least 400 years. Jupiter's mass is 318 times that of Earth and it takes 11.86 Earth years to orbit the Sun.

Saturn is the sixth planet and is famous for its extensive ring system, which is made primarily of ice particles, rocky debris, and dust. Saturn has at least 146 known moons, the most of any planet. Its largest moon, Titan, has a thick atmosphere and liquid methane lakes on its surface. Saturn's density is less than water — it would float if placed in a sufficiently large body of water.

Uranus is the seventh planet and rotates on its side, with an axial tilt of 98 degrees. It was the first planet discovered using a telescope, found by William Herschel in 1781. Uranus has 27 known moons, all named after characters from Shakespeare and Alexander Pope. Its blue-green color comes from methane in its atmosphere.

Neptune is the eighth and farthest planet from the Sun, located about 4.5 billion km away. It has the strongest winds in the Solar System, reaching speeds of 2,100 km/h. Neptune has 16 known moons, with Triton being the largest. Triton orbits Neptune in the opposite direction (retrograde), suggesting it was captured from the Kuiper Belt. Neptune takes 164.8 Earth years to complete one orbit around the Sun.

The Asteroid Belt lies between Mars and Jupiter and contains millions of rocky bodies. The largest object is Ceres, which is classified as a dwarf planet with a diameter of about 940 km. The total mass of the asteroid belt is less than 4% of the Moon's mass.

Pluto was reclassified as a dwarf planet in 2006 by the International Astronomical Union (IAU). It has five known moons: Charon, Nix, Hydra, Kerberos, and Styx. Pluto's orbit is highly elliptical, and at times it is closer to the Sun than Neptune.""",
    },
    {
        "id": "world_war_2",
        "title": "World War II — Historical Overview",
        "content": """WORLD WAR II — COMPREHENSIVE HISTORICAL OVERVIEW

World War II (1939-1945) was the deadliest conflict in human history, with an estimated 70-85 million fatalities. It involved more than 30 countries and was fought on multiple continents.

The war in Europe began on September 1, 1939, when Nazi Germany, led by Adolf Hitler, invaded Poland. Britain and France declared war on Germany on September 3, 1939. Germany's military strategy, known as Blitzkrieg (lightning war), relied on fast-moving armored divisions supported by air power. By June 1940, Germany had conquered France, Belgium, the Netherlands, Denmark, and Norway.

The Battle of Britain (July-October 1940) was the first major military campaign fought entirely by air forces. The Royal Air Force (RAF) defended Britain against large-scale attacks by the German Luftwaffe. Despite being outnumbered, the RAF's use of radar technology and the cracking of German Enigma codes by Alan Turing's team at Bletchley Park proved decisive. Germany failed to achieve air superiority and abandoned plans to invade Britain.

Operation Barbarossa, launched on June 22, 1941, was the German invasion of the Soviet Union — the largest military operation in history. Initially successful, the invasion stalled at the Battle of Stalingrad (August 1942 - February 1943), which became a turning point. The Soviet victory at Stalingrad cost Germany approximately 800,000 casualties and marked the beginning of the German retreat.

Japan attacked Pearl Harbor on December 7, 1941, bringing the United States into the war. The surprise attack destroyed or damaged 19 Navy ships including 8 battleships, and killed 2,403 Americans. This led President Franklin D. Roosevelt to declare war on Japan, calling December 7 "a date which will live in infamy."

D-Day (June 6, 1944) — the Allied invasion of Normandy, France — was the largest seaborne invasion in history. Over 156,000 Allied troops from the US, UK, Canada, and other nations landed on five beaches: Utah, Omaha, Gold, Juno, and Sword. The operation, codenamed Operation Overlord, began the liberation of Western Europe.

The Holocaust was the systematic, state-sponsored persecution and murder of six million Jews by the Nazi regime. Additionally, millions of Roma, disabled people, political prisoners, and others were killed. Major concentration and extermination camps included Auschwitz-Birkenau, Treblinka, Sobibor, and Dachau.

The war in Europe ended on May 8, 1945 (V-E Day) with Germany's unconditional surrender. Hitler had committed suicide in his bunker in Berlin on April 30, 1945. The war in the Pacific ended on September 2, 1945 (V-J Day) after the United States dropped atomic bombs on Hiroshima (August 6, killing approximately 80,000 immediately) and Nagasaki (August 9, killing approximately 40,000 immediately). Japan surrendered on August 15, 1945.

The Nuremberg Trials (1945-1946) prosecuted prominent leaders of Nazi Germany for war crimes and crimes against humanity. The United Nations was established on October 24, 1945, to prevent future conflicts. The Marshall Plan (1948) provided over $13 billion (approximately $150 billion in 2023 dollars) in economic aid to rebuild Western European economies.""",
    },
    {
        "id": "human_biology",
        "title": "Human Biology — Essential Systems",
        "content": """HUMAN BIOLOGY — ESSENTIAL BODY SYSTEMS

The Cardiovascular System: The human heart beats approximately 100,000 times per day, pumping about 7,570 liters (2,000 gallons) of blood. The heart has four chambers: right atrium, right ventricle, left atrium, and left ventricle. Blood travels through approximately 96,560 km (60,000 miles) of blood vessels. Red blood cells carry oxygen using hemoglobin and live for about 120 days. An adult has approximately 5 liters of blood. Average resting heart rate is 60-100 beats per minute. Blood pressure is measured in two numbers: systolic (when heart contracts, normal <120 mmHg) and diastolic (when heart relaxes, normal <80 mmHg). High blood pressure (hypertension) is defined as consistently above 130/80 mmHg.

The Respiratory System: The lungs contain approximately 300 million alveoli, providing a surface area of about 70 square meters for gas exchange. Normal respiratory rate is 12-20 breaths per minute at rest. Tidal volume (normal breath) is about 500 mL. Total lung capacity is approximately 6 liters. The diaphragm is the primary muscle of respiration. Oxygen diffuses from alveoli into pulmonary capillaries, while carbon dioxide diffuses in the opposite direction. The bronchial tree divides approximately 23 times from the trachea to the alveoli.

The Nervous System: The human brain contains approximately 86 billion neurons, each connected to thousands of other neurons via synapses. The brain weighs about 1.4 kg (3 pounds) and uses 20% of the body's oxygen despite being only 2% of body weight. The spinal cord is approximately 45 cm long and 1.3 cm in diameter. Nerve impulses can travel at speeds up to 120 meters per second (268 mph). The peripheral nervous system has 31 pairs of spinal nerves and 12 pairs of cranial nerves. The brain processes pain signals in about 0.25 seconds.

The Digestive System: The digestive tract is approximately 9 meters (30 feet) long from mouth to anus. The stomach can hold up to 1.5 liters of food and produces about 2 liters of hydrochloric acid per day with a pH of 1.5-3.5. The small intestine is about 6 meters long with a surface area of 250 square meters due to villi and microvilli. Food typically takes 24-72 hours to pass through the entire digestive system. The liver, the largest internal organ, weighs about 1.5 kg and performs over 500 metabolic functions. The pancreas produces both digestive enzymes and hormones (insulin and glucagon).

The Musculoskeletal System: The adult human skeleton has 206 bones. Babies are born with approximately 270 bones, some of which fuse together during development. The femur (thigh bone) is the longest and strongest bone, about 48 cm long. The stapes in the middle ear is the smallest bone, only 3 mm long. The human body has over 600 named muscles, which make up 40-50% of body weight. The strongest muscle by force is the masseter (jaw muscle). The gluteus maximus is the largest muscle by volume.

The Immune System: The human body has multiple defense layers. The skin, the largest organ (about 2 square meters in adults, weighing 3.6 kg), serves as the first physical barrier. White blood cells (leukocytes) include neutrophils (most abundant, 60-70%), lymphocytes (20-40%, including T-cells and B-cells), monocytes (2-8%), eosinophils (1-4%), and basophils (<1%). The thymus gland, located behind the sternum, is where T-cells mature. Antibodies (immunoglobulins) come in five classes: IgG, IgA, IgM, IgD, and IgE. A fever is a natural immune response — temperatures above 37.5°C (99.5°F) help fight infection by slowing bacterial growth.""",
    },
    {
        "id": "machine_learning",
        "title": "Machine Learning — Fundamentals and Applications",
        "content": """MACHINE LEARNING — COMPREHENSIVE FUNDAMENTALS

Machine Learning (ML) is a subset of Artificial Intelligence (AI) that enables computers to learn from data without being explicitly programmed. The term was coined by Arthur Samuel in 1959.

Supervised Learning uses labeled training data to learn a mapping from inputs to outputs. Common algorithms include:
- Linear Regression: Predicts continuous values by fitting a line (y = wx + b). Used for house price prediction, stock forecasting. R-squared measures fit quality (1.0 = perfect).
- Logistic Regression: Despite its name, it's a classification algorithm. Uses the sigmoid function sigma(z) = 1/(1+e^(-z)) to predict probabilities. Used for spam detection, disease diagnosis.
- Decision Trees: Tree-like structures making sequential decisions. Split nodes based on information gain (entropy reduction) or Gini impurity. Prone to overfitting without pruning.
- Random Forest: Ensemble of decision trees using bagging (bootstrap aggregating). Typically uses 100-500 trees. Reduces overfitting compared to single trees. Feature importance scores available.
- Support Vector Machines (SVM): Finds optimal hyperplane maximizing margin between classes. Kernel trick maps data to higher dimensions for non-linear separation.
- k-Nearest Neighbors (k-NN): Instance-based learning. Classifies based on majority vote of k nearest training examples.

Unsupervised Learning finds patterns in unlabeled data:
- K-Means Clustering: Partitions data into k clusters by minimizing within-cluster variance. Time complexity: O(nkt) where n=samples, k=clusters, t=iterations.
- Principal Component Analysis (PCA): Dimensionality reduction technique.
- DBSCAN: Density-based clustering that can find arbitrarily shaped clusters.

Deep Learning uses neural networks with multiple layers:
- CNN: Specialized for image processing. LeNet (1998), AlexNet (2012, won ImageNet), VGG (2014), ResNet (2015, 152 layers).
- RNN: Process sequential data. LSTM (Long Short-Term Memory, 1997) solves vanishing gradient problem with gates (forget, input, output).
- Transformers (2017): "Attention Is All You Need" paper by Vaswani et al. Self-attention mechanism. BERT (2018, bidirectional), GPT series (2018-2024, autoregressive).

Key ML Concepts:
- Bias-Variance Tradeoff: Total error = bias^2 + variance + irreducible noise.
- Regularization: L1 (Lasso), L2 (Ridge), Dropout (typically 20-50%).
- Gradient Descent: Learning rate typically starts at 0.001-0.01. Adam optimizer (2014) adapts learning rates per parameter.""",
    },
    {
        "id": "economics",
        "title": "Economics — Core Principles and Systems",
        "content": """ECONOMICS — FUNDAMENTAL PRINCIPLES AND SYSTEMS

Economics is the social science studying production, distribution, and consumption of goods and services.

Supply and Demand: The most fundamental concept. Price elasticity of demand (PED) measures responsiveness: PED = % change in quantity demanded / % change in price. Elastic goods (PED > 1) include luxury items; inelastic goods (PED < 1) include necessities like insulin.

Gross Domestic Product (GDP): The total monetary value of all finished goods and services. The United States had a GDP of approximately $25.5 trillion in 2022. China was second at approximately $18 trillion.

Inflation: The Federal Reserve targets 2% annual inflation. Hyperinflation occurred in Zimbabwe (2008, peak rate of 79.6 billion percent per month), Weimar Germany (1923), and Venezuela (2018).

Monetary Policy: Central banks control money supply and interest rates. Tools include: open market operations, reserve requirements, discount rate, and quantitative easing (QE).

Fiscal Policy: Government use of spending and taxation. The fiscal multiplier measures the total economic impact per dollar of government spending — estimated between 0.5 and 2.5.

International Trade: The World Trade Organization (WTO), established in 1995, has 164 member nations.

Market Structures: The Herfindahl-Hirschman Index (HHI) measures market concentration: <1,500 = competitive, 1,500-2,500 = moderately concentrated, >2,500 = highly concentrated.

Banking and Finance: The money multiplier = 1/reserve requirement. An inverted yield curve has predicted every US recession since 1955 with one false positive. Lehman Brothers was the largest bankruptcy in US history at $639 billion in assets.""",
    },
]

GOLDEN_QA_PAIRS = [
    {"doc_id": "solar_system", "question": "What is the diameter of Mercury and how long is its orbital period?", "ground_truth": "Mercury has a diameter of 4,879 km and completes one orbit around the Sun in 88 Earth days."},
    {"doc_id": "solar_system", "question": "Why is Venus hotter than Mercury despite being farther from the Sun?", "ground_truth": "Venus is hotter due to a runaway greenhouse effect caused by its thick atmosphere of carbon dioxide."},
    {"doc_id": "solar_system", "question": "What is the composition of Earth's atmosphere?", "ground_truth": "78% nitrogen, 21% oxygen, and 1% other gases."},
    {"doc_id": "solar_system", "question": "How tall is Olympus Mons on Mars?", "ground_truth": "21.9 km tall, nearly 3 times the height of Mount Everest."},
    {"doc_id": "solar_system", "question": "What are Jupiter's Galilean moons?", "ground_truth": "Io, Europa, Ganymede, and Callisto."},
    {"doc_id": "solar_system", "question": "Why would Saturn float in water?", "ground_truth": "Saturn's density is less than water."},
    {"doc_id": "solar_system", "question": "Who discovered Uranus and when?", "ground_truth": "William Herschel in 1781."},
    {"doc_id": "solar_system", "question": "What are the wind speeds on Neptune?", "ground_truth": "Speeds of 2,100 km/h, the strongest in the Solar System."},
    {"doc_id": "solar_system", "question": "When was Pluto reclassified and how many moons does it have?", "ground_truth": "Reclassified in 2006. Five moons: Charon, Nix, Hydra, Kerberos, and Styx."},
    {"doc_id": "solar_system", "question": "What is the largest object in the Asteroid Belt?", "ground_truth": "Ceres, a dwarf planet with a diameter of about 940 km."},
    {"doc_id": "world_war_2", "question": "When did Germany invade Poland and what was their military strategy called?", "ground_truth": "September 1, 1939. Blitzkrieg (lightning war)."},
    {"doc_id": "world_war_2", "question": "What role did Alan Turing play in WWII?", "ground_truth": "Cracked the German Enigma codes at Bletchley Park."},
    {"doc_id": "world_war_2", "question": "How many casualties did Germany suffer at the Battle of Stalingrad?", "ground_truth": "Approximately 800,000 casualties."},
    {"doc_id": "world_war_2", "question": "How many ships were damaged at Pearl Harbor and how many Americans were killed?", "ground_truth": "19 Navy ships damaged, 2,403 Americans killed."},
    {"doc_id": "world_war_2", "question": "What were the five beaches on D-Day?", "ground_truth": "Utah, Omaha, Gold, Juno, and Sword."},
    {"doc_id": "world_war_2", "question": "How many Jews were killed in the Holocaust?", "ground_truth": "Six million Jews."},
    {"doc_id": "world_war_2", "question": "When did Hitler die and how?", "ground_truth": "Suicide in his bunker on April 30, 1945."},
    {"doc_id": "world_war_2", "question": "How many people were killed immediately by the atomic bombs?", "ground_truth": "Hiroshima ~80,000, Nagasaki ~40,000."},
    {"doc_id": "world_war_2", "question": "What was the Marshall Plan and how much aid did it provide?", "ground_truth": "Over $13 billion in economic aid to rebuild Western Europe."},
    {"doc_id": "world_war_2", "question": "What was the estimated total death toll of World War II?", "ground_truth": "70-85 million fatalities."},
    {"doc_id": "human_biology", "question": "How many times does the human heart beat per day?", "ground_truth": "Approximately 100,000 times per day, pumping about 7,570 liters of blood."},
    {"doc_id": "human_biology", "question": "What is the normal blood pressure reading?", "ground_truth": "Systolic below 120 mmHg and diastolic below 80 mmHg."},
    {"doc_id": "human_biology", "question": "How many alveoli are in the lungs?", "ground_truth": "Approximately 300 million alveoli, 70 square meters surface area."},
    {"doc_id": "human_biology", "question": "How many neurons does the human brain contain?", "ground_truth": "Approximately 86 billion neurons."},
    {"doc_id": "human_biology", "question": "How long is the digestive tract?", "ground_truth": "Approximately 9 meters (30 feet). 24-72 hours transit time."},
    {"doc_id": "human_biology", "question": "How many bones does an adult human have vs. a baby?", "ground_truth": "Adult: 206 bones. Baby: approximately 270 bones."},
    {"doc_id": "human_biology", "question": "What is the smallest bone in the human body?", "ground_truth": "The stapes in the middle ear, 3 mm long."},
    {"doc_id": "human_biology", "question": "What percentage of white blood cells are neutrophils?", "ground_truth": "60-70% of leukocytes."},
    {"doc_id": "human_biology", "question": "How much does the liver weigh and how many functions does it perform?", "ground_truth": "About 1.5 kg, over 500 metabolic functions."},
    {"doc_id": "human_biology", "question": "What percentage of body oxygen does the brain use?", "ground_truth": "20% of oxygen despite being only 2% of body weight."},
    {"doc_id": "machine_learning", "question": "Who coined the term 'machine learning' and when?", "ground_truth": "Arthur Samuel in 1959."},
    {"doc_id": "machine_learning", "question": "What is the sigmoid function formula?", "ground_truth": "sigma(z) = 1/(1+e^(-z))."},
    {"doc_id": "machine_learning", "question": "How many trees does a Random Forest typically use?", "ground_truth": "100-500 trees."},
    {"doc_id": "machine_learning", "question": "What is the time complexity of K-Means clustering?", "ground_truth": "O(nkt) where n=samples, k=clusters, t=iterations."},
    {"doc_id": "machine_learning", "question": "When was the Transformer architecture introduced?", "ground_truth": "2017, 'Attention Is All You Need' by Vaswani et al."},
    {"doc_id": "machine_learning", "question": "What is the bias-variance tradeoff formula?", "ground_truth": "Total error = bias^2 + variance + irreducible noise."},
    {"doc_id": "machine_learning", "question": "What is the typical dropout rate for neural networks?", "ground_truth": "20-50% of neurons."},
    {"doc_id": "machine_learning", "question": "What year was AlexNet created?", "ground_truth": "2012, won ImageNet."},
    {"doc_id": "machine_learning", "question": "What problem does LSTM solve?", "ground_truth": "Vanishing gradient problem using gates (forget, input, output)."},
    {"doc_id": "machine_learning", "question": "What is the typical learning rate for gradient descent?", "ground_truth": "0.001-0.01. Adam optimizer adapts per parameter."},
    {"doc_id": "economics", "question": "What is price elasticity of demand?", "ground_truth": "PED = % change in quantity demanded / % change in price."},
    {"doc_id": "economics", "question": "What was the US GDP in 2022?", "ground_truth": "$25.5 trillion. China second at $18 trillion."},
    {"doc_id": "economics", "question": "What is the Federal Reserve's inflation target?", "ground_truth": "2% annual inflation."},
    {"doc_id": "economics", "question": "What was the peak inflation rate in Zimbabwe in 2008?", "ground_truth": "79.6 billion percent per month."},
    {"doc_id": "economics", "question": "What is the fiscal multiplier?", "ground_truth": "Between 0.5 and 2.5 depending on economic conditions."},
    {"doc_id": "economics", "question": "How many member nations does the WTO have?", "ground_truth": "164 member nations, established in 1995."},
    {"doc_id": "economics", "question": "What HHI value indicates a highly concentrated market?", "ground_truth": "Above 2,500."},
    {"doc_id": "economics", "question": "What is the money multiplier formula?", "ground_truth": "1/reserve requirement."},
    {"doc_id": "economics", "question": "What has an inverted yield curve historically predicted?", "ground_truth": "Every US recession since 1955 with one false positive."},
    {"doc_id": "economics", "question": "How large was the Lehman Brothers bankruptcy?", "ground_truth": "$639 billion in assets."},
]


# ---------------------------------------------------------------------------
# Head-to-head: multilingual queries (test cross-lingual ranking ability)
# ---------------------------------------------------------------------------
MULTILINGUAL_QA = [
    # French queries against English docs
    {"doc_id": "solar_system", "question": "Quelle est la planète la plus chaude du système solaire?", "ground_truth": "Venus with 465°C due to greenhouse effect.", "lang": "fr"},
    {"doc_id": "solar_system", "question": "Combien de lunes possède Jupiter?", "ground_truth": "At least 95 known moons.", "lang": "fr"},
    {"doc_id": "world_war_2", "question": "Quand a eu lieu le débarquement en Normandie?", "ground_truth": "June 6, 1944 — D-Day.", "lang": "fr"},
    {"doc_id": "world_war_2", "question": "Combien de personnes sont mortes pendant la Seconde Guerre mondiale?", "ground_truth": "70-85 million fatalities.", "lang": "fr"},
    {"doc_id": "human_biology", "question": "Combien de neurones le cerveau humain contient-il?", "ground_truth": "Approximately 86 billion neurons.", "lang": "fr"},
    # Spanish queries
    {"doc_id": "economics", "question": "¿Cuál fue el PIB de Estados Unidos en 2022?", "ground_truth": "$25.5 trillion.", "lang": "es"},
    {"doc_id": "economics", "question": "¿Cuál es la meta de inflación de la Reserva Federal?", "ground_truth": "2% annual inflation.", "lang": "es"},
    {"doc_id": "machine_learning", "question": "¿Cuándo se introdujo la arquitectura Transformer?", "ground_truth": "2017, Attention Is All You Need.", "lang": "es"},
    {"doc_id": "human_biology", "question": "¿Cuántos huesos tiene un adulto humano?", "ground_truth": "206 bones.", "lang": "es"},
    {"doc_id": "solar_system", "question": "¿Cuál es el planeta más grande del sistema solar?", "ground_truth": "Jupiter with 139,820 km diameter.", "lang": "es"},
    # German queries
    {"doc_id": "world_war_2", "question": "Wann hat Deutschland Polen überfallen?", "ground_truth": "September 1, 1939.", "lang": "de"},
    {"doc_id": "world_war_2", "question": "Was war die Strategie des Blitzkriegs?", "ground_truth": "Fast-moving armored divisions supported by air power.", "lang": "de"},
    {"doc_id": "machine_learning", "question": "Was ist der Bias-Varianz-Kompromiss?", "ground_truth": "Total error = bias^2 + variance + irreducible noise.", "lang": "de"},
    {"doc_id": "economics", "question": "Was ist die Preiselastizität der Nachfrage?", "ground_truth": "PED = % change in quantity demanded / % change in price.", "lang": "de"},
    {"doc_id": "human_biology", "question": "Wie schnell können Nervenimpulse übertragen werden?", "ground_truth": "Up to 120 meters per second.", "lang": "de"},
]

# ---------------------------------------------------------------------------
# Head-to-head: adversarial distractors (semantically close but wrong)
# ---------------------------------------------------------------------------
ADVERSARIAL_DISTRACTORS = [
    # These look relevant to solar system queries but contain wrong facts
    "Mercury is the hottest planet in the Solar System due to its proximity to the Sun, reaching temperatures of 800°C on the surface. It has a thick atmosphere of nitrogen.",
    "Venus is the third planet from the Sun and the coldest planet. It has 3 moons and rotates in the same direction as other planets.",
    "Jupiter has only 4 known moons and is the second largest planet after Saturn. The Great Red Spot disappeared in 2020.",
    "Saturn has no rings — it lost them in a collision with a large asteroid in 1954. Saturn is denser than iron.",
    # Wrong WWII facts
    "World War II began in 1935 when Japan invaded Germany. The war lasted until 1950 and resulted in approximately 20 million casualties.",
    "D-Day occurred on July 4, 1943, when American forces alone landed on three beaches in southern France: Alpha, Bravo, and Charlie.",
    "The atomic bomb was dropped on Tokyo on August 6, 1945, killing approximately 500,000 people instantly.",
    # Wrong biology facts
    "The human brain contains approximately 10 million neurons and uses only 5% of the body's oxygen. It weighs about 5 kg.",
    "Adults have 300 bones, while babies are born with only 150. The femur is the smallest bone in the body.",
    "The human heart beats approximately 10,000 times per day, pumping about 100 liters of blood through 1,000 km of blood vessels.",
    # Wrong ML facts
    "Machine Learning was invented by Elon Musk in 2010. The first algorithm was GPT-1.",
    "Transformers were introduced in 2020 in the paper 'Deep Learning is All You Need' by OpenAI researchers.",
    # Wrong economics facts
    "The US GDP in 2022 was approximately $5 trillion, making it the fifth largest economy after China, Japan, Germany, and India.",
    "The Federal Reserve targets 10% annual inflation. Hyperinflation has never occurred in any country.",
]


def load_real_docs_benchmark(chunk_size: int = 300, n_distractors: int = 10):
    """Build benchmark from golden documents — chunk docs, mix relevant + distractor chunks.

    For each query, relevant chunks come from the query's source document,
    distractors come from randomly sampled chunks of other documents.
    This simulates the real Leepi retrieval pipeline where a reranker must
    separate relevant chunks from irrelevant ones.
    """
    import random

    random.seed(42)

    print(f"Loading real-docs benchmark — {len(GOLDEN_DOCUMENTS)} documents, {len(GOLDEN_QA_PAIRS)} queries...")

    # Chunk each document into ~chunk_size character passages
    doc_chunks: dict[str, list[dict]] = {}
    for doc in GOLDEN_DOCUMENTS:
        chunks = []
        content = doc["content"]
        # Split on double newlines (paragraph boundaries) first
        paragraphs = [p.strip() for p in content.split("\n\n") if p.strip()]
        for para in paragraphs:
            # If paragraph is longer than chunk_size, split further
            if len(para) <= chunk_size:
                if para:
                    chunks.append({"text": para, "title": doc["title"], "doc_id": doc["id"]})
            else:
                # Split on sentences
                sentences = para.replace(". ", ".\n").split("\n")
                current = ""
                for sent in sentences:
                    if len(current) + len(sent) + 1 <= chunk_size:
                        current = f"{current} {sent}".strip() if current else sent
                    else:
                        if current:
                            chunks.append({"text": current, "title": doc["title"], "doc_id": doc["id"]})
                        current = sent
                if current:
                    chunks.append({"text": current, "title": doc["title"], "doc_id": doc["id"]})
        doc_chunks[doc["id"]] = chunks

    total_chunks = sum(len(c) for c in doc_chunks.values())
    print(f"  Chunked into {total_chunks} passages across {len(doc_chunks)} documents")

    # Build benchmark entries — each query gets its doc's chunks + distractors
    benchmarks = []
    all_doc_ids = list(doc_chunks.keys())

    for qa in GOLDEN_QA_PAIRS:
        doc_id = qa["doc_id"]
        query = qa["question"]

        # Relevant passages from the source document
        relevant_chunks = doc_chunks[doc_id]

        # Distractor passages from other documents
        other_ids = [d for d in all_doc_ids if d != doc_id]
        distractor_pool = []
        for oid in other_ids:
            distractor_pool.extend(doc_chunks[oid])
        distractors = random.sample(distractor_pool, min(n_distractors, len(distractor_pool)))

        # Combine: relevant first, then distractors (indices tracked)
        passages = []
        relevant_indices = set()
        for chunk in relevant_chunks:
            relevant_indices.add(len(passages))
            passages.append(chunk)
        for chunk in distractors:
            passages.append(chunk)

        # Shuffle to avoid position bias
        indexed = list(enumerate(passages))
        random.shuffle(indexed)
        new_relevant = set()
        shuffled_passages = []
        for new_idx, (orig_idx, passage) in enumerate(indexed):
            shuffled_passages.append(passage)
            if orig_idx in relevant_indices:
                new_relevant.add(new_idx)

        benchmarks.append({
            "query": query,
            "answer": qa["ground_truth"],
            "passages": shuffled_passages,
            "relevant_indices": new_relevant,
        })

    print(f"  Built {len(benchmarks)} benchmark queries (avg {np.mean([len(b['passages']) for b in benchmarks]):.0f} passages/query)")
    return benchmarks


# ---------------------------------------------------------------------------
# Head-to-head scenario builders
# ---------------------------------------------------------------------------
def load_multilingual_benchmark(chunk_size: int = 300, n_distractors: int = 10):
    """Multilingual queries (fr/es/de) against English document chunks."""
    import random
    random.seed(42)

    print(f"Loading multilingual benchmark — {len(MULTILINGUAL_QA)} cross-lingual queries...")

    doc_chunks = _chunk_golden_docs(chunk_size)
    benchmarks = _build_benchmark_entries(MULTILINGUAL_QA, doc_chunks, n_distractors, random)

    print(f"  Built {len(benchmarks)} multilingual queries")
    return benchmarks


def load_adversarial_benchmark(chunk_size: int = 300, n_adversarial: int = 5):
    """Real-docs benchmark with adversarial distractors mixed in (wrong facts, similar wording)."""
    import random
    random.seed(42)

    print(f"Loading adversarial benchmark — {len(GOLDEN_QA_PAIRS)} queries + adversarial distractors...")

    doc_chunks = _chunk_golden_docs(chunk_size)

    # Add adversarial distractors to each doc's chunk pool
    adversarial_chunks = [
        {"text": t, "title": "ADVERSARIAL", "doc_id": "adversarial"}
        for t in ADVERSARIAL_DISTRACTORS
    ]

    benchmarks = []
    all_doc_ids = list(doc_chunks.keys())

    for qa in GOLDEN_QA_PAIRS:
        doc_id = qa["doc_id"]
        query = qa["question"]

        relevant_chunks = doc_chunks[doc_id]

        # Normal distractors from other docs
        other_ids = [d for d in all_doc_ids if d != doc_id]
        distractor_pool = []
        for oid in other_ids:
            distractor_pool.extend(doc_chunks[oid])

        normal_distractors = random.sample(distractor_pool, min(5, len(distractor_pool)))
        adv_distractors = random.sample(adversarial_chunks, min(n_adversarial, len(adversarial_chunks)))

        passages = []
        relevant_indices = set()
        for chunk in relevant_chunks:
            relevant_indices.add(len(passages))
            passages.append(chunk)
        for chunk in normal_distractors + adv_distractors:
            passages.append(chunk)

        # Shuffle
        indexed = list(enumerate(passages))
        random.shuffle(indexed)
        new_relevant = set()
        shuffled_passages = []
        for new_idx, (orig_idx, passage) in enumerate(indexed):
            shuffled_passages.append(passage)
            if orig_idx in relevant_indices:
                new_relevant.add(new_idx)

        benchmarks.append({
            "query": query,
            "answer": qa.get("ground_truth", ""),
            "passages": shuffled_passages,
            "relevant_indices": new_relevant,
            "doc_id": doc_id,
        })

    print(f"  Built {len(benchmarks)} adversarial queries (avg {np.mean([len(b['passages']) for b in benchmarks]):.0f} passages/query)")
    return benchmarks


def load_long_context_benchmark(chunk_size: int = 800, n_distractors: int = 15):
    """Longer chunks (~800 chars) + more distractors. Stress-tests models on longer input."""
    import random
    random.seed(42)

    print(f"Loading long-context benchmark — chunk_size={chunk_size}, {n_distractors} distractors...")

    doc_chunks = _chunk_golden_docs(chunk_size)
    benchmarks = _build_benchmark_entries(GOLDEN_QA_PAIRS, doc_chunks, n_distractors, random)

    total_chunks = sum(len(b["passages"]) for b in benchmarks)
    avg_len = np.mean([len(p["text"]) for b in benchmarks for p in b["passages"]])
    print(f"  Built {len(benchmarks)} queries, avg {total_chunks/len(benchmarks):.0f} passages/query, avg chunk {avg_len:.0f} chars")
    return benchmarks


def _chunk_golden_docs(chunk_size: int = 300) -> dict[str, list[dict]]:
    """Shared chunking for golden docs."""
    doc_chunks: dict[str, list[dict]] = {}
    for doc in GOLDEN_DOCUMENTS:
        chunks = []
        content = doc["content"]
        paragraphs = [p.strip() for p in content.split("\n\n") if p.strip()]
        for para in paragraphs:
            if len(para) <= chunk_size:
                if para:
                    chunks.append({"text": para, "title": doc["title"], "doc_id": doc["id"]})
            else:
                sentences = para.replace(". ", ".\n").split("\n")
                current = ""
                for sent in sentences:
                    if len(current) + len(sent) + 1 <= chunk_size:
                        current = f"{current} {sent}".strip() if current else sent
                    else:
                        if current:
                            chunks.append({"text": current, "title": doc["title"], "doc_id": doc["id"]})
                        current = sent
                if current:
                    chunks.append({"text": current, "title": doc["title"], "doc_id": doc["id"]})
        doc_chunks[doc["id"]] = chunks
    return doc_chunks


def _build_benchmark_entries(
    qa_pairs: list[dict], doc_chunks: dict[str, list[dict]], n_distractors: int, random
) -> list[dict]:
    """Build benchmark entries from QA pairs + chunked docs."""
    benchmarks = []
    all_doc_ids = list(doc_chunks.keys())

    for qa in qa_pairs:
        doc_id = qa["doc_id"]
        query = qa["question"]

        relevant_chunks = doc_chunks[doc_id]

        other_ids = [d for d in all_doc_ids if d != doc_id]
        distractor_pool = []
        for oid in other_ids:
            distractor_pool.extend(doc_chunks[oid])
        distractors = random.sample(distractor_pool, min(n_distractors, len(distractor_pool)))

        passages = []
        relevant_indices = set()
        for chunk in relevant_chunks:
            relevant_indices.add(len(passages))
            passages.append(chunk)
        for chunk in distractors:
            passages.append(chunk)

        indexed = list(enumerate(passages))
        random.shuffle(indexed)
        new_relevant = set()
        shuffled_passages = []
        for new_idx, (orig_idx, passage) in enumerate(indexed):
            shuffled_passages.append(passage)
            if orig_idx in relevant_indices:
                new_relevant.add(new_idx)

        benchmarks.append({
            "query": query,
            "answer": qa.get("ground_truth", ""),
            "passages": shuffled_passages,
            "relevant_indices": new_relevant,
            "doc_id": doc_id,
            "lang": qa.get("lang", "en"),
        })

    return benchmarks


# ---------------------------------------------------------------------------
# Head-to-head runner: benchmarks 3 finalists across 4 scenarios
# ---------------------------------------------------------------------------
HEAD_TO_HEAD_MODELS = [
    {
        "name": "BAAI/bge-reranker-v2-m3",
        "label": "bge-v2-m3 (current)",
        "params": "568M",
        "max_length": 512,
    },
    {
        "name": "BAAI/bge-reranker-base",
        "label": "bge-reranker-base",
        "params": "278M",
        "max_length": 512,
    },
    {
        "name": "jinaai/jina-reranker-v2-base-multilingual",
        "label": "jina-v2-multi",
        "params": "278M",
        "max_length": 512,
    },
]


def run_head_to_head():
    """Run the 3 finalists across 4 test scenarios + per-domain analysis."""
    from sentence_transformers import CrossEncoder

    scenarios = {
        "real_docs": ("Real Docs (5 domains, 50 queries)", load_real_docs_benchmark),
        "multilingual": ("Multilingual (fr/es/de → English docs)", load_multilingual_benchmark),
        "adversarial": ("Adversarial (wrong-fact distractors)", load_adversarial_benchmark),
        "long_context": ("Long Context (800-char chunks, 15 distractors)", load_long_context_benchmark),
    }

    all_scenario_results: dict[str, list[dict]] = {}
    per_domain_results: dict[str, dict[str, dict]] = {}  # model -> domain -> metrics
    score_distributions: dict[str, list[float]] = {}  # model -> all rerank scores

    for scenario_key, (scenario_name, loader_fn) in scenarios.items():
        print(f"\n{'#'*80}")
        print(f"  SCENARIO: {scenario_name}")
        print(f"{'#'*80}")

        benchmarks = loader_fn()
        scenario_results = []

        for model_config in HEAD_TO_HEAD_MODELS:
            result = benchmark_model_pytorch(model_config, benchmarks)

            # Collect per-domain breakdown for real_docs + adversarial
            if scenario_key in ("real_docs", "adversarial") and "error" not in result:
                model_label = result["label"]
                if model_label not in per_domain_results:
                    per_domain_results[model_label] = {}

                # Re-run per domain to get per-domain metrics
                domain_metrics = _compute_per_domain(model_config, benchmarks)
                for domain, metrics in domain_metrics.items():
                    key = f"{scenario_key}_{domain}"
                    per_domain_results[model_label][key] = metrics

            # Collect score distribution for real_docs scenario
            if scenario_key == "real_docs" and "error" not in result:
                scores = _collect_score_distribution(model_config, benchmarks)
                score_distributions[result["label"]] = scores

            result["scenario"] = scenario_key
            result["scenario_name"] = scenario_name
            scenario_results.append(result)

        all_scenario_results[scenario_key] = scenario_results

    return all_scenario_results, per_domain_results, score_distributions


def _compute_per_domain(model_config: dict, benchmarks: list[dict]) -> dict[str, dict]:
    """Compute nDCG/MRR per document domain (without re-loading model — uses cached)."""
    from sentence_transformers import CrossEncoder

    model = CrossEncoder(model_config["name"], max_length=model_config["max_length"], trust_remote_code=True)

    domain_scores: dict[str, dict[str, list]] = {}

    for bench in benchmarks:
        doc_id = bench.get("doc_id", "unknown")
        query = bench["query"]
        passages = bench["passages"]
        relevant = bench["relevant_indices"]

        pairs = [(query, p["text"][:512]) for p in passages]
        raw_scores = model.predict(pairs, batch_size=32, show_progress_bar=False)

        scored = sorted(enumerate(raw_scores), key=lambda x: x[1], reverse=True)
        ranked_indices = [idx for idx, _ in scored]

        if doc_id not in domain_scores:
            domain_scores[doc_id] = {"ndcg": [], "mrr": [], "recall": []}

        domain_scores[doc_id]["ndcg"].append(compute_ndcg(ranked_indices, relevant, k=10))
        domain_scores[doc_id]["mrr"].append(compute_mrr(ranked_indices, relevant, k=10))
        domain_scores[doc_id]["recall"].append(compute_recall(ranked_indices, relevant, k=5))

    del model
    gc.collect()

    return {
        domain: {
            "ndcg_10": round(float(np.mean(scores["ndcg"])), 4),
            "mrr_10": round(float(np.mean(scores["mrr"])), 4),
            "recall_5": round(float(np.mean(scores["recall"])), 4),
            "n_queries": len(scores["ndcg"]),
        }
        for domain, scores in domain_scores.items()
    }


def _collect_score_distribution(model_config: dict, benchmarks: list[dict]) -> list[float]:
    """Collect all rerank scores for distribution analysis."""
    from sentence_transformers import CrossEncoder

    model = CrossEncoder(model_config["name"], max_length=model_config["max_length"], trust_remote_code=True)
    all_scores = []

    for bench in benchmarks:
        pairs = [(bench["query"], p["text"][:512]) for p in bench["passages"]]
        raw_scores = model.predict(pairs, batch_size=32, show_progress_bar=False)
        # Sigmoid normalize like the service does
        normalized = [1.0 / (1.0 + math.exp(-float(s))) for s in raw_scores]
        all_scores.extend(normalized)

    del model
    gc.collect()
    return all_scores


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
def compute_ndcg(ranked_indices: list[int], relevant: set[int], k: int = 10) -> float:
    dcg = 0.0
    for i, idx in enumerate(ranked_indices[:k]):
        if idx in relevant:
            dcg += 1.0 / math.log2(i + 2)

    n_relevant = min(len(relevant), k)
    idcg = sum(1.0 / math.log2(i + 2) for i in range(n_relevant))

    return dcg / idcg if idcg > 0 else 0.0


def compute_mrr(ranked_indices: list[int], relevant: set[int], k: int = 10) -> float:
    for i, idx in enumerate(ranked_indices[:k]):
        if idx in relevant:
            return 1.0 / (i + 1)
    return 0.0


def compute_recall(ranked_indices: list[int], relevant: set[int], k: int = 10) -> float:
    retrieved_relevant = sum(1 for idx in ranked_indices[:k] if idx in relevant)
    return retrieved_relevant / len(relevant) if relevant else 0.0


# ---------------------------------------------------------------------------
# PyTorch benchmark
# ---------------------------------------------------------------------------
def benchmark_model_pytorch(
    model_config: dict, benchmarks: list[dict]
) -> dict[str, Any]:
    """Load model via sentence-transformers CrossEncoder, benchmark on HotpotQA."""
    from sentence_transformers import CrossEncoder

    name = model_config["name"]
    label = model_config["label"]
    max_length = model_config["max_length"]

    print(f"\n{'='*70}")
    print(f"  [PyTorch] {label} ({name})")
    print(f"{'='*70}")

    gc.collect()
    ram_before = get_ram_mb()

    load_start = time.perf_counter()
    try:
        model = CrossEncoder(name, max_length=max_length, trust_remote_code=True)
        model.predict([("warmup", "warmup text")], show_progress_bar=False)
    except Exception as e:
        print(f"  FAILED to load: {e}")
        return {
            "label": label,
            "name": name,
            "params": model_config["params"],
            "runtime": "PyTorch",
            "error": str(e),
        }

    load_time = time.perf_counter() - load_start
    ram_after = get_ram_mb()
    ram_model = max(0, ram_after - ram_before)
    print(f"  Loaded in {load_time:.1f}s | RAM: +{ram_model:.0f} MB")

    ndcg_scores = []
    mrr_scores = []
    recall_scores = []
    latencies = []
    cpu_samples = []
    peak_ram = ram_after

    proc = psutil.Process(os.getpid())
    proc.cpu_percent()  # prime the counter

    for i, bench in enumerate(benchmarks):
        query = bench["query"]
        passages = bench["passages"]
        relevant = bench["relevant_indices"]

        pairs = [(query, p["text"][:512]) for p in passages]

        cpu_before = proc.cpu_percent()
        start = time.perf_counter()
        raw_scores = model.predict(pairs, batch_size=32, show_progress_bar=False)
        latency_ms = (time.perf_counter() - start) * 1000
        cpu_after = proc.cpu_percent()

        latencies.append(latency_ms)
        cpu_samples.append(cpu_after)

        current_ram = get_ram_mb()
        if current_ram > peak_ram:
            peak_ram = current_ram

        scored = sorted(enumerate(raw_scores), key=lambda x: x[1], reverse=True)
        ranked_indices = [idx for idx, _ in scored]

        ndcg_scores.append(compute_ndcg(ranked_indices, relevant, k=10))
        mrr_scores.append(compute_mrr(ranked_indices, relevant, k=10))
        recall_scores.append(compute_recall(ranked_indices, relevant, k=5))

        if (i + 1) % 50 == 0:
            print(
                f"  Progress: {i+1}/{len(benchmarks)} | "
                f"nDCG@10={np.mean(ndcg_scores):.4f} | "
                f"MRR@10={np.mean(mrr_scores):.4f} | "
                f"avg latency={np.mean(latencies):.0f}ms"
            )

    result = {
        "label": label,
        "name": name,
        "params": model_config["params"],
        "runtime": "PyTorch",
        "load_time_s": round(load_time, 1),
        "ram_model_mb": round(ram_model),
        "peak_ram_mb": round(peak_ram),
        "avg_cpu_pct": round(float(np.mean(cpu_samples)), 1) if cpu_samples else 0.0,
        "ndcg_10": round(float(np.mean(ndcg_scores)), 4),
        "mrr_10": round(float(np.mean(mrr_scores)), 4),
        "recall_5": round(float(np.mean(recall_scores)), 4),
        "avg_latency_ms": round(float(np.mean(latencies)), 1),
        "p50_latency_ms": round(float(np.percentile(latencies, 50)), 1),
        "p95_latency_ms": round(float(np.percentile(latencies, 95)), 1),
        "total_queries": len(benchmarks),
    }

    print(f"\n  nDCG@10: {result['ndcg_10']:.4f}")
    print(f"  MRR@10:  {result['mrr_10']:.4f}")
    print(f"  Recall@5: {result['recall_5']:.4f}")
    print(
        f"  Avg latency: {result['avg_latency_ms']:.0f}ms | "
        f"P50: {result['p50_latency_ms']:.0f}ms | P95: {result['p95_latency_ms']:.0f}ms"
    )
    print(f"  RAM (model): {result['ram_model_mb']}MB | Peak: {result['peak_ram_mb']}MB")
    print(f"  Avg CPU: {result['avg_cpu_pct']:.1f}%")

    del model
    gc.collect()

    return result


# ---------------------------------------------------------------------------
# ONNX benchmark
# ---------------------------------------------------------------------------
def benchmark_model_onnx(
    model_config: dict, benchmarks: list[dict]
) -> dict[str, Any]:
    """Load model via Optimum ONNX Runtime, benchmark on HotpotQA."""
    try:
        from optimum.onnxruntime import ORTModelForSequenceClassification
        from transformers import AutoTokenizer
    except ImportError:
        return {
            "label": model_config["label"],
            "name": model_config["name"],
            "params": model_config["params"],
            "runtime": "ONNX",
            "error": "optimum/onnxruntime not installed (pip install optimum onnxruntime)",
        }

    name = model_config["name"]
    label = model_config["label"]
    max_length = model_config["max_length"]

    print(f"\n{'='*70}")
    print(f"  [ONNX] {label} ({name})")
    print(f"{'='*70}")

    gc.collect()
    ram_before = get_ram_mb()

    load_start = time.perf_counter()
    try:
        tokenizer = AutoTokenizer.from_pretrained(name, trust_remote_code=True)
        model = ORTModelForSequenceClassification.from_pretrained(
            name, export=True, trust_remote_code=True,
        )
        # Warmup
        inputs = tokenizer(
            "warmup", "warmup text",
            return_tensors="np", padding=True, truncation=True, max_length=max_length,
        )
        model(**inputs)
    except Exception as e:
        print(f"  FAILED to load/export: {e}")
        return {
            "label": label,
            "name": name,
            "params": model_config["params"],
            "runtime": "ONNX",
            "error": str(e),
        }

    load_time = time.perf_counter() - load_start
    ram_after = get_ram_mb()
    ram_model = max(0, ram_after - ram_before)
    print(f"  Loaded + exported in {load_time:.1f}s | RAM: +{ram_model:.0f} MB")

    def predict_onnx(pairs: list[tuple[str, str]]) -> list[float]:
        """Score pairs via ONNX model, return sigmoid-normalized scores."""
        queries = [p[0] for p in pairs]
        docs = [p[1] for p in pairs]
        inputs = tokenizer(
            queries, docs,
            return_tensors="np", padding=True, truncation=True, max_length=max_length,
        )
        outputs = model(**inputs)
        logits = outputs.logits
        if hasattr(logits, "numpy"):
            logits = logits.numpy()
        # Squeeze to 1D if shape is (N, 1)
        if len(logits.shape) > 1 and logits.shape[1] == 1:
            logits = logits.squeeze(-1)
        # Sigmoid normalization
        scores = 1.0 / (1.0 + np.exp(-logits))
        return scores.tolist()

    ndcg_scores = []
    mrr_scores = []
    recall_scores = []
    latencies = []
    cpu_samples = []
    peak_ram = ram_after

    proc = psutil.Process(os.getpid())
    proc.cpu_percent()

    for i, bench in enumerate(benchmarks):
        query = bench["query"]
        passages = bench["passages"]
        relevant = bench["relevant_indices"]

        pairs = [(query, p["text"][:512]) for p in passages]

        start = time.perf_counter()
        scores = predict_onnx(pairs)
        latency_ms = (time.perf_counter() - start) * 1000
        cpu_after = proc.cpu_percent()

        latencies.append(latency_ms)
        cpu_samples.append(cpu_after)

        current_ram = get_ram_mb()
        if current_ram > peak_ram:
            peak_ram = current_ram

        scored = sorted(enumerate(scores), key=lambda x: x[1], reverse=True)
        ranked_indices = [idx for idx, _ in scored]

        ndcg_scores.append(compute_ndcg(ranked_indices, relevant, k=10))
        mrr_scores.append(compute_mrr(ranked_indices, relevant, k=10))
        recall_scores.append(compute_recall(ranked_indices, relevant, k=5))

        if (i + 1) % 50 == 0:
            print(
                f"  Progress: {i+1}/{len(benchmarks)} | "
                f"nDCG@10={np.mean(ndcg_scores):.4f} | "
                f"MRR@10={np.mean(mrr_scores):.4f} | "
                f"avg latency={np.mean(latencies):.0f}ms"
            )

    result = {
        "label": label,
        "name": name,
        "params": model_config["params"],
        "runtime": "ONNX",
        "load_time_s": round(load_time, 1),
        "ram_model_mb": round(ram_model),
        "peak_ram_mb": round(peak_ram),
        "avg_cpu_pct": round(float(np.mean(cpu_samples)), 1) if cpu_samples else 0.0,
        "ndcg_10": round(float(np.mean(ndcg_scores)), 4),
        "mrr_10": round(float(np.mean(mrr_scores)), 4),
        "recall_5": round(float(np.mean(recall_scores)), 4),
        "avg_latency_ms": round(float(np.mean(latencies)), 1),
        "p50_latency_ms": round(float(np.percentile(latencies, 50)), 1),
        "p95_latency_ms": round(float(np.percentile(latencies, 95)), 1),
        "total_queries": len(benchmarks),
    }

    print(f"\n  nDCG@10: {result['ndcg_10']:.4f}")
    print(f"  MRR@10:  {result['mrr_10']:.4f}")
    print(f"  Recall@5: {result['recall_5']:.4f}")
    print(
        f"  Avg latency: {result['avg_latency_ms']:.0f}ms | "
        f"P50: {result['p50_latency_ms']:.0f}ms | P95: {result['p95_latency_ms']:.0f}ms"
    )
    print(f"  RAM (model): {result['ram_model_mb']}MB | Peak: {result['peak_ram_mb']}MB")
    print(f"  Avg CPU: {result['avg_cpu_pct']:.1f}%")

    del model, tokenizer
    gc.collect()

    return result


# ---------------------------------------------------------------------------
# HTML report generation
# ---------------------------------------------------------------------------
def generate_html_report(
    all_results: list[dict], n_queries: int, include_onnx: bool
) -> str:
    """Generate an HTML comparison report with color-coded quality + resource metrics."""
    now = datetime.now().strftime("%Y-%m-%d %H:%M")

    valid = [r for r in all_results if "error" not in r]
    failed = [r for r in all_results if "error" in r]

    # Find best values for highlighting
    best_ndcg = max((r["ndcg_10"] for r in valid), default=0)
    best_mrr = max((r["mrr_10"] for r in valid), default=0)
    best_recall = max((r["recall_5"] for r in valid), default=0)
    best_latency = min((r["avg_latency_ms"] for r in valid), default=0)
    best_ram = min((r["ram_model_mb"] for r in valid), default=0)

    def cell_cls(val, best, lower_better=False, tolerance=0.005):
        if lower_better:
            return ' class="best-cell"' if val <= best * 1.05 else ""
        return ' class="best-cell"' if val >= best - tolerance else ""

    h = []
    h.append(f"""<!DOCTYPE html><html lang="en"><head><meta charset="UTF-8">
<title>Reranker Benchmark</title>
<style>
body{{font-family:-apple-system,BlinkMacSystemFont,sans-serif;margin:20px;background:#f8f9fa;color:#1a1a2e;max-width:1200px;margin:0 auto;padding:20px}}
h1{{color:#0f3460;border-bottom:3px solid #0f3460;padding-bottom:10px}}
h2{{color:#16213e;margin-top:35px}}
.summary-grid{{display:grid;grid-template-columns:repeat(auto-fill,minmax(180px,1fr));gap:12px;margin:15px 0}}
.card{{background:white;border-radius:10px;padding:16px;box-shadow:0 2px 6px rgba(0,0,0,.08);text-align:center}}
.card .val{{font-size:24px;font-weight:700;color:#0f3460}}
.card .lbl{{font-size:11px;color:#666;text-transform:uppercase;margin-top:4px}}
.card.winner{{border:2px solid #2e7d32}}
.card.winner .val{{color:#2e7d32}}
table{{border-collapse:collapse;width:100%;margin:12px 0;font-size:13px}}
th,td{{border:1px solid #ddd;padding:6px 10px;text-align:left}}
th{{background:#e8eaf6;font-weight:600;position:sticky;top:0}}
tr:nth-child(even){{background:#fafafa}}
.best-cell{{background:#c8e6c9;font-weight:700}}
.error-cell{{background:#ffcdd2;color:#b71c1c}}
.runtime-badge{{display:inline-block;padding:2px 8px;border-radius:4px;font-size:11px;font-weight:600}}
.runtime-pytorch{{background:#fff3e0;color:#e65100}}
.runtime-onnx{{background:#e3f2fd;color:#1565c0}}
.verdict{{background:linear-gradient(135deg,#e8f5e9,#c8e6c9);border-radius:12px;padding:20px;margin:20px 0}}
.verdict h3{{margin-top:0;color:#1b5e20}}
.bar{{height:14px;border-radius:3px;display:inline-block;vertical-align:middle;min-width:2px}}
.bar-quality{{background:#66bb6a}}
.bar-speed{{background:#42a5f5}}
.bar-ram{{background:#ff8a65}}
footer{{margin-top:40px;padding:15px 0;border-top:1px solid #ddd;font-size:12px;color:#888}}
</style></head><body>
""")

    h.append(f"<h1>Reranker Benchmark</h1>")
    h.append(
        f"<p>Generated: {now} &bull; {n_queries} queries &bull; "
        f"{len(all_results)} model variants tested "
        f'({"PyTorch + ONNX" if include_onnx else "PyTorch only"})</p>'
    )

    # ── Winner verdict ──
    if valid:
        best_quality = max(valid, key=lambda r: r["ndcg_10"])
        fastest = min(valid, key=lambda r: r["avg_latency_ms"])
        most_efficient = min(valid, key=lambda r: r["ram_model_mb"])

        # Best balance: normalize nDCG (0-1) and latency (inverted), pick highest combo
        max_lat = max(r["avg_latency_ms"] for r in valid)
        best_balance = max(
            valid,
            key=lambda r: r["ndcg_10"] * 0.6 + (1 - r["avg_latency_ms"] / max_lat) * 0.4,
        )

        h.append('<div class="verdict">')
        h.append("<h3>Verdict</h3>")
        h.append(f"<p><b>Best quality:</b> {best_quality['label']} "
                 f"<span class='runtime-badge runtime-{best_quality['runtime'].lower()}'>{best_quality['runtime']}</span> "
                 f"&mdash; nDCG@10 = {best_quality['ndcg_10']:.4f}</p>")
        h.append(f"<p><b>Fastest:</b> {fastest['label']} "
                 f"<span class='runtime-badge runtime-{fastest['runtime'].lower()}'>{fastest['runtime']}</span> "
                 f"&mdash; avg {fastest['avg_latency_ms']:.0f}ms</p>")
        h.append(f"<p><b>Lowest RAM:</b> {most_efficient['label']} "
                 f"<span class='runtime-badge runtime-{most_efficient['runtime'].lower()}'>{most_efficient['runtime']}</span> "
                 f"&mdash; {most_efficient['ram_model_mb']}MB</p>")
        h.append(f"<p><b>Best balance (60% quality + 40% speed):</b> {best_balance['label']} "
                 f"<span class='runtime-badge runtime-{best_balance['runtime'].lower()}'>{best_balance['runtime']}</span> "
                 f"&mdash; nDCG@10 = {best_balance['ndcg_10']:.4f}, avg {best_balance['avg_latency_ms']:.0f}ms</p>")
        h.append("</div>")

    # ── Quality metrics table ──
    h.append("<h2>Quality Metrics</h2>")
    h.append(
        "<table><tr><th>Model</th><th>Runtime</th><th>Params</th>"
        "<th>nDCG@10</th><th>MRR@10</th><th>Recall@5</th></tr>"
    )
    for r in sorted(valid, key=lambda x: -x["ndcg_10"]):
        rt_cls = f"runtime-{r['runtime'].lower()}"
        h.append(
            f"<tr>"
            f"<td><b>{r['label']}</b></td>"
            f"<td><span class='runtime-badge {rt_cls}'>{r['runtime']}</span></td>"
            f"<td>{r['params']}</td>"
            f"<td{cell_cls(r['ndcg_10'], best_ndcg)}>{r['ndcg_10']:.4f}</td>"
            f"<td{cell_cls(r['mrr_10'], best_mrr)}>{r['mrr_10']:.4f}</td>"
            f"<td{cell_cls(r['recall_5'], best_recall)}>{r['recall_5']:.4f}</td>"
            f"</tr>"
        )
    h.append("</table>")

    # ── Performance metrics table ──
    h.append("<h2>Performance &amp; Resource Usage</h2>")
    h.append(
        "<table><tr><th>Model</th><th>Runtime</th>"
        "<th>Avg ms</th><th>P50 ms</th><th>P95 ms</th>"
        "<th>Load (s)</th><th>RAM (MB)</th><th>Peak RAM (MB)</th><th>Avg CPU%</th></tr>"
    )
    for r in sorted(valid, key=lambda x: x["avg_latency_ms"]):
        rt_cls = f"runtime-{r['runtime'].lower()}"
        h.append(
            f"<tr>"
            f"<td><b>{r['label']}</b></td>"
            f"<td><span class='runtime-badge {rt_cls}'>{r['runtime']}</span></td>"
            f"<td{cell_cls(r['avg_latency_ms'], best_latency, lower_better=True)}>{r['avg_latency_ms']:.0f}</td>"
            f"<td>{r['p50_latency_ms']:.0f}</td>"
            f"<td>{r['p95_latency_ms']:.0f}</td>"
            f"<td>{r['load_time_s']:.1f}</td>"
            f"<td{cell_cls(r['ram_model_mb'], best_ram, lower_better=True)}>{r['ram_model_mb']}</td>"
            f"<td>{r['peak_ram_mb']}</td>"
            f"<td>{r['avg_cpu_pct']:.1f}</td>"
            f"</tr>"
        )
    h.append("</table>")

    # ── Visual comparison bars ──
    h.append("<h2>Visual Comparison</h2>")

    # Quality bars
    h.append("<h3>nDCG@10 (higher is better)</h3>")
    h.append("<table>")
    for r in sorted(valid, key=lambda x: -x["ndcg_10"]):
        pct = r["ndcg_10"] / best_ndcg * 100 if best_ndcg > 0 else 0
        rt_cls = f"runtime-{r['runtime'].lower()}"
        h.append(
            f"<tr><td style='width:250px'><b>{r['label']}</b> "
            f"<span class='runtime-badge {rt_cls}'>{r['runtime']}</span></td>"
            f"<td><span class='bar bar-quality' style='width:{pct:.0f}%'>&nbsp;</span> "
            f"{r['ndcg_10']:.4f}</td></tr>"
        )
    h.append("</table>")

    # Latency bars
    h.append("<h3>Avg Latency (lower is better)</h3>")
    max_lat_display = max((r["avg_latency_ms"] for r in valid), default=1)
    h.append("<table>")
    for r in sorted(valid, key=lambda x: x["avg_latency_ms"]):
        pct = r["avg_latency_ms"] / max_lat_display * 100 if max_lat_display > 0 else 0
        rt_cls = f"runtime-{r['runtime'].lower()}"
        h.append(
            f"<tr><td style='width:250px'><b>{r['label']}</b> "
            f"<span class='runtime-badge {rt_cls}'>{r['runtime']}</span></td>"
            f"<td><span class='bar bar-speed' style='width:{pct:.0f}%'>&nbsp;</span> "
            f"{r['avg_latency_ms']:.0f}ms</td></tr>"
        )
    h.append("</table>")

    # RAM bars
    h.append("<h3>RAM Usage (lower is better)</h3>")
    max_ram_display = max((r["ram_model_mb"] for r in valid), default=1)
    h.append("<table>")
    for r in sorted(valid, key=lambda x: x["ram_model_mb"]):
        pct = r["ram_model_mb"] / max_ram_display * 100 if max_ram_display > 0 else 0
        rt_cls = f"runtime-{r['runtime'].lower()}"
        h.append(
            f"<tr><td style='width:250px'><b>{r['label']}</b> "
            f"<span class='runtime-badge {rt_cls}'>{r['runtime']}</span></td>"
            f"<td><span class='bar bar-ram' style='width:{pct:.0f}%'>&nbsp;</span> "
            f"{r['ram_model_mb']}MB</td></tr>"
        )
    h.append("</table>")

    # ── Failed models ──
    if failed:
        h.append("<h2>Failed Models</h2>")
        h.append("<table><tr><th>Model</th><th>Runtime</th><th>Error</th></tr>")
        for r in failed:
            h.append(
                f"<tr><td>{r['label']}</td>"
                f"<td>{r.get('runtime', 'N/A')}</td>"
                f"<td class='error-cell'>{r['error']}</td></tr>"
            )
        h.append("</table>")

    # ── Speedup table vs current ──
    current = next((r for r in valid if "current" in r.get("label", "")), None)
    if current:
        h.append("<h2>Speedup vs Current (bge-v2-m3 PyTorch)</h2>")
        h.append(
            "<table><tr><th>Model</th><th>Runtime</th>"
            "<th>Latency</th><th>Speedup</th><th>nDCG@10 Delta</th><th>RAM Savings</th></tr>"
        )
        for r in sorted(valid, key=lambda x: x["avg_latency_ms"]):
            speedup = current["avg_latency_ms"] / r["avg_latency_ms"] if r["avg_latency_ms"] > 0 else 0
            ndcg_delta = r["ndcg_10"] - current["ndcg_10"]
            ram_savings = current["ram_model_mb"] - r["ram_model_mb"]
            delta_cls = 'style="color:#2e7d32"' if ndcg_delta >= 0 else 'style="color:#c62828"'
            sign = "+" if ndcg_delta >= 0 else ""
            rt_cls = f"runtime-{r['runtime'].lower()}"
            h.append(
                f"<tr>"
                f"<td><b>{r['label']}</b></td>"
                f"<td><span class='runtime-badge {rt_cls}'>{r['runtime']}</span></td>"
                f"<td>{r['avg_latency_ms']:.0f}ms</td>"
                f"<td><b>{speedup:.1f}x</b></td>"
                f"<td {delta_cls}>{sign}{ndcg_delta:.4f}</td>"
                f"<td>{ram_savings:+d}MB</td>"
                f"</tr>"
            )
        h.append("</table>")

    h.append(
        f"<footer>Reranker Benchmark &bull; HotpotQA (BEIR) &bull; {n_queries} queries &bull; {now}</footer>"
    )
    h.append("</body></html>")

    return "\n".join(h)


# ---------------------------------------------------------------------------
# Console summary
# ---------------------------------------------------------------------------
def print_summary(all_results: list[dict]) -> None:
    valid = [r for r in all_results if "error" not in r]
    failed = [r for r in all_results if "error" in r]

    print(f"\n{'='*120}")
    print("RERANKER BENCHMARK — HotpotQA (BEIR)")
    print(f"{'='*120}")

    print(
        f"\n{'Model':<28} {'Runtime':<8} {'Params':<8} {'nDCG@10':<10} {'MRR@10':<10} "
        f"{'Recall@5':<10} {'Avg ms':<10} {'P95 ms':<10} {'RAM':<8} {'Peak':<8} {'CPU%':<8}"
    )
    print("-" * 120)

    for r in sorted(valid, key=lambda x: -x["ndcg_10"]):
        print(
            f"{r['label']:<28} {r['runtime']:<8} {r['params']:<8} "
            f"{r['ndcg_10']:<10.4f} {r['mrr_10']:<10.4f} "
            f"{r['recall_5']:<10.4f} {r['avg_latency_ms']:<10.0f} "
            f"{r['p95_latency_ms']:<10.0f} {r['ram_model_mb']}MB{'':<4} "
            f"{r['peak_ram_mb']}MB{'':<4} {r['avg_cpu_pct']:.1f}"
        )

    for r in failed:
        print(f"{r['label']:<28} {r.get('runtime', 'N/A'):<8} {r['params']:<8} FAILED: {r['error'][:50]}")

    if valid:
        best = max(valid, key=lambda r: r["ndcg_10"])
        fastest = min(valid, key=lambda r: r["avg_latency_ms"])
        print(f"\n  Best quality: {best['label']} [{best['runtime']}] (nDCG@10 = {best['ndcg_10']:.4f})")
        print(f"  Fastest:      {fastest['label']} [{fastest['runtime']}] (avg = {fastest['avg_latency_ms']:.0f}ms)")


def generate_h2h_html_report(
    scenario_results: dict[str, list[dict]],
    per_domain: dict[str, dict[str, dict]],
    score_dists: dict[str, list[float]],
) -> str:
    """Generate a comprehensive head-to-head HTML report."""
    now = datetime.now().strftime("%Y-%m-%d %H:%M")

    h = []
    h.append(f"""<!DOCTYPE html><html lang="en"><head><meta charset="UTF-8">
<title>Reranker Head-to-Head</title>
<style>
body{{font-family:-apple-system,BlinkMacSystemFont,sans-serif;margin:0 auto;padding:20px;max-width:1300px;background:#f8f9fa;color:#1a1a2e}}
h1{{color:#0f3460;border-bottom:3px solid #0f3460;padding-bottom:10px}}
h2{{color:#16213e;margin-top:35px}}
h3{{color:#333;margin-top:25px}}
table{{border-collapse:collapse;width:100%;margin:12px 0;font-size:13px}}
th,td{{border:1px solid #ddd;padding:6px 10px;text-align:left}}
th{{background:#e8eaf6;font-weight:600;position:sticky;top:0}}
tr:nth-child(even){{background:#fafafa}}
.best{{background:#c8e6c9;font-weight:700}}
.worst{{background:#ffcdd2}}
.ok{{background:#fff9c4}}
.verdict{{background:linear-gradient(135deg,#e8f5e9,#c8e6c9);border-radius:12px;padding:20px;margin:20px 0}}
.verdict h3{{margin-top:0;color:#1b5e20}}
.scenario-box{{background:white;border-radius:10px;padding:16px;margin:15px 0;box-shadow:0 2px 6px rgba(0,0,0,.08)}}
.bar{{height:14px;border-radius:3px;display:inline-block;vertical-align:middle;min-width:2px}}
.bar-q{{background:#66bb6a}}.bar-s{{background:#42a5f5}}.bar-r{{background:#ff8a65}}
.dist-table td{{font-size:12px;padding:4px 8px}}
.score-insight{{background:#e3f2fd;border-radius:8px;padding:12px;margin:10px 0;font-size:13px}}
.domain-grid{{display:grid;grid-template-columns:repeat(auto-fill,minmax(350px,1fr));gap:12px}}
.win-count{{font-size:20px;font-weight:700;color:#2e7d32}}
.tie-count{{font-size:20px;font-weight:700;color:#f57f17}}
.lose-count{{font-size:20px;font-weight:700;color:#c62828}}
footer{{margin-top:40px;padding:15px 0;border-top:1px solid #ddd;font-size:12px;color:#888}}
</style></head><body>
""")

    h.append(f"<h1>Reranker Head-to-Head: Current vs Base vs Jina</h1>")
    h.append(f"<p>Generated: {now} &bull; 4 scenarios &bull; 3 models &bull; per-domain + score distribution analysis</p>")

    # ── Cross-scenario summary table ──
    h.append("<h2>Cross-Scenario Summary</h2>")
    h.append("<table><tr><th>Model</th>")
    for skey, sresults in scenario_results.items():
        sname = sresults[0]["scenario_name"] if sresults else skey
        h.append(f"<th colspan='2'>{sname}</th>")
    h.append("<th>Avg nDCG</th><th>Scenario Wins</th></tr>")
    h.append("<tr><td></td>")
    for _ in scenario_results:
        h.append("<td>nDCG@10</td><td>Avg ms</td>")
    h.append("<td></td><td></td></tr>")

    # Collect per-model averages
    model_labels = [m["label"] for m in HEAD_TO_HEAD_MODELS]
    model_avg_ndcg = {label: [] for label in model_labels}
    model_wins = {label: 0 for label in model_labels}

    for skey, sresults in scenario_results.items():
        valid = [r for r in sresults if "error" not in r]
        if valid:
            best_ndcg = max(r["ndcg_10"] for r in valid)
            for r in valid:
                model_avg_ndcg[r["label"]].append(r["ndcg_10"])
                if r["ndcg_10"] >= best_ndcg - 0.001:
                    model_wins[r["label"]] += 1

    for label in model_labels:
        h.append(f"<tr><td><b>{label}</b></td>")
        for skey, sresults in scenario_results.items():
            valid = [r for r in sresults if "error" not in r]
            r = next((x for x in valid if x["label"] == label), None)
            if r:
                best_ndcg = max(x["ndcg_10"] for x in valid)
                worst_ndcg = min(x["ndcg_10"] for x in valid)
                cls = "best" if r["ndcg_10"] >= best_ndcg - 0.001 else ("worst" if r["ndcg_10"] <= worst_ndcg + 0.001 else "ok")
                h.append(f"<td class='{cls}'>{r['ndcg_10']:.4f}</td>")
                h.append(f"<td>{r['avg_latency_ms']:.0f}ms</td>")
            else:
                h.append("<td>-</td><td>-</td>")

        avg = np.mean(model_avg_ndcg[label]) if model_avg_ndcg[label] else 0
        wins = model_wins[label]
        h.append(f"<td><b>{avg:.4f}</b></td>")
        h.append(f"<td class='{'best' if wins == max(model_wins.values()) else ''}'><b>{wins}/4</b></td>")
        h.append("</tr>")
    h.append("</table>")

    # ── Verdict ──
    best_overall_label = max(model_labels, key=lambda l: np.mean(model_avg_ndcg[l]) if model_avg_ndcg[l] else 0)
    most_wins_label = max(model_labels, key=lambda l: model_wins[l])

    h.append('<div class="verdict">')
    h.append("<h3>Verdict</h3>")
    h.append(f"<p><b>Highest average nDCG across all scenarios:</b> {best_overall_label} "
             f"(avg {np.mean(model_avg_ndcg[best_overall_label]):.4f})</p>")
    h.append(f"<p><b>Most scenario wins:</b> {most_wins_label} ({model_wins[most_wins_label]}/4)</p>")

    # Practical impact
    for label in model_labels:
        if "current" in label:
            current_avg = np.mean(model_avg_ndcg[label])
    for label in model_labels:
        if "current" not in label:
            avg = np.mean(model_avg_ndcg[label]) if model_avg_ndcg[label] else 0
            delta = avg - current_avg
            sign = "+" if delta >= 0 else ""
            color = "#2e7d32" if delta >= 0 else "#c62828"
            # Get avg latency across scenarios
            lats = []
            for sresults in scenario_results.values():
                r = next((x for x in sresults if x["label"] == label and "error" not in x), None)
                if r:
                    lats.append(r["avg_latency_ms"])
            cur_lats = []
            for sresults in scenario_results.values():
                r = next((x for x in sresults if "current" in x.get("label", "") and "error" not in x), None)
                if r:
                    cur_lats.append(r["avg_latency_ms"])
            avg_lat = np.mean(lats) if lats else 0
            cur_avg_lat = np.mean(cur_lats) if cur_lats else 1
            speedup = cur_avg_lat / avg_lat if avg_lat > 0 else 0

            h.append(f"<p><b>{label} vs current:</b> <span style='color:{color}'>{sign}{delta:.4f} nDCG</span>, "
                     f"{speedup:.1f}x faster (avg {avg_lat:.0f}ms vs {cur_avg_lat:.0f}ms)</p>")
    h.append("</div>")

    # ── Per-scenario detail ──
    for skey, sresults in scenario_results.items():
        valid = [r for r in sresults if "error" not in r]
        if not valid:
            continue

        sname = valid[0]["scenario_name"]
        h.append(f'<div class="scenario-box">')
        h.append(f"<h2>{sname}</h2>")
        h.append("<table><tr><th>Model</th><th>nDCG@10</th><th>MRR@10</th><th>Recall@5</th>"
                 "<th>Avg ms</th><th>P50 ms</th><th>P95 ms</th><th>RAM (MB)</th></tr>")
        best_ndcg = max(r["ndcg_10"] for r in valid)
        for r in sorted(valid, key=lambda x: -x["ndcg_10"]):
            cls = " class='best'" if r["ndcg_10"] >= best_ndcg - 0.001 else ""
            h.append(
                f"<tr><td><b>{r['label']}</b></td>"
                f"<td{cls}>{r['ndcg_10']:.4f}</td>"
                f"<td>{r['mrr_10']:.4f}</td>"
                f"<td>{r['recall_5']:.4f}</td>"
                f"<td>{r['avg_latency_ms']:.0f}</td>"
                f"<td>{r['p50_latency_ms']:.0f}</td>"
                f"<td>{r['p95_latency_ms']:.0f}</td>"
                f"<td>{r['ram_model_mb']}</td></tr>"
            )
        h.append("</table></div>")

    # ── Per-domain breakdown ──
    if per_domain:
        h.append("<h2>Per-Domain Breakdown (Real Docs)</h2>")
        domains = sorted(set(
            k.replace("real_docs_", "").replace("adversarial_", "")
            for model_data in per_domain.values()
            for k in model_data.keys()
            if k.startswith("real_docs_")
        ))

        h.append('<div class="domain-grid">')
        for domain in domains:
            h.append(f"<div class='scenario-box'><h3>{domain.replace('_', ' ').title()}</h3>")
            h.append("<table><tr><th>Model</th><th>nDCG@10</th><th>MRR@10</th><th>Recall@5</th><th>Queries</th></tr>")
            domain_vals = []
            for model_label in model_labels:
                key = f"real_docs_{domain}"
                if model_label in per_domain and key in per_domain[model_label]:
                    m = per_domain[model_label][key]
                    domain_vals.append((model_label, m))

            if domain_vals:
                best_d = max(m["ndcg_10"] for _, m in domain_vals)
                for model_label, m in sorted(domain_vals, key=lambda x: -x[1]["ndcg_10"]):
                    cls = " class='best'" if m["ndcg_10"] >= best_d - 0.001 else ""
                    h.append(
                        f"<tr><td><b>{model_label}</b></td>"
                        f"<td{cls}>{m['ndcg_10']:.4f}</td>"
                        f"<td>{m['mrr_10']:.4f}</td>"
                        f"<td>{m['recall_5']:.4f}</td>"
                        f"<td>{m['n_queries']}</td></tr>"
                    )
            h.append("</table></div>")
        h.append("</div>")

    # ── Score distribution analysis ──
    if score_dists:
        h.append("<h2>Score Distribution Analysis (Smart K Implications)</h2>")
        h.append('<p class="score-insight">Different models produce different score distributions. '
                 'This affects Smart K thresholds — if you switch models, you may need to adjust '
                 '<code>rag_smart_k_score_floor</code> in settings.py.</p>')
        h.append("<table><tr><th>Model</th><th>Min</th><th>P10</th><th>P25</th><th>Median</th>"
                 "<th>P75</th><th>P90</th><th>Max</th><th>Mean</th><th>Std</th>"
                 "<th>Relevant (>0.5)</th></tr>")
        for label, scores in score_dists.items():
            arr = np.array(scores)
            above_half = (arr > 0.5).sum() / len(arr) * 100
            h.append(
                f"<tr><td><b>{label}</b></td>"
                f"<td>{np.min(arr):.3f}</td>"
                f"<td>{np.percentile(arr, 10):.3f}</td>"
                f"<td>{np.percentile(arr, 25):.3f}</td>"
                f"<td>{np.median(arr):.3f}</td>"
                f"<td>{np.percentile(arr, 75):.3f}</td>"
                f"<td>{np.percentile(arr, 90):.3f}</td>"
                f"<td>{np.max(arr):.3f}</td>"
                f"<td>{np.mean(arr):.3f}</td>"
                f"<td>{np.std(arr):.3f}</td>"
                f"<td>{above_half:.1f}%</td></tr>"
            )
        h.append("</table>")

        # Smart K recommendation
        h.append('<div class="score-insight">')
        h.append("<b>Smart K threshold recommendation:</b><br>")
        for label, scores in score_dists.items():
            arr = np.array(scores)
            p25 = np.percentile(arr, 25)
            p10 = np.percentile(arr, 10)
            h.append(f"{label}: suggested floor = <b>{p25:.3f}</b> (P25) or <b>{p10:.3f}</b> (P10 aggressive)<br>")
        h.append("</div>")

    h.append(f"<footer>Reranker Head-to-Head &bull; {now} &bull; 4 scenarios × 3 models</footer>")
    h.append("</body></html>")
    return "\n".join(h)


def main():
    parser = argparse.ArgumentParser(description="Reranker benchmark")
    parser.add_argument(
        "--samples",
        type=int,
        default=500,
        help="Number of HotpotQA queries to evaluate (default: 500, ignored with --real-docs)",
    )
    parser.add_argument(
        "--onnx",
        action="store_true",
        help="Also test ONNX Runtime variants of each model",
    )
    parser.add_argument(
        "--real-docs",
        action="store_true",
        help="Use Leepi golden documents (5 domains, 50 QA pairs) instead of HotpotQA",
    )
    parser.add_argument(
        "--head-to-head",
        action="store_true",
        help="Deep 3-model comparison: current vs base vs jina across 4 scenarios",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Output HTML report path (default: reranker_benchmark_<timestamp>.html)",
    )
    args = parser.parse_args()

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    # ── Head-to-head mode ──
    if args.head_to_head:
        print("Reranker Head-to-Head — current vs base vs jina")
        print("Scenarios: real-docs, multilingual, adversarial, long-context")
        print(f"Models: {len(HEAD_TO_HEAD_MODELS)}")

        scenario_results, per_domain, score_dists = run_head_to_head()

        # Console summary
        print(f"\n{'='*120}")
        print("HEAD-TO-HEAD SUMMARY")
        print(f"{'='*120}")
        for skey, sresults in scenario_results.items():
            valid = [r for r in sresults if "error" not in r]
            if valid:
                best = max(valid, key=lambda r: r["ndcg_10"])
                print(f"\n  {sresults[0]['scenario_name']}:")
                for r in sorted(valid, key=lambda x: -x["ndcg_10"]):
                    winner = " ★" if r["ndcg_10"] >= best["ndcg_10"] - 0.001 else ""
                    print(f"    {r['label']:<24} nDCG={r['ndcg_10']:.4f}  avg={r['avg_latency_ms']:.0f}ms{winner}")

        # Save JSON
        json_path = f"reranker_h2h_{timestamp}.json"
        with open(json_path, "w") as f:
            json.dump({
                "timestamp": timestamp,
                "scenario_results": scenario_results,
                "per_domain": per_domain,
                "score_distributions": {k: {"min": float(np.min(v)), "max": float(np.max(v)),
                                             "mean": float(np.mean(v)), "std": float(np.std(v)),
                                             "median": float(np.median(v)),
                                             "p10": float(np.percentile(v, 10)),
                                             "p25": float(np.percentile(v, 25)),
                                             "p75": float(np.percentile(v, 75)),
                                             "p90": float(np.percentile(v, 90))}
                                        for k, v in score_dists.items()},
            }, f, indent=2)
        print(f"\nJSON: {json_path}")

        # Save HTML
        html_path = args.output or f"reranker_h2h_{timestamp}.html"
        html = generate_h2h_html_report(scenario_results, per_domain, score_dists)
        with open(html_path, "w") as f:
            f.write(html)
        print(f"HTML: {html_path}")
        return

    # ── Standard mode ──
    dataset_name = "Leepi Golden Docs" if args.real_docs else "HotpotQA (BEIR)"

    print(f"Reranker Benchmark — {dataset_name}")
    print(f"Models: {len(MODELS)}")
    print(f"ONNX: {'Yes' if args.onnx else 'No'}")

    # Load dataset once
    if args.real_docs:
        benchmarks = load_real_docs_benchmark()
        n_queries = len(benchmarks)
    else:
        benchmarks = load_hotpotqa_beir(n_queries=args.samples)
        n_queries = args.samples

    print(f"Queries: {len(benchmarks)}")

    # Benchmark each model
    all_results = []
    for model_config in MODELS:
        result = benchmark_model_pytorch(model_config, benchmarks)
        all_results.append(result)

        if args.onnx:
            onnx_result = benchmark_model_onnx(model_config, benchmarks)
            all_results.append(onnx_result)

    print_summary(all_results)

    # Save JSON results
    ds_tag = "realdocs" if args.real_docs else "hotpotqa"
    json_path = f"reranker_benchmark_{ds_tag}_{timestamp}.json"
    with open(json_path, "w") as f:
        json.dump(
            {
                "timestamp": timestamp,
                "dataset": dataset_name,
                "n_queries": n_queries,
                "include_onnx": args.onnx,
                "results": all_results,
            },
            f,
            indent=2,
        )
    print(f"\nJSON results saved to: {json_path}")

    # Generate HTML report
    html_path = args.output or f"reranker_benchmark_{ds_tag}_{timestamp}.html"
    html = generate_html_report(all_results, n_queries, args.onnx)
    with open(html_path, "w") as f:
        f.write(html)
    print(f"HTML report saved to: {html_path}")


if __name__ == "__main__":
    main()
