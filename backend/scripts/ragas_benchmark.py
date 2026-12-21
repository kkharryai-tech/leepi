#!/usr/bin/env python3
"""
Leepi.ai — RAGAS Benchmarking Agent

Evaluates RAG pipeline quality using the RAGAS framework (v0.4+).
Uploads diverse documents, runs queries with ground truth, evaluates with RAGAS metrics.
Defaults: 500 samples, SQuAD enabled, interleaved eval every 10 queries.

Features:
    - Interleaved eval: RAGAS scores computed every 10 queries (live feedback)
    - BERTScore: semantic answer quality (on by default, --no-bertscore to disable)
    - Checkpoint/resume: saves progress after each query, resume with --resume
    - Rate limit handling: exponential backoff + jitter for RAGAS evaluation
    - Graceful shutdown: Ctrl+C saves checkpoint + generates partial report
    - Query retry: 3 attempts with backoff on failure/timeout
    - Concurrent queries: --concurrency N for parallel query execution

Usage:
    pip install ragas langchain-openai openai datasets
    python backend/scripts/ragas_benchmark.py --env prod
    python backend/scripts/ragas_benchmark.py --env prod --resume
    python backend/scripts/ragas_benchmark.py --env prod --no-squad --samples 50
    python backend/scripts/ragas_benchmark.py --env prod --eval-every 0  # batch eval at end

Metrics evaluated:
    - Faithfulness: Is the answer grounded in retrieved context?
    - Context Precision: Are relevant contexts ranked higher?
    - Context Recall: Are all relevant facts retrieved?
    - Factual Correctness: Does the answer match the ground truth?
"""

import os
import sys
import json
import time
import uuid
import random
import logging
import argparse
import asyncio
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple
from dataclasses import dataclass, field

import signal
import requests

# ---------------------------------------------------------------------------
# Graceful shutdown
# ---------------------------------------------------------------------------
_shutdown_requested = False
_active_agent: Optional["RAGASBenchmarkAgent"] = None

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(message)s",
    datefmt="%H:%M:%S",
    handlers=[logging.StreamHandler(sys.stdout)],
)
log = logging.getLogger("RAGASBenchmark")

# Add backend/scripts to path for shared report builder
sys.path.insert(0, os.path.join(os.path.dirname(__file__)))
from test_report_builder import load_env_file, pretty, HTMLReportBuilder
from retrieval_metrics import compute_all_retrieval_metrics

# ---------------------------------------------------------------------------
# RAGAS imports (lazy — fail gracefully with install instructions)
# Uses old-style ragas.metrics imports compatible with evaluate()
# NOTE: ragas.metrics.collections classes are NOT compatible with evaluate()
# because they don't inherit from ragas.metrics.base.Metric
# ---------------------------------------------------------------------------
try:
    from ragas import SingleTurnSample, EvaluationDataset, evaluate
    from ragas.metrics import (
        Faithfulness,
        LLMContextPrecisionWithReference,
        LLMContextRecall,
        FactualCorrectness,
    )
    RAGAS_AVAILABLE = True

    # FactualCorrectness has no max_retries param — wrap _ascore with retry
    import numpy as _np

    class FactualCorrectnessWithRetry(FactualCorrectness):
        """FactualCorrectness with retry on NaN (parse failure)."""
        _fc_max_retries: int = 3

        async def _ascore(self, row, callbacks):
            for attempt in range(self._fc_max_retries):
                score = await super()._ascore(row, callbacks)
                if not _np.isnan(score):
                    return score
                if attempt < self._fc_max_retries - 1:
                    log.debug(f"FactualCorrectness retry {attempt + 1}/{self._fc_max_retries}")
            return score  # return NaN if all retries fail

except ImportError:
    RAGAS_AVAILABLE = False
    log.warning("ragas not installed. Run: pip install ragas langchain-openai")

try:
    from langchain_openai import ChatOpenAI
    LANGCHAIN_AVAILABLE = True
except ImportError:
    LANGCHAIN_AVAILABLE = False
    log.warning("langchain-openai not installed. Run: pip install langchain-openai")

try:
    from langchain_groq import ChatGroq
    GROQ_AVAILABLE = True
except ImportError:
    GROQ_AVAILABLE = False

try:
    from datasets import load_dataset
    DATASETS_AVAILABLE = True
except ImportError:
    DATASETS_AVAILABLE = False
    log.warning("datasets not installed. Run: pip install datasets")

try:
    from bert_score import score as bert_score_fn
    BERTSCORE_AVAILABLE = True
except ImportError:
    BERTSCORE_AVAILABLE = False


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
SEPARATOR = "=" * 72
THIN_SEP  = "-" * 72

# ---------------------------------------------------------------------------
# Benchmark Dataset — 50 diverse QA pairs across 5 domains
# ---------------------------------------------------------------------------

# Each document is a factual text block, and each QA pair tests retrieval + generation
BENCHMARK_DOCUMENTS = [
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
- Linear Regression: Predicts continuous values by fitting a line (y = wx + b). Used for house price prediction, stock forecasting. R-squared (R²) measures fit quality (1.0 = perfect).
- Logistic Regression: Despite its name, it's a classification algorithm. Uses the sigmoid function σ(z) = 1/(1+e^(-z)) to predict probabilities. Used for spam detection, disease diagnosis.
- Decision Trees: Tree-like structures making sequential decisions. Split nodes based on information gain (entropy reduction) or Gini impurity. Prone to overfitting without pruning.
- Random Forest: Ensemble of decision trees using bagging (bootstrap aggregating). Typically uses 100-500 trees. Reduces overfitting compared to single trees. Feature importance scores available.
- Support Vector Machines (SVM): Finds optimal hyperplane maximizing margin between classes. Kernel trick maps data to higher dimensions for non-linear separation. Common kernels: linear, polynomial, RBF (radial basis function).
- k-Nearest Neighbors (k-NN): Instance-based learning. Classifies based on majority vote of k nearest training examples. Common distance metrics: Euclidean, Manhattan, Cosine. Typical k values: 3, 5, 7 (odd to break ties).

Unsupervised Learning finds patterns in unlabeled data:
- K-Means Clustering: Partitions data into k clusters by minimizing within-cluster variance. Elbow method or silhouette score determines optimal k. Time complexity: O(nkt) where n=samples, k=clusters, t=iterations.
- Principal Component Analysis (PCA): Dimensionality reduction technique. Projects data onto orthogonal axes of maximum variance. Retaining 95% of variance is a common threshold.
- DBSCAN: Density-based clustering that can find arbitrarily shaped clusters. Parameters: ε (neighborhood radius) and minPts (minimum points to form a cluster). Does not require specifying number of clusters.

Deep Learning uses neural networks with multiple layers:
- Convolutional Neural Networks (CNN): Specialized for image processing. Key layers: convolutional (feature extraction), pooling (downsampling), fully connected. LeNet (1998), AlexNet (2012, won ImageNet), VGG (2014), ResNet (2015, 152 layers).
- Recurrent Neural Networks (RNN): Process sequential data. LSTM (Long Short-Term Memory, 1997) solves vanishing gradient problem with gates (forget, input, output). GRU (Gated Recurrent Unit, 2014) is a simplified variant.
- Transformers (2017): "Attention Is All You Need" paper by Vaswani et al. Self-attention mechanism computes Query, Key, Value matrices. BERT (2018, bidirectional), GPT series (2018-2024, autoregressive), T5 (2019, text-to-text).

Key ML Concepts:
- Bias-Variance Tradeoff: High bias = underfitting, high variance = overfitting. Goal is to minimize total error (bias² + variance + irreducible noise).
- Cross-Validation: k-fold CV (typically k=5 or 10) provides robust performance estimates. Stratified CV maintains class proportions.
- Regularization: L1 (Lasso, sparsity), L2 (Ridge, weight decay), Elastic Net (combines L1+L2). Dropout (randomly zeroing neurons, typically 20-50%) prevents neural network overfitting.
- Gradient Descent: Optimization algorithm. Batch (full dataset), Mini-batch (typically 32-256 samples), Stochastic (single sample). Learning rate typically starts at 0.001-0.01. Adam optimizer (2014) adapts learning rates per parameter.
- Evaluation Metrics: Accuracy, Precision (TP/(TP+FP)), Recall (TP/(TP+FN)), F1-Score (harmonic mean of P&R). AUC-ROC for binary classification. RMSE, MAE for regression.""",
    },
    {
        "id": "economics",
        "title": "Economics — Core Principles and Systems",
        "content": """ECONOMICS — FUNDAMENTAL PRINCIPLES AND SYSTEMS

Economics is the social science studying production, distribution, and consumption of goods and services. It is divided into microeconomics (individual decisions) and macroeconomics (economy-wide phenomena).

Supply and Demand: The most fundamental concept in economics. The Law of Demand states that, ceteris paribus, as price increases, quantity demanded decreases. The Law of Supply states that as price increases, quantity supplied increases. Market equilibrium occurs where supply equals demand. Price elasticity of demand (PED) measures responsiveness: PED = % change in quantity demanded / % change in price. Elastic goods (PED > 1) include luxury items; inelastic goods (PED < 1) include necessities like insulin.

Gross Domestic Product (GDP): The total monetary value of all finished goods and services produced within a country's borders in a specific time period. GDP can be measured three ways: expenditure (C + I + G + (X-M)), income, or production approach. Real GDP adjusts for inflation using a base year. GDP per capita divides by population for living standard comparison. The United States had a GDP of approximately $25.5 trillion in 2022. China was second at approximately $18 trillion.

Inflation: A sustained increase in the general price level. The Consumer Price Index (CPI) measures inflation by tracking prices of a basket of goods. The Federal Reserve targets 2% annual inflation. Hyperinflation (typically defined as >50% per month) occurred in Zimbabwe (2008, peak rate of 79.6 billion percent per month), Weimar Germany (1923, prices doubled every 3 days), and Venezuela (2018, estimated 1,370,000% annually). Deflation (falling prices) can be equally destructive, as seen in Japan's "Lost Decade" (1991-2001).

Monetary Policy: Central banks control money supply and interest rates. The Federal Reserve (US), European Central Bank (EU), and Bank of England (UK) are major central banks. Tools include: open market operations (buying/selling government bonds), reserve requirements, discount rate, and quantitative easing (QE). The federal funds rate is the rate banks charge each other for overnight lending. The Taylor Rule suggests optimal interest rate based on inflation and output gaps.

Fiscal Policy: Government use of spending and taxation to influence the economy. Expansionary fiscal policy (increased spending or tax cuts) stimulates during recessions. Contractionary policy (spending cuts or tax increases) cools overheating economies. The fiscal multiplier measures the total economic impact per dollar of government spending — estimated between 0.5 and 2.5 depending on economic conditions. John Maynard Keynes advocated government intervention during the Great Depression (1929-1939), which saw US unemployment reach 25%.

International Trade: Countries trade based on comparative advantage (David Ricardo, 1817). The World Trade Organization (WTO), established in 1995, has 164 member nations. Trade deficit occurs when imports exceed exports. The US trade deficit was approximately $948 billion in 2022. Tariffs (taxes on imports) protect domestic industries but raise consumer prices. NAFTA (1994, replaced by USMCA in 2020) eliminated most tariffs between US, Canada, and Mexico.

Market Structures: Perfect competition (many sellers, identical products), monopolistic competition (many sellers, differentiated products), oligopoly (few dominant sellers, e.g., airlines, tech), monopoly (single seller, e.g., utilities). The Herfindahl-Hirschman Index (HHI) measures market concentration: <1,500 = competitive, 1,500-2,500 = moderately concentrated, >2,500 = highly concentrated.

Banking and Finance: Fractional reserve banking allows banks to lend out a portion of deposits. The money multiplier = 1/reserve requirement (e.g., 10% reserve = 10x multiplier). The yield curve plots bond yields vs. maturity — an inverted yield curve (short-term rates exceeding long-term) has predicted every US recession since 1955 with one false positive. The 2008 Global Financial Crisis was triggered by subprime mortgage defaults, causing bank failures including Lehman Brothers (largest bankruptcy in US history at $639 billion in assets).""",
    },
]

# 50 QA pairs with ground truth — 10 per document
BENCHMARK_QA_PAIRS: List[Dict[str, str]] = [
    # --- Solar System (10) ---
    {"doc_id": "solar_system", "question": "What is the diameter of Mercury and how long is its orbital period?", "ground_truth": "Mercury has a diameter of 4,879 km and completes one orbit around the Sun in 88 Earth days."},
    {"doc_id": "solar_system", "question": "Why is Venus hotter than Mercury despite being farther from the Sun?", "ground_truth": "Venus is hotter due to a runaway greenhouse effect caused by its thick atmosphere of carbon dioxide, reaching surface temperatures of about 465°C."},
    {"doc_id": "solar_system", "question": "What is the composition of Earth's atmosphere?", "ground_truth": "Earth's atmosphere is composed of 78% nitrogen, 21% oxygen, and 1% other gases."},
    {"doc_id": "solar_system", "question": "How tall is Olympus Mons on Mars?", "ground_truth": "Olympus Mons is 21.9 km tall, nearly 3 times the height of Mount Everest. It is the tallest volcano in the Solar System."},
    {"doc_id": "solar_system", "question": "What are Jupiter's Galilean moons?", "ground_truth": "Jupiter's four Galilean moons are Io, Europa, Ganymede, and Callisto."},
    {"doc_id": "solar_system", "question": "Why would Saturn float in water?", "ground_truth": "Saturn's density is less than water, so it would float if placed in a sufficiently large body of water."},
    {"doc_id": "solar_system", "question": "Who discovered Uranus and when?", "ground_truth": "Uranus was discovered by William Herschel in 1781. It was the first planet discovered using a telescope."},
    {"doc_id": "solar_system", "question": "What are the wind speeds on Neptune?", "ground_truth": "Neptune has the strongest winds in the Solar System, reaching speeds of 2,100 km/h."},
    {"doc_id": "solar_system", "question": "When was Pluto reclassified and how many moons does it have?", "ground_truth": "Pluto was reclassified as a dwarf planet in 2006 by the IAU. It has five known moons: Charon, Nix, Hydra, Kerberos, and Styx."},
    {"doc_id": "solar_system", "question": "What is the largest object in the Asteroid Belt?", "ground_truth": "The largest object in the Asteroid Belt is Ceres, classified as a dwarf planet with a diameter of about 940 km."},

    # --- World War II (10) ---
    {"doc_id": "world_war_2", "question": "When did Germany invade Poland and what was their military strategy called?", "ground_truth": "Germany invaded Poland on September 1, 1939. Their military strategy was called Blitzkrieg (lightning war), relying on fast-moving armored divisions supported by air power."},
    {"doc_id": "world_war_2", "question": "What role did Alan Turing play in WWII?", "ground_truth": "Alan Turing's team at Bletchley Park cracked the German Enigma codes, which proved decisive in the Battle of Britain."},
    {"doc_id": "world_war_2", "question": "How many casualties did Germany suffer at the Battle of Stalingrad?", "ground_truth": "The Battle of Stalingrad cost Germany approximately 800,000 casualties. It was fought from August 1942 to February 1943 and was a turning point in the war."},
    {"doc_id": "world_war_2", "question": "How many ships were damaged at Pearl Harbor and how many Americans were killed?", "ground_truth": "The attack on Pearl Harbor destroyed or damaged 19 Navy ships including 8 battleships, and killed 2,403 Americans."},
    {"doc_id": "world_war_2", "question": "What were the five beaches on D-Day?", "ground_truth": "The five D-Day beaches were Utah, Omaha, Gold, Juno, and Sword. Over 156,000 Allied troops landed on June 6, 1944."},
    {"doc_id": "world_war_2", "question": "How many Jews were killed in the Holocaust?", "ground_truth": "The Holocaust was the systematic murder of six million Jews by the Nazi regime."},
    {"doc_id": "world_war_2", "question": "When did Hitler die and how?", "ground_truth": "Hitler committed suicide in his bunker in Berlin on April 30, 1945."},
    {"doc_id": "world_war_2", "question": "How many people were killed immediately by the atomic bombs?", "ground_truth": "The atomic bomb on Hiroshima (August 6) killed approximately 80,000 immediately, and Nagasaki (August 9) killed approximately 40,000 immediately."},
    {"doc_id": "world_war_2", "question": "What was the Marshall Plan and how much aid did it provide?", "ground_truth": "The Marshall Plan (1948) provided over $13 billion (approximately $150 billion in 2023 dollars) in economic aid to rebuild Western European economies."},
    {"doc_id": "world_war_2", "question": "What was the estimated total death toll of World War II?", "ground_truth": "World War II had an estimated 70-85 million fatalities, making it the deadliest conflict in human history."},

    # --- Human Biology (10) ---
    {"doc_id": "human_biology", "question": "How many times does the human heart beat per day and how much blood does it pump?", "ground_truth": "The human heart beats approximately 100,000 times per day, pumping about 7,570 liters (2,000 gallons) of blood."},
    {"doc_id": "human_biology", "question": "What is the normal blood pressure reading?", "ground_truth": "Normal blood pressure is systolic below 120 mmHg and diastolic below 80 mmHg. High blood pressure (hypertension) is defined as consistently above 130/80 mmHg."},
    {"doc_id": "human_biology", "question": "How many alveoli are in the lungs and what surface area do they provide?", "ground_truth": "The lungs contain approximately 300 million alveoli, providing a surface area of about 70 square meters for gas exchange."},
    {"doc_id": "human_biology", "question": "How many neurons does the human brain contain?", "ground_truth": "The human brain contains approximately 86 billion neurons, each connected to thousands of other neurons via synapses."},
    {"doc_id": "human_biology", "question": "How long is the digestive tract and how long does food take to pass through it?", "ground_truth": "The digestive tract is approximately 9 meters (30 feet) long. Food typically takes 24-72 hours to pass through the entire digestive system."},
    {"doc_id": "human_biology", "question": "How many bones does an adult human have vs. a baby?", "ground_truth": "The adult human skeleton has 206 bones. Babies are born with approximately 270 bones, some of which fuse together during development."},
    {"doc_id": "human_biology", "question": "What is the smallest bone in the human body?", "ground_truth": "The stapes in the middle ear is the smallest bone, only 3 mm long."},
    {"doc_id": "human_biology", "question": "What percentage of white blood cells are neutrophils?", "ground_truth": "Neutrophils are the most abundant white blood cells, making up 60-70% of leukocytes."},
    {"doc_id": "human_biology", "question": "How much does the liver weigh and how many functions does it perform?", "ground_truth": "The liver weighs about 1.5 kg and performs over 500 metabolic functions. It is the largest internal organ."},
    {"doc_id": "human_biology", "question": "What percentage of body weight does the brain use in oxygen consumption?", "ground_truth": "The brain uses 20% of the body's oxygen despite being only 2% of body weight."},

    # --- Machine Learning (10) ---
    {"doc_id": "machine_learning", "question": "Who coined the term 'machine learning' and when?", "ground_truth": "The term Machine Learning was coined by Arthur Samuel in 1959."},
    {"doc_id": "machine_learning", "question": "What is the sigmoid function formula used in logistic regression?", "ground_truth": "The sigmoid function is σ(z) = 1/(1+e^(-z)). Logistic regression uses it to predict probabilities."},
    {"doc_id": "machine_learning", "question": "How many trees does a Random Forest typically use?", "ground_truth": "A Random Forest typically uses 100-500 trees. It is an ensemble of decision trees using bagging (bootstrap aggregating)."},
    {"doc_id": "machine_learning", "question": "What is the time complexity of K-Means clustering?", "ground_truth": "The time complexity of K-Means is O(nkt) where n=samples, k=clusters, t=iterations."},
    {"doc_id": "machine_learning", "question": "When was the Transformer architecture introduced and what was the paper called?", "ground_truth": "The Transformer was introduced in 2017 in the paper 'Attention Is All You Need' by Vaswani et al."},
    {"doc_id": "machine_learning", "question": "What is the bias-variance tradeoff formula?", "ground_truth": "Total error = bias² + variance + irreducible noise. High bias leads to underfitting, high variance leads to overfitting."},
    {"doc_id": "machine_learning", "question": "What is the typical dropout rate for neural networks?", "ground_truth": "Dropout typically randomly zeros 20-50% of neurons to prevent neural network overfitting."},
    {"doc_id": "machine_learning", "question": "What year was AlexNet created and what competition did it win?", "ground_truth": "AlexNet was created in 2012 and won ImageNet."},
    {"doc_id": "machine_learning", "question": "What problem does LSTM solve that standard RNNs have?", "ground_truth": "LSTM (Long Short-Term Memory, 1997) solves the vanishing gradient problem using gates (forget, input, output)."},
    {"doc_id": "machine_learning", "question": "What is the typical learning rate for gradient descent?", "ground_truth": "Learning rate typically starts at 0.001-0.01. The Adam optimizer (2014) adapts learning rates per parameter."},

    # --- Economics (10) ---
    {"doc_id": "economics", "question": "What is price elasticity of demand and what formula is used?", "ground_truth": "Price elasticity of demand (PED) measures responsiveness of quantity demanded to price changes. PED = % change in quantity demanded / % change in price. Elastic goods have PED > 1; inelastic goods have PED < 1."},
    {"doc_id": "economics", "question": "What was the US GDP in 2022?", "ground_truth": "The United States had a GDP of approximately $25.5 trillion in 2022. China was second at approximately $18 trillion."},
    {"doc_id": "economics", "question": "What is the Federal Reserve's inflation target?", "ground_truth": "The Federal Reserve targets 2% annual inflation."},
    {"doc_id": "economics", "question": "What was the peak inflation rate in Zimbabwe in 2008?", "ground_truth": "Zimbabwe experienced hyperinflation in 2008 with a peak rate of 79.6 billion percent per month."},
    {"doc_id": "economics", "question": "What is the fiscal multiplier and what is its typical range?", "ground_truth": "The fiscal multiplier measures the total economic impact per dollar of government spending, estimated between 0.5 and 2.5 depending on economic conditions."},
    {"doc_id": "economics", "question": "How many member nations does the WTO have?", "ground_truth": "The World Trade Organization (WTO), established in 1995, has 164 member nations."},
    {"doc_id": "economics", "question": "What HHI value indicates a highly concentrated market?", "ground_truth": "A Herfindahl-Hirschman Index (HHI) above 2,500 indicates a highly concentrated market. Below 1,500 is competitive, 1,500-2,500 is moderately concentrated."},
    {"doc_id": "economics", "question": "What is the money multiplier formula?", "ground_truth": "The money multiplier = 1/reserve requirement. For example, a 10% reserve requirement gives a 10x multiplier."},
    {"doc_id": "economics", "question": "What has an inverted yield curve historically predicted?", "ground_truth": "An inverted yield curve (short-term rates exceeding long-term) has predicted every US recession since 1955 with one false positive."},
    {"doc_id": "economics", "question": "How large was the Lehman Brothers bankruptcy?", "ground_truth": "Lehman Brothers was the largest bankruptcy in US history at $639 billion in assets, triggered by the 2008 Global Financial Crisis."},
]


# ---------------------------------------------------------------------------
# Benchmark Agent
# ---------------------------------------------------------------------------

class RAGASBenchmarkAgent:
    """RAGAS benchmarking agent for Leepi.ai RAG pipeline."""

    def __init__(
        self,
        base_url: str,
        env: str,
        squad_enabled: bool = False,
        target_samples: int = 50,
        report_every: int = 50,
        skip_cache_clear: bool = False,
        resume: bool = False,
        concurrency: int = 1,
        eval_batch_size: int = 5,
        max_query_retries: int = 3,
        evaluator: str = "openai",
        eval_every: int = 10,
        bertscore: bool = True,
        bertscore_model: str = "microsoft/deberta-xlarge-mnli",
        dataset: str = "squad",
        upload_only: bool = False,
        skip_upload: bool = False,
        golden: bool = False,
        golden_file: str = "backend/scripts/golden_benchmark_500.json",
    ):
        self.base_url = base_url.rstrip("/")
        self.env = env
        self.session = requests.Session()
        self.skip_upload = skip_upload
        self.golden = golden
        self.golden_file = golden_file
        self.golden_qa_pairs: List[Dict[str, Any]] = []
        self.golden_doc_map: Dict[str, str] = {}  # doc title -> uploaded doc ID
        self.golden_metadata: Dict[str, Any] = {}  # golden file metadata
        self.token: Optional[str] = None
        self.user_id: Optional[str] = None
        self.org_id: Optional[str] = None
        self.uid: str = uuid.uuid4().hex
        self.doc_id_map: Dict[str, str] = {}  # doc logical ID -> uploaded doc ID
        self.results: List[Dict] = []
        self.ragas_samples: List[Dict] = []  # Accumulated RAGAS evaluation data
        self.step_count: int = 0
        self._ragas_per_sample_df = None  # DataFrame from RAGAS evaluate()
        self._ragas_metric_cols: List[str] = []  # Column names for RAGAS metrics
        self._start_time: float = time.time()

        # SQuAD integration
        self.squad_enabled: bool = squad_enabled
        self.target_samples: int = max(50, target_samples)
        self.report_every: int = report_every
        self.skip_cache_clear: bool = skip_cache_clear
        self.squad_qa_pairs: List[Dict[str, str]] = []
        self.squad_doc_map: Dict[str, str] = {}  # squad article title -> uploaded doc ID

        # MultiHop-RAG integration
        self.dataset: str = dataset  # "squad", "multihop", or "both"
        self.multihop_qa_pairs: List[Dict[str, Any]] = []
        self.multihop_doc_map: Dict[str, str] = {}  # article title -> uploaded doc ID
        self.multihop_articles: Dict[str, Dict] = {}  # title -> article data

        # Checkpoint / Resume
        self.resume: bool = resume
        self.checkpoint_path: Path = Path(f"ragas_checkpoint_{env}.json")
        self._completed_questions: set = set()
        self._checkpoint_lock = threading.Lock()

        # Performance / Reliability
        self.concurrency: int = max(1, concurrency)
        self.eval_batch_size: int = eval_batch_size
        self.max_query_retries: int = max_query_retries
        self.evaluator: str = evaluator  # "openai" or "groq"
        self.eval_every: int = eval_every  # evaluate every N queries (0=batch at end)
        self._interleaved_eval_dfs: List = []  # accumulated per-batch RAGAS DataFrames
        self._eval_cursor: int = 0  # index into ragas_samples for next eval batch
        self._system_config: Dict = {}  # fetched from API at runtime
        self.bertscore_enabled: bool = bertscore
        self.bertscore_model: str = bertscore_model
        self.upload_only: bool = upload_only

        self.email = "test@example.com"
        self.password = "CHANGE_ME"
        self._token_lock = threading.Lock()

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _get_ragas_metrics(self, evaluator_llm):
        """Return RAGAS metrics appropriate for the current dataset.

        MultiHop-RAG answers are typically 1 word — too short for claim
        decomposition (Faithfulness) or token-level F1 (FactualCorrectness).
        Only Context Precision + Context Recall are meaningful.
        """
        if self.dataset == "multihop":
            return [
                LLMContextPrecisionWithReference(llm=evaluator_llm, max_retries=3),
                LLMContextRecall(llm=evaluator_llm, max_retries=3),
            ]
        return [
            Faithfulness(llm=evaluator_llm, max_retries=3),
            LLMContextPrecisionWithReference(llm=evaluator_llm, max_retries=3),
            LLMContextRecall(llm=evaluator_llm, max_retries=3),
            FactualCorrectnessWithRetry(llm=evaluator_llm),
        ]

    def _refresh_token(self, session: Optional[requests.Session] = None):
        """Re-authenticate and update token on all sessions. Thread-safe."""
        with self._token_lock:
            log.info("  Refreshing auth token...")
            try:
                resp = self.session.post(f"{self.base_url}/api/v1/auth/login", json={
                    "username": self.email, "email": self.email, "password": self.password,
                })
                if resp.status_code == 200:
                    self.token = resp.json()["access_token"]
                    self.session.headers["Authorization"] = f"Bearer {self.token}"
                    if session and session is not self.session:
                        session.headers["Authorization"] = f"Bearer {self.token}"
                    log.info("  Token refreshed successfully")
                else:
                    log.warning(f"  Token refresh failed: HTTP {resp.status_code}")
            except Exception as e:
                log.warning(f"  Token refresh failed: {e}")

    def proof(self, step: str, status: str, summary: str, data: Any = None):
        icon = {"PASS": "✅", "FAIL": "❌", "WARN": "⚠️", "INFO": "📋"}.get(status, "❓")
        entry = {"step": step, "status": status, "summary": summary, "data": data, "ts": datetime.now().isoformat()}
        self.results.append(entry)
        print(f"\n{SEPARATOR}")
        print(f"{icon}  [{status}] {step}")
        print(f"   {summary}")
        if data is not None:
            print(f"{THIN_SEP}")
            proof_str = pretty(data)
            for line in proof_str.split("\n")[:30]:
                print(f"   {line}")
            if len(proof_str.split("\n")) > 30:
                print(f"   ... ({len(proof_str.split(chr(10)))} total lines)")
        print(SEPARATOR)

    # ------------------------------------------------------------------
    # Checkpoint / Resume
    # ------------------------------------------------------------------

    def _save_checkpoint(self):
        """Atomic checkpoint save — write to .tmp then rename."""
        with self._checkpoint_lock:
            tmp = self.checkpoint_path.with_suffix(".tmp")
            # Serialize interleaved eval DataFrames for checkpoint persistence
            eval_records = []
            if self._interleaved_eval_dfs:
                import pandas as pd
                for df in self._interleaved_eval_dfs:
                    eval_records.append(df.to_dict(orient="records"))

            data = {
                "env": self.env,
                "uid": self.uid,
                "base_url": self.base_url,
                "doc_id_map": self.doc_id_map,
                "squad_doc_map": self.squad_doc_map,
                "multihop_doc_map": self.multihop_doc_map,
                "ragas_samples": self.ragas_samples,
                "completed_questions": list(self._completed_questions),
                "squad_qa_pairs": self.squad_qa_pairs,
                "multihop_qa_pairs": self.multihop_qa_pairs,
                "squad_enabled": self.squad_enabled,
                "dataset": self.dataset,
                "target_samples": self.target_samples,
                "timestamp": datetime.now().isoformat(),
                "interleaved_eval_dfs": eval_records,
                "eval_cursor": self._eval_cursor,
            }
            try:
                with open(tmp, "w") as f:
                    json.dump(data, f, indent=2, default=str)
                tmp.rename(self.checkpoint_path)
            except Exception as e:
                log.warning(f"Checkpoint save failed: {e}")

    def _load_checkpoint(self) -> bool:
        """Load checkpoint from disk. Returns True if loaded successfully."""
        if not self.checkpoint_path.exists():
            log.info("No checkpoint found, starting fresh")
            return False
        try:
            with open(self.checkpoint_path) as f:
                ckpt = json.load(f)

            # Validate env matches
            if ckpt.get("env") != self.env:
                log.warning(f"Checkpoint env={ckpt.get('env')} doesn't match {self.env}, ignoring")
                return False

            self.uid = ckpt.get("uid", self.uid)
            self.doc_id_map = ckpt.get("doc_id_map", {})
            self.squad_doc_map = ckpt.get("squad_doc_map", {})
            self.multihop_doc_map = ckpt.get("multihop_doc_map", {})
            all_samples = ckpt.get("ragas_samples", [])
            self.squad_qa_pairs = ckpt.get("squad_qa_pairs", [])
            self.multihop_qa_pairs = ckpt.get("multihop_qa_pairs", [])

            # Keep only successful samples — failed ones will be retried
            self.ragas_samples = [s for s in all_samples if s["status"] == "OK"]
            failed_count = len(all_samples) - len(self.ragas_samples)

            # Build completed set from successful questions only
            self._completed_questions = set(s["question"] for s in self.ragas_samples)

            # Restore interleaved eval DataFrames
            eval_records = ckpt.get("interleaved_eval_dfs", [])
            if eval_records:
                import pandas as pd
                self._interleaved_eval_dfs = [pd.DataFrame(records) for records in eval_records]
                self._eval_cursor = ckpt.get("eval_cursor", len(self.ragas_samples))
                log.info(f"Restored {len(self._interleaved_eval_dfs)} interleaved eval batches")

            log.info(f"Checkpoint loaded: {len(self.ragas_samples)} OK, {failed_count} failed (will retry), "
                     f"{len(self.doc_id_map)} docs, {len(self.squad_qa_pairs)} SQuAD pairs")
            return True
        except (OSError, json.JSONDecodeError, KeyError) as e:
            log.warning(f"Checkpoint load failed, starting fresh: {e}")
            return False

    def _delete_checkpoint(self):
        """Remove checkpoint file after successful completion."""
        try:
            self.checkpoint_path.unlink(missing_ok=True)
            self.checkpoint_path.with_suffix(".tmp").unlink(missing_ok=True)
        except Exception:
            pass

    # ------------------------------------------------------------------
    # Step 0: Authentication
    # ------------------------------------------------------------------

    def authenticate(self):
        print(f"\n{SEPARATOR}\n  STEP 0: AUTHENTICATION\n{SEPARATOR}")
        resp = self.session.post(f"{self.base_url}/api/v1/auth/login", json={
            "username": self.email, "email": self.email, "password": self.password,
        })
        if resp.status_code != 200:
            self.proof("Auth.Login", "FAIL", f"HTTP {resp.status_code}", resp.text)
            sys.exit(1)

        data = resp.json()
        self.token = data["access_token"]
        self.session.headers.update({"Authorization": f"Bearer {self.token}"})

        me = self.session.get(f"{self.base_url}/api/v1/auth/me").json()
        self.user_id = me["id"]
        self.org_id = me.get("org_id") or me.get("current_org_id")
        self.session.headers.update({"X-User-Id": self.user_id, "X-Org-Id": self.org_id})

        self.proof("Auth.Login", "PASS", f"Logged in as {self.email}", {
            "user_id": self.user_id, "org_id": self.org_id,
        })

    def _fetch_system_config(self):
        """Fetch full system state for report metadata.

        Data sources:
        1. Direct settings import (local/docker) — feature flags, models, pipeline config
        2. Qdrant REST API (no auth) — collection stats
        3. Backend API (authenticated) — RAG config, tier, doc count
        4. Railway CLI (prod only) — env vars
        """
        config = {}

        # 1. Direct settings import (script has access to backend code)
        try:
            import sys as _sys
            backend_dir = str(Path(__file__).parent.parent)
            if backend_dir not in _sys.path:
                _sys.path.insert(0, backend_dir)
            from app.platform.config import get_settings
            s = get_settings()

            # Feature flags — every boolean ENABLE_*/enable_* setting
            config["feature_flags"] = {}
            for attr in sorted(dir(s)):
                if (attr.startswith("ENABLE_") or attr.startswith("enable_")) and not attr.startswith("__"):
                    val = getattr(s, attr, None)
                    if isinstance(val, bool):
                        config["feature_flags"][attr] = val
            # Key non-boolean flags
            for attr in ["rag_nli_grounding_enabled", "WARMUP_ALL_NER_MODELS"]:
                val = getattr(s, attr, None)
                if val is not None:
                    config["feature_flags"][attr] = val

            # Models — actual runtime values
            config["models"] = {
                "embedding_model": getattr(s, "openai_embedding_model", "unknown"),
                "embedding_dimensions": getattr(s, "openai_embedding_dimensions", None),
                "llm_provider": getattr(s, "llm_provider", "unknown"),
                "llm_model": getattr(s, "groq_model", "unknown"),
                "reranker_type": getattr(s, "reranker_type", "unknown"),
                "cross_encoder_model": getattr(s, "cross_encoder_rerank_model", "unknown"),
                "ner_models": getattr(s, "NER_MODELS", ""),
            }

            # Pipeline settings — chunking, retrieval, synthesis
            config["pipeline_settings"] = {
                "chunk_size": getattr(s, "chunk_size", None),
                "chunk_overlap": getattr(s, "chunk_overlap", None),
                "rag_context_max_tokens": getattr(s, "rag_context_max_tokens", None),
                "rag_synthesizer_max_tokens": getattr(s, "rag_synthesizer_max_tokens", None),
                "hybrid_search_semantic_weight": getattr(s, "hybrid_search_semantic_weight", None),
                "hybrid_search_rrf_k": getattr(s, "hybrid_search_rrf_k", None),
                "hybrid_search_fetch_multiplier": getattr(s, "hybrid_search_fetch_multiplier", None),
                "rag_retriever_fetch_multiplier": getattr(s, "rag_retriever_fetch_multiplier", None),
                "smart_k_score_floor": getattr(s, "rag_smart_k_score_floor", None),
                "smart_k_z_threshold": getattr(s, "rag_smart_k_z_threshold", None),
                "rag_semantic_cache_max_entries": getattr(s, "rag_semantic_cache_max_entries", None),
                "METADATA_BOOST_FACTOR": getattr(s, "METADATA_BOOST_FACTOR", None),
                "ENABLE_METADATA_BOOST": getattr(s, "ENABLE_METADATA_BOOST", None),
            }

            log.info(f"settings_imported feature_flags={len(config['feature_flags'])} "
                     f"models={len(config['models'])} pipeline={len(config['pipeline_settings'])}")
        except Exception as e:
            log.warning(f"Could not import settings directly: {e}")

        # 2. Qdrant collection stats (REST, no auth)
        try:
            qdrant_port = 6334 if self.env in ("local", "docker") else 6333
            resp = requests.get(f"http://localhost:{qdrant_port}/collections/documents", timeout=5)
            if resp.status_code == 200:
                coll = resp.json()["result"]
                config["qdrant_state"] = {
                    "points_count": coll.get("points_count"),
                    "indexed_vectors_count": coll.get("indexed_vectors_count"),
                    "vector_size": coll["config"]["params"]["vectors"]["size"],
                    "segments_count": coll.get("segments_count"),
                    "status": coll.get("status"),
                }
        except Exception:
            pass

        # 3. Backend API — RAG config, tier, doc count
        try:
            resp = self.session.get(f"{self.base_url}/api/v1/rag/config")
            if resp.status_code == 200:
                config["rag_config"] = resp.json()
        except Exception as e:
            log.debug(f"Failed to fetch RAG config: {e}")

        try:
            resp = self.session.get(f"{self.base_url}/health/detailed")
            if resp.status_code == 200:
                config["health"] = resp.json()
        except Exception:
            pass

        try:
            resp = self.session.get(f"{self.base_url}/api/v1/billing/subscription")
            if resp.status_code == 200:
                config["tier"] = resp.json().get("tier", "unknown")
        except Exception:
            pass

        try:
            resp = self.session.get(f"{self.base_url}/api/v1/documents/?page=1&page_size=1")
            if resp.status_code == 200:
                config["postgres_doc_count"] = resp.json().get("total", 0)
        except Exception:
            pass

        # 4. Railway CLI (prod only) — capture ENABLE_*/RAG_* env vars
        if self.env == "prod":
            try:
                import subprocess as _sp
                result = _sp.run(["railway", "variables", "--json"],
                                 capture_output=True, text=True, timeout=10)
                if result.returncode == 0:
                    env_vars = json.loads(result.stdout)
                    config["railway_env"] = {
                        k: v for k, v in env_vars.items()
                        if k.startswith("ENABLE_") or k.startswith("RAG_")
                        or k in ("NER_MODELS", "RERANKER_TYPE", "CROSS_ENCODER_MODEL",
                                 "GROQ_MODEL", "OPENAI_EMBEDDING_MODEL")
                    }
            except Exception:
                pass

        # Runtime metadata
        config["runtime"] = {
            "python_version": sys.version.split()[0],
            "platform": sys.platform,
        }

        self._system_config = config
        return config

    # ------------------------------------------------------------------
    # Step 0.5: Clear semantic cache
    # ------------------------------------------------------------------

    def clear_cache(self):
        """Clear semantic cache to ensure fresh results."""
        if self.skip_cache_clear:
            self.proof("Cache.Clear", "INFO", "Cache clearing skipped (--no-cache-clear)")
            return

        print(f"\n{SEPARATOR}\n  STEP 0.5: CLEAR SEMANTIC CACHE\n{SEPARATOR}")
        try:
            resp = self.session.delete(f"{self.base_url}/api/v1/rag/cache")
            if resp.status_code == 204:
                self.proof("Cache.Clear", "PASS", "Semantic cache cleared successfully")
            else:
                self.proof("Cache.Clear", "WARN",
                           f"Cache clear returned HTTP {resp.status_code}", resp.text[:300])
        except Exception as e:
            self.proof("Cache.Clear", "WARN", f"Cache clear failed (non-fatal): {e}")

        # Verify cache is empty
        try:
            resp = self.session.get(f"{self.base_url}/api/v1/rag/cache/stats")
            if resp.status_code == 200:
                stats = resp.json()
                self.proof("Cache.Stats", "INFO", f"Cache size: {stats.get('current_size', '?')}", stats)
        except Exception:
            pass

    # ------------------------------------------------------------------
    # Step 0.75: Load SQuAD v2 dataset
    # ------------------------------------------------------------------

    def load_squad_data(self):
        """Load SQuAD v2 QA pairs and map to uploaded documents."""
        if not self.squad_enabled:
            return

        if not DATASETS_AVAILABLE:
            self.proof("SQuAD.Load", "FAIL", "datasets package not installed. Run: pip install datasets")
            return

        print(f"\n{SEPARATOR}\n  STEP 0.75: LOAD SQuAD v2 DATASET\n{SEPARATOR}")

        squad_needed = self.target_samples - len(BENCHMARK_QA_PAIRS)
        if squad_needed <= 0:
            self.proof("SQuAD.Load", "INFO", "No SQuAD samples needed (built-in pairs sufficient)")
            return

        # Load SQuAD v2 validation set
        log.info("Downloading SQuAD v2 validation set from HuggingFace...")
        try:
            dataset = load_dataset("rajpurkar/squad_v2", split="validation")
        except Exception as e:
            self.proof("SQuAD.Load", "FAIL", f"Failed to load SQuAD dataset: {e}")
            return

        # Filter answerable questions only
        answerable = [ex for ex in dataset if len(ex["answers"]["text"]) > 0]
        log.info(f"  {len(answerable)} answerable questions in validation set")

        # Group by article title for balanced sampling
        by_title: Dict[str, List[Dict]] = {}
        for ex in answerable:
            title = ex["title"]
            by_title.setdefault(title, []).append(ex)

        # Sort articles by QA count descending, sample from top articles
        sorted_articles = sorted(by_title.items(), key=lambda x: len(x[1]), reverse=True)

        # Sample evenly across articles with fixed seed for reproducibility
        rng = random.Random(42)
        sampled_pairs = []
        # Round-robin: take up to 15 per article until we have enough
        max_per_article = max(5, squad_needed // min(len(sorted_articles), 20))
        for title, examples in sorted_articles:
            if len(sampled_pairs) >= squad_needed:
                break
            take = min(max_per_article, len(examples), squad_needed - len(sampled_pairs))
            chosen = rng.sample(examples, take)
            for ex in chosen:
                sampled_pairs.append({
                    "doc_id": f"squad_{title.lower().replace(' ', '_').replace(',', '').replace('(', '').replace(')', '')[:40]}",
                    "question": ex["question"],
                    "ground_truth": ex["answers"]["text"][0],
                    "source": "squad_v2",
                    "squad_title": title,
                })

        self.proof("SQuAD.Sample", "INFO",
                   f"Sampled {len(sampled_pairs)} SQuAD QA pairs from {len(set(p['squad_title'] for p in sampled_pairs))} articles")

        # Map SQuAD article titles to uploaded document IDs
        # Search for each unique title individually (API search is more reliable than listing)
        log.info("Mapping SQuAD articles to uploaded documents...")
        try:
            unique_titles = list(set(p["squad_title"] for p in sampled_pairs))
            title_to_doc_id: Dict[str, str] = {}

            for title in unique_titles:
                try:
                    resp = self.session.get(
                        f"{self.base_url}/api/v1/documents/",
                        params={"search": title, "limit": 10},
                    )
                    if resp.status_code == 200:
                        data = resp.json()
                        docs = data.get("items", data if isinstance(data, list) else [])
                        for doc in docs:
                            doc_title = doc.get("title", "")
                            # Match exact title or with underscores replaced
                            if (doc_title == title
                                or doc_title.replace("_", " ") == title.replace("_", " ")
                                or doc_title.lower() == title.lower()
                                or doc_title.lower().replace("_", " ") == title.lower().replace("_", " ")):
                                title_to_doc_id[title] = doc["id"]
                                break
                except Exception as e:
                    log.warning(f"  Search failed for '{title}': {e}")

            log.info(f"  Found {len(title_to_doc_id)}/{len(unique_titles)} articles in API")

            # Match each SQuAD pair to an uploaded document
            matched = 0
            unmatched_titles = set()
            for pair in sampled_pairs:
                title = pair["squad_title"]
                doc_id = title_to_doc_id.get(title)
                if doc_id:
                    self.squad_doc_map[pair["doc_id"]] = doc_id
                    matched += 1
                else:
                    unmatched_titles.add(title)

            self.proof("SQuAD.Map", "PASS" if not unmatched_titles else "WARN",
                       f"Matched {matched}/{len(sampled_pairs)} pairs to uploaded docs "
                       f"({len(title_to_doc_id)}/{len(unique_titles)} articles found)",
                       {"unmatched_titles": list(unmatched_titles)[:10]} if unmatched_titles else None)

            # Remove pairs without matching documents
            if unmatched_titles:
                sampled_pairs = [p for p in sampled_pairs if p["squad_title"] not in unmatched_titles]
                log.info(f"  Kept {len(sampled_pairs)} pairs after removing unmatched")
        except Exception as e:
            self.proof("SQuAD.Map", "FAIL", f"Failed to map documents: {e}")
            return

        self.squad_qa_pairs = sampled_pairs
        self.proof("SQuAD.Ready", "PASS",
                   f"{len(self.squad_qa_pairs)} SQuAD QA pairs ready ({len(set(p['squad_title'] for p in self.squad_qa_pairs))} articles)")

    # ------------------------------------------------------------------
    # Step 0.8: Load MultiHop-RAG dataset
    # ------------------------------------------------------------------

    def load_multihop_data(self):
        """Load MultiHop-RAG corpus (609 articles) + queries (2,556) from HuggingFace."""
        if self.dataset not in ("multihop", "both"):
            return

        if not DATASETS_AVAILABLE:
            self.proof("MultiHop.Load", "FAIL", "datasets package not installed. Run: pip install datasets")
            return

        print(f"\n{SEPARATOR}\n  STEP 0.8: LOAD MULTIHOP-RAG DATASET\n{SEPARATOR}")

        # Load corpus
        log.info("Downloading MultiHop-RAG corpus from HuggingFace...")
        try:
            corpus_ds = load_dataset("yixuantt/MultiHopRAG", "corpus", split="train")
            queries_ds = load_dataset("yixuantt/MultiHopRAG", "MultiHopRAG", split="train")
        except Exception as e:
            self.proof("MultiHop.Load", "FAIL", f"Failed to load MultiHop-RAG dataset: {e}")
            return

        # Build article map
        self.multihop_articles = {}
        for doc in corpus_ds:
            self.multihop_articles[doc["title"]] = {
                "body": doc["body"],
                "category": doc.get("category", ""),
                "author": doc.get("author", ""),
                "source": doc.get("source", ""),
                "published_at": doc.get("published_at", ""),
                "url": doc.get("url", ""),
            }

        log.info(f"  Loaded {len(self.multihop_articles)} articles")

        # Build QA pairs with evidence mapping
        all_pairs = []
        for q in queries_ds:
            evidence_list = q.get("evidence_list", [])
            evidence_titles = list(set(e["title"] for e in evidence_list))
            evidence_facts = [e["fact"] for e in evidence_list]

            all_pairs.append({
                "doc_id": "multihop_all",  # queries search all docs
                "question": q["query"],
                "ground_truth": q["answer"],
                "source": "multihop",
                "question_type": q.get("question_type", "unknown"),
                "evidence_titles": evidence_titles,
                "evidence_facts": evidence_facts,
            })

        # Sample balanced by question type
        by_type: Dict[str, List[Dict]] = {}
        for p in all_pairs:
            by_type.setdefault(p["question_type"], []).append(p)

        # Determine how many multihop samples we need
        if self.dataset == "multihop":
            multihop_needed = self.target_samples
        else:  # both
            multihop_needed = self.target_samples // 2

        rng = random.Random(42)
        sampled = []
        types_list = sorted(by_type.keys())
        per_type = max(1, multihop_needed // len(types_list))

        for qtype in types_list:
            pool = by_type[qtype]
            take = min(per_type, len(pool))
            sampled.extend(rng.sample(pool, take))

        # Fill remainder if needed
        remaining = multihop_needed - len(sampled)
        if remaining > 0:
            used_qs = set(p["question"] for p in sampled)
            leftover = [p for p in all_pairs if p["question"] not in used_qs]
            sampled.extend(rng.sample(leftover, min(remaining, len(leftover))))

        self.multihop_qa_pairs = sampled[:multihop_needed]

        type_counts = {}
        for p in self.multihop_qa_pairs:
            type_counts[p["question_type"]] = type_counts.get(p["question_type"], 0) + 1

        self.proof("MultiHop.Ready", "PASS",
                   f"{len(self.multihop_qa_pairs)} MultiHop-RAG QA pairs ready "
                   f"({len(self.multihop_articles)} articles to upload)",
                   {"by_type": type_counts})

    # ------------------------------------------------------------------
    # Step 0.9: Upload MultiHop-RAG documents
    # ------------------------------------------------------------------

    def upload_multihop_docs(self):
        """Upload MultiHop-RAG news articles. Skips already-mapped docs."""
        if not self.multihop_articles:
            return

        # Only upload articles not already mapped
        to_upload = {t: a for t, a in self.multihop_articles.items() if t not in self.multihop_doc_map}
        if not to_upload:
            self.proof("MultiHop.Upload", "PASS",
                       f"All {len(self.multihop_articles)} MultiHop-RAG articles already exist")
            return

        already = len(self.multihop_articles) - len(to_upload)
        print(f"\n{SEPARATOR}\n  STEP 0.9: UPLOAD MULTIHOP-RAG DOCUMENTS ({len(to_upload)} missing, {already} already exist)\n{SEPARATOR}")

        uploaded = 0
        for title, article in to_upload.items():
            if _shutdown_requested:
                break

            # Build document content with metadata header
            header = f"Title: {title}\n"
            if article.get("author"):
                header += f"Author: {article['author']}\n"
            if article.get("source"):
                header += f"Source: {article['source']}\n"
            if article.get("published_at"):
                header += f"Published: {article['published_at']}\n"
            if article.get("category"):
                header += f"Category: {article['category']}\n"
            header += "\n"

            content = header + article["body"]
            # Add unique marker to prevent dedup
            content += f"\n\nBenchmark run marker: {self.uid}\n"

            # Slugify title for filename
            safe_title = title.lower().replace(" ", "_").replace(",", "").replace("'", "")
            safe_title = "".join(c for c in safe_title if c.isalnum() or c == "_")[:60]
            filename = f"multihop_{safe_title}_{self.uid[:8]}.txt"

            try:
                resp = self.session.post(
                    f"{self.base_url}/api/v1/documents/",
                    files={"file": (filename, content.encode("utf-8"), "text/plain")},
                )
                if resp.status_code in (200, 201):
                    uploaded_id = resp.json()["id"]
                    self.multihop_doc_map[title] = uploaded_id
                    uploaded += 1
                    if uploaded % 50 == 0:
                        log.info(f"  Uploaded {uploaded}/{len(self.multihop_articles)} articles...")
                else:
                    log.warning(f"  Upload failed for '{title[:40]}': HTTP {resp.status_code}")
            except Exception as e:
                log.warning(f"  Upload error for '{title[:40]}': {e}")

            # Small delay to avoid overwhelming the API
            if uploaded % 10 == 0:
                time.sleep(0.5)

        log.info(f"  Uploaded {uploaded}/{len(self.multihop_articles)} articles")

        # Wait for processing
        print(f"\n{THIN_SEP}\n  Waiting for {uploaded} MultiHop-RAG documents to process...\n{THIN_SEP}")
        all_ready = self._wait_for_multihop_documents(timeout=600)

        self.proof("MultiHop.Upload", "PASS" if all_ready else "WARN",
                   f"{len(self.multihop_doc_map)}/{len(self.multihop_articles)} articles uploaded and ready")

    def _wait_for_multihop_documents(self, timeout: int = 600) -> bool:
        """Poll until all MultiHop-RAG documents are completed. Longer timeout for 609 docs."""
        start = time.time()
        pending = set(self.multihop_doc_map.values())
        last_log = 0

        while pending and (time.time() - start) < timeout:
            time.sleep(5)
            for doc_id in list(pending):
                try:
                    r = self.session.get(f"{self.base_url}/api/v1/documents/{doc_id}")
                    status = r.json().get("status", "unknown")
                    if status == "completed":
                        pending.discard(doc_id)
                    elif status == "failed":
                        pending.discard(doc_id)
                        log.warning(f"  Document {doc_id[:8]} FAILED")
                except Exception:
                    pass

            elapsed = time.time() - start
            if elapsed - last_log >= 30:
                log.info(f"  {len(pending)} documents still processing ({elapsed:.0f}s elapsed)...")
                last_log = elapsed

        if pending:
            log.error(f"  {len(pending)} documents still pending after {timeout}s timeout")
            return False
        return True

    def _map_existing_multihop_docs(self):
        """Map existing multihop_* docs on prod to multihop_doc_map by title.

        Fetches all documents from the API, matches titles starting with
        'multihop_' to the HuggingFace corpus titles, and builds the
        multihop_doc_map without re-uploading.
        """
        if not self.multihop_articles:
            return

        print(f"\n{SEPARATOR}\n  STEP 0.9: MAP EXISTING MULTIHOP-RAG DOCUMENTS\n{SEPARATOR}")

        # Fetch all docs from API (paginated)
        all_docs = []
        page = 1
        while True:
            try:
                resp = self.session.get(
                    f"{self.base_url}/api/v1/documents",
                    params={"page": page, "page_size": 50},
                )
                if resp.status_code != 200:
                    log.warning(f"  Failed to fetch page {page}: HTTP {resp.status_code}")
                    break
                items = resp.json().get("items", [])
                if not items:
                    break
                all_docs.extend(items)
                page += 1
            except Exception as e:
                log.warning(f"  Error fetching docs page {page}: {e}")
                break

        # Filter to multihop_* docs
        multihop_docs = [d for d in all_docs if d["title"].startswith("multihop_")]
        log.info(f"  Found {len(multihop_docs)} multihop_* docs on {self.env}")

        # Build reverse lookup: normalized slug -> doc_id
        slug_to_doc = {}
        for doc in multihop_docs:
            slug_to_doc[doc["title"]] = doc["id"]

        # Match HuggingFace corpus titles to uploaded doc titles
        # Upload filename pattern: multihop_{safe_title}_{uid}.txt
        # We match by building the same slug from the HF title
        matched = 0
        for hf_title in self.multihop_articles:
            safe_title = hf_title.lower().replace(" ", "_").replace(",", "").replace("'", "")
            safe_title = "".join(c for c in safe_title if c.isalnum() or c == "_")[:60]
            prefix = f"multihop_{safe_title}"

            # Find doc whose title starts with this prefix
            for doc_title, doc_id in slug_to_doc.items():
                if doc_title.startswith(prefix):
                    self.multihop_doc_map[hf_title] = doc_id
                    matched += 1
                    break

        self.proof("MultiHop.Mapped", "PASS" if matched > 0 else "WARN",
                   f"Mapped {matched}/{len(self.multihop_articles)} articles to existing docs",
                   {"total_multihop_on_server": len(multihop_docs), "mapped": matched})

    # ------------------------------------------------------------------
    # Step 1: Upload all benchmark documents
    # ------------------------------------------------------------------

    def _cleanup_previous_benchmark_docs(self, prefix: str):
        """Delete existing documents with the given prefix to prevent duplicates.

        Previous benchmark runs may have left orphaned documents (e.g., script
        crashed before cleanup, or was interrupted). This ensures a clean slate.
        """
        page = 1
        orphan_ids = []
        while True:
            r = self.session.get(
                f"{self.base_url}/api/v1/documents",
                params={"page": page, "page_size": 100, "search": prefix},
            )
            if r.status_code != 200:
                break
            data = r.json()
            items = data.get("documents", data.get("items", []))
            for doc in items:
                title = doc.get("title", "")
                if title.startswith(prefix):
                    orphan_ids.append(doc["id"])
            if len(orphan_ids) >= data.get("total", 0) or not items:
                break
            page += 1

        if orphan_ids:
            log.info(f"  Cleaning {len(orphan_ids)} orphaned '{prefix}*' docs from previous runs...")
            deleted = 0
            for doc_id in orphan_ids:
                try:
                    resp = self.session.delete(f"{self.base_url}/api/v1/documents/{doc_id}")
                    if resp.status_code in (200, 204):
                        deleted += 1
                except Exception:
                    pass
            log.info(f"  Deleted {deleted}/{len(orphan_ids)} orphaned docs")

    @staticmethod
    def _get_git_commit() -> Optional[str]:
        """Get current git commit hash for reproducibility."""
        try:
            import subprocess
            result = subprocess.run(
                ["git", "rev-parse", "--short", "HEAD"],
                capture_output=True, text=True, timeout=5,
            )
            return result.stdout.strip() if result.returncode == 0 else None
        except Exception:
            return None

    # ------------------------------------------------------------------
    # Golden Benchmark Mode
    # ------------------------------------------------------------------

    def load_golden_data(self):
        """Load frozen golden benchmark set from JSON file and upload/map documents."""
        golden_path = Path(self.golden_file)
        if not golden_path.exists():
            log.error(f"Golden benchmark file not found: {golden_path}")
            log.error(f"  Generate it: python3 backend/scripts/golden_benchmark_generator.py")
            sys.exit(1)

        with open(golden_path) as f:
            golden = json.load(f)

        self.golden_metadata = {
            "version": golden.get("version"),
            "created": golden.get("created"),
            "seed": golden.get("seed"),
            "file_hash": golden.get("file_hash"),
            "datasets": golden.get("datasets", {}),
        }

        questions = golden.get("questions", [])
        log.info(f"  Loaded {len(questions)} golden questions (v{golden.get('version')}, hash={golden.get('file_hash', '?')[:12]})")

        # Group by dataset for logging
        from collections import Counter
        dataset_counts = Counter(q["dataset"] for q in questions)
        for ds, count in sorted(dataset_counts.items()):
            log.info(f"    {ds}: {count}")

        # Convert golden questions to the format expected by _execute_single_query
        for q in questions:
            ds = q["dataset"]
            is_multihop = ds in ("multihop_rag", "multihop_null")

            qa = {
                "question": q["question"],
                "ground_truth": q["ground_truth"],
                "doc_id": q.get("source_doc_title") or q.get("metadata", {}).get("doc_id") or "golden_all",
                "source": f"golden_{ds}",
                "question_type": q.get("question_type"),
                "evidence_titles": q.get("evidence_titles"),
                "golden_id": q["id"],
                "golden_dataset": ds,
                "is_answerable": q.get("is_answerable", True),
                "supporting_facts": q.get("supporting_facts"),
            }
            self.golden_qa_pairs.append(qa)

        self.proof("Golden.Loaded", "PASS",
                   f"Loaded {len(self.golden_qa_pairs)} golden QAs from {golden_path.name}",
                   self.golden_metadata)

    def _map_existing_golden_docs(self, docs: list) -> dict:
        """Check which golden docs already exist on the server.

        Returns dict of doc_id_logical -> server_doc_id for existing docs.
        Matches by checking if server doc title starts with the golden doc_id_logical.
        """
        # Fetch all golden_* docs from server
        existing = {}
        for prefix in ("golden_squad_", "golden_hotpot_", "golden_custom_"):
            page = 1
            while True:
                try:
                    r = self.session.get(
                        f"{self.base_url}/api/v1/documents",
                        params={"page": page, "page_size": 100, "search": prefix},
                    )
                    if r.status_code == 401:
                        self._refresh_token()
                        r = self.session.get(
                            f"{self.base_url}/api/v1/documents",
                            params={"page": page, "page_size": 100, "search": prefix},
                        )
                    if r.status_code != 200:
                        break
                    data = r.json()
                    items = data.get("documents", data.get("items", []))
                    if not items:
                        break
                    for doc in items:
                        title = doc.get("title", "")
                        status = doc.get("status", "")
                        if title.startswith(prefix) and status in ("completed", "processing"):
                            existing[title] = doc["id"]
                    if len(items) < 100:
                        break
                    page += 1
                except Exception as e:
                    log.warning(f"  Error fetching existing golden docs (prefix={prefix}): {e}")
                    break

        if not existing:
            return {}

        # Match golden docs to existing server docs by doc_id_logical prefix
        mapped = {}
        for doc in docs:
            doc_id_logical = doc["id"]
            safe_id = doc_id_logical.replace("/", "_")
            for server_title, server_id in existing.items():
                if server_title.startswith(doc_id_logical) or server_title.startswith(safe_id):
                    mapped[doc_id_logical] = (doc["title"], server_id)
                    break

        return mapped

    def upload_golden_docs(self):
        """Upload golden benchmark documents (SQuAD + HotpotQA paragraphs).

        Checks for existing docs first and only uploads missing ones.
        """
        docs_path = Path(self.golden_file).parent / "golden_benchmark_docs.json"
        if not docs_path.exists():
            log.warning(f"  Golden docs file not found: {docs_path} — skipping doc upload")
            return

        with open(docs_path) as f:
            docs_data = json.load(f)

        docs = docs_data.get("documents", [])
        print(f"\n{SEPARATOR}\n  STEP 1: UPLOAD GOLDEN BENCHMARK DOCUMENTS ({len(docs)} docs)\n{SEPARATOR}")

        # Check which docs already exist on the server
        already_mapped = self._map_existing_golden_docs(docs)

        if already_mapped:
            log.info(f"  Found {len(already_mapped)}/{len(docs)} golden docs already on server — skipping re-upload")
            for doc_id_logical, (doc_title, server_id) in already_mapped.items():
                self.golden_doc_map[doc_title] = server_id

        # Figure out which docs still need uploading
        docs_to_upload = [d for d in docs if d["id"] not in already_mapped]

        if not docs_to_upload:
            self.proof("Golden.Upload", "PASS",
                       f"All {len(docs)} golden docs already exist — 0 uploads needed")
            return

        log.info(f"  Uploading {len(docs_to_upload)} missing golden docs...")

        uploaded = 0
        failed = 0
        for doc in docs_to_upload:
            if _shutdown_requested:
                break

            title = doc["title"]
            content = doc["content"]
            doc_id_logical = doc["id"]

            # Add marker to prevent hash collision
            marked_content = f"{content}\n\nGolden benchmark doc: {doc_id_logical}\n"
            safe_id = doc_id_logical.replace("/", "_")
            filename = f"{safe_id}_{self.uid[:8]}.txt"

            try:
                resp = self.session.post(
                    f"{self.base_url}/api/v1/documents/",
                    files={"file": (filename, marked_content.encode("utf-8"), "text/plain")},
                )
                # Refresh token on 401 and retry once
                if resp.status_code == 401:
                    self._refresh_token()
                    resp = self.session.post(
                        f"{self.base_url}/api/v1/documents/",
                        files={"file": (filename, marked_content.encode("utf-8"), "text/plain")},
                    )
                if resp.status_code in (200, 201):
                    uploaded_id = resp.json()["id"]
                    self.golden_doc_map[title] = uploaded_id
                    uploaded += 1
                    if uploaded % 100 == 0:
                        log.info(f"  Uploaded {uploaded}/{len(docs_to_upload)} missing golden docs...")
                else:
                    failed += 1
                    if failed <= 3:
                        log.warning(f"  Upload failed: {title[:40]} — HTTP {resp.status_code}")
            except Exception as e:
                failed += 1
                if failed <= 3:
                    log.warning(f"  Upload error: {title[:40]} — {e}")

            if uploaded % 20 == 0:
                time.sleep(0.3)  # Don't overwhelm the API

        log.info(f"  Uploaded {uploaded}/{len(docs_to_upload)} missing golden docs ({failed} failed)")

        # Wait for newly uploaded docs to process
        newly_uploaded_ids = {v for k, v in self.golden_doc_map.items()
                             if k not in {t for _, (t, _) in already_mapped.items()}}
        if newly_uploaded_ids:
            print(f"\n{THIN_SEP}\n  Waiting for {len(newly_uploaded_ids)} newly uploaded golden docs to process...\n{THIN_SEP}")
            pending = set(newly_uploaded_ids)
            start = time.time()
            while pending and (time.time() - start) < 600:
                time.sleep(5)
                for doc_id in list(pending):
                    try:
                        r = self.session.get(f"{self.base_url}/api/v1/documents/{doc_id}")
                        if r.status_code == 401:
                            self._refresh_token()
                            r = self.session.get(f"{self.base_url}/api/v1/documents/{doc_id}")
                        status = r.json().get("status", "unknown")
                        if status in ("completed", "failed"):
                            pending.discard(doc_id)
                    except Exception:
                        pass
                if len(pending) % 50 == 0 and pending:
                    log.info(f"  {len(pending)} docs still processing...")

            if pending:
                log.warning(f"  {len(pending)} golden docs still pending after timeout")

        total_mapped = len(already_mapped)
        self.proof("Golden.Upload", "PASS" if not failed else "WARN",
                   f"Reused {total_mapped} existing + uploaded {uploaded} new ({failed} failed)")

    def _map_existing_benchmark_docs(self) -> dict:
        """Check which built-in benchmark docs already exist on the server.

        Returns dict of doc_id_logical -> server_doc_id for existing docs.
        """
        existing = {}
        page = 1
        while True:
            try:
                r = self.session.get(
                    f"{self.base_url}/api/v1/documents",
                    params={"page": page, "page_size": 100, "search": "ragas_benchmark_"},
                )
                if r.status_code == 401:
                    self._refresh_token()
                    r = self.session.get(
                        f"{self.base_url}/api/v1/documents",
                        params={"page": page, "page_size": 100, "search": "ragas_benchmark_"},
                    )
                if r.status_code != 200:
                    break
                data = r.json()
                items = data.get("documents", data.get("items", []))
                if not items:
                    break
                for doc in items:
                    title = doc.get("title", "")
                    status = doc.get("status", "")
                    if title.startswith("ragas_benchmark_") and status in ("completed", "processing"):
                        existing[title] = doc["id"]
                if len(items) < 100:
                    break
                page += 1
            except Exception:
                break

        if not existing:
            return {}

        mapped = {}
        for doc_def in BENCHMARK_DOCUMENTS:
            doc_id_logical = doc_def["id"]
            prefix = f"ragas_benchmark_{doc_id_logical}"
            for server_title, server_id in existing.items():
                if server_title.startswith(prefix):
                    mapped[doc_id_logical] = server_id
                    break

        return mapped

    def upload_documents(self):
        """Upload built-in benchmark documents. Checks existing first, only uploads missing."""
        print(f"\n{SEPARATOR}\n  STEP 1: UPLOAD BENCHMARK DOCUMENTS ({len(BENCHMARK_DOCUMENTS)} docs)\n{SEPARATOR}")

        # Check which docs already exist
        already_mapped = self._map_existing_benchmark_docs()
        if already_mapped:
            log.info(f"  Found {len(already_mapped)}/{len(BENCHMARK_DOCUMENTS)} built-in docs already on server")
            self.doc_id_map.update(already_mapped)

        docs_to_upload = [d for d in BENCHMARK_DOCUMENTS if d["id"] not in already_mapped]
        if not docs_to_upload:
            self.proof("Upload.Summary", "PASS",
                       f"All {len(BENCHMARK_DOCUMENTS)} built-in docs already exist — 0 uploads needed")
            return

        log.info(f"  Uploading {len(docs_to_upload)} missing built-in docs...")

        for doc_def in docs_to_upload:
            doc_id_logical = doc_def["id"]
            title = doc_def["title"]
            content = doc_def["content"]

            # Add unique marker to prevent content hash collision
            marked_content = f"{content}\n\nBenchmark run marker: {self.uid}\n"

            filename = f"ragas_benchmark_{doc_id_logical}_{self.uid[:8]}.txt"
            resp = self.session.post(
                f"{self.base_url}/api/v1/documents/",
                files={"file": (filename, marked_content.encode("utf-8"), "text/plain")},
            )
            if resp.status_code not in (200, 201):
                self.proof(f"Upload.{doc_id_logical}", "FAIL", f"HTTP {resp.status_code}", resp.text[:300])
                continue

            uploaded_id = resp.json()["id"]
            self.doc_id_map[doc_id_logical] = uploaded_id
            self.proof(f"Upload.{doc_id_logical}", "PASS", f"{title} → {uploaded_id}", {
                "doc_id": uploaded_id, "chars": len(marked_content), "filename": filename,
            })

        # Only wait for newly uploaded docs
        newly_uploaded = {v for k, v in self.doc_id_map.items() if k not in already_mapped}
        if newly_uploaded:
            print(f"\n{THIN_SEP}\n  Waiting for {len(newly_uploaded)} newly uploaded docs to process...\n{THIN_SEP}")
            all_ready = self._wait_for_documents()
        else:
            all_ready = True

        self.proof("Upload.Summary", "PASS" if all_ready else "WARN",
                   f"Reused {len(already_mapped)} existing + uploaded {len(docs_to_upload)} new — "
                   f"{len(self.doc_id_map)}/{len(BENCHMARK_DOCUMENTS)} ready")

    def _wait_for_documents(self, timeout: int = 180) -> bool:
        """Poll until all documents are completed."""
        start = time.time()
        pending = set(self.doc_id_map.values())

        while pending and (time.time() - start) < timeout:
            time.sleep(3)
            for doc_id in list(pending):
                try:
                    r = self.session.get(f"{self.base_url}/api/v1/documents/{doc_id}")
                    status = r.json().get("status", "unknown")
                    if status == "completed":
                        pending.discard(doc_id)
                        log.info(f"  Document {doc_id[:8]} completed ({len(pending)} remaining)")
                    elif status == "failed":
                        pending.discard(doc_id)
                        log.warning(f"  Document {doc_id[:8]} FAILED")
                except Exception as e:
                    log.warning(f"  Poll error for {doc_id[:8]}: {e}")

        if pending:
            log.error(f"  {len(pending)} documents still pending after {timeout}s timeout")
            return False
        return True

    # ------------------------------------------------------------------
    # Step 2: Run RAG queries and collect RAGAS evaluation data
    # ------------------------------------------------------------------

    def _execute_single_query(
        self, i: int, qa: Dict, total: int, session: requests.Session
    ) -> Dict:
        """Execute a single RAG query with retry logic. Returns sample dict."""
        question = qa["question"]
        ground_truth = qa["ground_truth"]
        doc_logical_id = qa["doc_id"]

        is_multihop = qa.get("source") == "multihop"
        if is_multihop:
            # MultiHop queries search ALL documents (retrieval is the test)
            # Pass None to search all user docs (avoids 100-doc API limit)
            query_doc_ids = None
        else:
            target_doc_id = self.doc_id_map.get(doc_logical_id) or self.squad_doc_map.get(doc_logical_id)
            query_doc_ids = [target_doc_id] if target_doc_id else list(self.doc_id_map.values())

        for attempt in range(self.max_query_retries):
            if _shutdown_requested:
                return {
                    "question": question, "ground_truth": ground_truth,
                    "answer": "", "contexts": [], "latency_ms": 0,
                    "doc_id": doc_logical_id, "source": qa.get("source", "custom"),
                    "status": "SHUTDOWN",
                }

            t0 = time.time()
            try:
                # Use simple strategy — single-pass retrieval + reranker matches
                # multi_hop quality at 3-5x less latency (validated on 55 samples Mar 14)
                strategy = "simple"
                query_body = {
                    "query": question,
                    "top_k": 10,
                    "rerank": True,
                    "strategy": strategy,
                    "include_citations": True,
                    "include_confidence": True,
                    "include_debug": True,
                    "temperature": 0.3,
                    "max_tokens": 1000,
                    "model": "llama-3.3-70b-versatile",
                }
                if query_doc_ids is not None:
                    query_body["document_ids"] = query_doc_ids
                resp = session.post(
                    f"{self.base_url}/api/v1/rag/query",
                    json=query_body,
                    timeout=120,
                )
                latency_ms = (time.time() - t0) * 1000

                # Retry on 401 (token expired), 429, 5xx
                if resp.status_code == 401:
                    if attempt < self.max_query_retries - 1:
                        self._refresh_token(session)
                        log.warning(f"  Query {i} token expired, refreshed, retrying...")
                        continue
                if resp.status_code == 429 or resp.status_code >= 500:
                    if attempt < self.max_query_retries - 1:
                        wait = (2 ** attempt) + random.uniform(0, 1)
                        log.warning(f"  Query {i} HTTP {resp.status_code}, retry {attempt+1} in {wait:.0f}s")
                        time.sleep(wait)
                        continue

                if resp.status_code not in (200, 201):
                    return {
                        "question": question, "ground_truth": ground_truth,
                        "answer": "", "contexts": [], "latency_ms": latency_ms,
                        "doc_id": doc_logical_id, "source": qa.get("source", "custom"),
                        "status": f"HTTP_{resp.status_code}",
                    }

                data = resp.json()
                answer = data.get("response", "")
                contexts = data.get("retrieved_contexts", [])
                citations = data.get("citations", [])
                debug = data.get("debug") or {}

                # Compute retrieval quality metrics (pure math, no LLM)
                actual_contexts = contexts if contexts else [c.get("text", "") for c in citations]
                retrieval_scores = compute_all_retrieval_metrics(actual_contexts, ground_truth, question=question)

                # Evidence-based retrieval metrics for multihop queries
                evidence_scores = {}
                if is_multihop and qa.get("evidence_titles"):
                    evidence_titles = qa["evidence_titles"]
                    chunks_detail = debug.get("chunks_detail", [])
                    retrieved_titles = [
                        c.get("document_title", "") for c in chunks_detail
                    ]
                    # Fallback: if chunks_detail is empty (multi_hop strategy
                    # may not populate it), extract titles from citations
                    if not retrieved_titles and citations:
                        retrieved_titles = [
                            c.get("document_title", "") for c in citations
                        ]
                    # Normalize titles for fuzzy matching
                    # HF evidence: "Sam Bankman-Fried's criminal trial begins"
                    # Retrieved:   "multihop_sam_bankman_frieds_criminal_trial_begins_ce235ba6"
                    import re as _re
                    def _norm(t: str) -> str:
                        t = t.strip().lower()
                        # Strip multihop_ prefix and _hexsuffix
                        t = _re.sub(r"^multihop_", "", t)
                        t = _re.sub(r"_[0-9a-f]{8}$", "", t)
                        # Normalize separators and punctuation
                        t = t.replace("_", " ").replace("-", " ").replace("'", "").replace("'", "")
                        return " ".join(t.split())

                    def _matches(retrieved: str, evidence_set: set[str]) -> bool:
                        """Check if retrieved title matches any evidence title via substring."""
                        for ev in evidence_set:
                            # Either direction substring match after normalization
                            if ev in retrieved or retrieved in ev:
                                return True
                            # Also try first 30 chars overlap (handles truncation)
                            if len(ev) > 10 and len(retrieved) > 10:
                                if ev[:30] == retrieved[:30]:
                                    return True
                        return False

                    norm_evidence = {_norm(t) for t in evidence_titles}
                    norm_retrieved = [_norm(t) for t in retrieved_titles]

                    # Evidence Hit@K: is at least one evidence doc in top K?
                    for k in (1, 3, 5, 10):
                        top_k = norm_retrieved[:k]
                        hit = any(_matches(rt, norm_evidence) for rt in top_k)
                        evidence_scores[f"evidence_hit_at_{k}"] = 1.0 if hit else 0.0

                    # Evidence Recall@K: fraction of evidence docs found in top K
                    for k in (3, 5, 10):
                        top_k = norm_retrieved[:k]
                        found = sum(1 for ev in norm_evidence if any(_matches(rt, {ev}) for rt in top_k))
                        evidence_scores[f"evidence_recall_at_{k}"] = found / len(norm_evidence) if norm_evidence else 0.0

                    # Evidence MRR: reciprocal rank of first evidence doc
                    evidence_mrr = 0.0
                    for rank, t in enumerate(norm_retrieved):
                        if _matches(t, norm_evidence):
                            evidence_mrr = 1.0 / (rank + 1)
                            break
                    evidence_scores["evidence_mrr"] = evidence_mrr

                return {
                    "question": question,
                    "ground_truth": ground_truth,
                    "answer": answer,
                    "contexts": contexts if contexts else [c.get("text", "") for c in citations],
                    "latency_ms": latency_ms,
                    "confidence": data.get("confidence_score"),
                    "citations_count": len(citations),
                    "chunks_retrieved": data.get("chunks_retrieved") or debug.get("context_chunks_count") or len(debug.get("chunks_detail", [])) or 0,
                    "model_used": data.get("model_used", "unknown"),
                    "strategy_used": data.get("strategy_used", "unknown"),
                    "tokens_used": data.get("tokens_used", 0),
                    "doc_id": doc_logical_id,
                    "source": qa.get("source", "custom"),
                    "status": "OK",
                    # Debug trace fields
                    "routing_complexity": debug.get("routing_complexity"),
                    "routing_confidence": debug.get("routing_confidence"),
                    "effective_query": debug.get("effective_query"),
                    "spell_corrected": debug.get("spell_corrected"),
                    "chunks_after_filter": debug.get("chunks_after_filter"),
                    "retrieval_is_fallback": debug.get("retrieval_is_fallback"),
                    "retrieval_min_score": debug.get("retrieval_min_score"),
                    "retrieval_max_score": debug.get("retrieval_max_score"),
                    "retrieval_avg_score": debug.get("retrieval_avg_score"),
                    "context_tokens": debug.get("context_tokens"),
                    "context_truncated": debug.get("context_truncated"),
                    "tokens_input": debug.get("tokens_input"),
                    "tokens_output": debug.get("tokens_output"),
                    "finish_reason": debug.get("finish_reason"),
                    "latency_retrieval_ms": debug.get("retrieval_ms"),
                    "latency_synthesis_ms": debug.get("synthesis_ms"),
                    # Detailed pipeline latency breakdown
                    "latency_guard_ms": debug.get("guard_ms"),
                    "latency_spell_ms": debug.get("spell_ms"),
                    "latency_rewrite_ms": debug.get("rewrite_ms"),
                    "latency_route_ms": debug.get("route_ms"),
                    "latency_cache_ms": debug.get("cache_ms"),
                    "latency_optimization_ms": debug.get("optimization_ms"),
                    "latency_strategy_ms": debug.get("strategy_ms"),
                    "latency_guardrail_ms": debug.get("guardrail_ms"),
                    "latency_citation_ms": debug.get("citation_ms"),
                    "latency_total_ms": debug.get("total_ms"),
                    # Retrieval detail
                    "retrieval_reranked": debug.get("retrieval_reranked"),
                    "context_chunks_count": debug.get("context_chunks_count"),
                    "query_variants_count": debug.get("query_variants_count"),
                    "optimization_used": debug.get("optimization_used"),
                    "strategy_requested": debug.get("strategy_requested"),
                    "guardrail_passed": debug.get("guardrail_passed"),
                    "chunks_detail_json": json.dumps(debug.get("chunks_detail", [])),
                    # Retrieval quality metrics (MRR, NDCG, Hit Rate, Recall)
                    **retrieval_scores,
                    **evidence_scores,
                    # Multihop metadata
                    "question_type": qa.get("question_type"),
                    "evidence_titles": qa.get("evidence_titles"),
                    # Refusal tracking (answer says "could not find")
                    "is_refusal": "could not find" in answer.lower(),
                }

            except requests.exceptions.Timeout:
                if attempt < self.max_query_retries - 1:
                    log.warning(f"  Query {i} timeout, retry {attempt+1}/{self.max_query_retries}")
                    continue
                return {
                    "question": question, "ground_truth": ground_truth,
                    "answer": "", "contexts": [], "latency_ms": 120000,
                    "doc_id": doc_logical_id, "source": qa.get("source", "custom"),
                    "status": "TIMEOUT",
                }
            except Exception as e:
                if attempt < self.max_query_retries - 1:
                    time.sleep(2 ** attempt)
                    continue
                return {
                    "question": question, "ground_truth": ground_truth,
                    "answer": "", "contexts": [], "latency_ms": 0,
                    "doc_id": doc_logical_id, "source": qa.get("source", "custom"),
                    "status": "ERROR",
                }

        # Should not reach here, but safety fallback
        return {
            "question": question, "ground_truth": ground_truth,
            "answer": "", "contexts": [], "latency_ms": 0,
            "doc_id": doc_logical_id, "source": qa.get("source", "custom"),
            "status": "ERROR",
        }

    def run_benchmark_queries(self):
        """Execute all benchmark QA pairs and collect data for RAGAS evaluation."""
        # Merge QA pairs based on mode
        all_qa_pairs: List[Dict[str, str]] = []
        if self.golden:
            all_qa_pairs = list(self.golden_qa_pairs)
        else:
            if self.dataset in ("squad", "both"):
                for qa in BENCHMARK_QA_PAIRS:
                    merged = dict(qa)
                    merged.setdefault("source", "custom")
                    all_qa_pairs.append(merged)
                all_qa_pairs.extend(self.squad_qa_pairs)
            all_qa_pairs.extend(self.multihop_qa_pairs)

        # Filter out already-completed queries (checkpoint resume)
        pending_pairs = [
            (i, qa) for i, qa in enumerate(all_qa_pairs, 1)
            if qa["question"] not in self._completed_questions
        ]
        skipped = len(all_qa_pairs) - len(pending_pairs)

        print(f"\n{SEPARATOR}\n  STEP 2: RUNNING {len(all_qa_pairs)} BENCHMARK QUERIES\n{SEPARATOR}")
        if skipped:
            print(f"  Resuming: {skipped} already completed, {len(pending_pairs)} remaining")
        if self.squad_qa_pairs:
            print(f"  (50 built-in + {len(self.squad_qa_pairs)} SQuAD = {len(all_qa_pairs)} total)")
        if self.concurrency > 1:
            print(f"  Concurrency: {self.concurrency} workers")

        if self.concurrency > 1:
            self._run_queries_concurrent(pending_pairs, len(all_qa_pairs))
        else:
            self._run_queries_sequential(pending_pairs, len(all_qa_pairs))

    def _run_queries_sequential(self, pending_pairs: list, total: int):
        """Run queries one at a time, evaluating every eval_every queries."""
        queries_since_eval = 0

        for i, qa in pending_pairs:
            if _shutdown_requested:
                log.warning("Shutdown requested, stopping queries")
                break

            question = qa["question"]
            ground_truth = qa["ground_truth"]

            print(f"\n{THIN_SEP}")
            print(f"  Query {i}/{total}")
            print(THIN_SEP)

            sample = self._execute_single_query(i, qa, total, self.session)
            self.ragas_samples.append(sample)
            # Only mark as completed if successful — failed queries retry on --resume
            if sample["status"] == "OK":
                self._completed_questions.add(question)
            self._save_checkpoint()

            # Log result with live Q/A/GT detail
            if sample["status"] == "OK":
                self._print_live_qa(i, total, sample)
                self.proof(f"Query.{i}", "PASS",
                           f"Answer: {sample['answer'][:100]}...",
                           {
                               "question": question,
                               "answer_preview": sample["answer"][:200],
                               "ground_truth_preview": ground_truth[:200],
                               "contexts_count": len(sample.get("contexts", [])),
                               "citations": sample.get("citations_count", 0),
                               "confidence": sample.get("confidence"),
                               "latency_ms": round(sample["latency_ms"], 1),
                               "model": sample.get("model_used"),
                           })
            else:
                print(f"\n  ❌ QUERY {i}/{total}  [{sample['status']}]")
                print(f"  ┌─ Q: {question}")
                print(f"  └─ GT: {ground_truth}")
                self.proof(f"Query.{i}", "FAIL",
                           f"{sample['status']}: {question[:80]}",
                           {"question": question})

            self._maybe_report_progress(i)

            # Interleaved RAGAS evaluation every eval_every queries
            if self.eval_every > 0:
                queries_since_eval += 1
                if queries_since_eval >= self.eval_every:
                    self._run_interleaved_eval(i)
                    queries_since_eval = 0

        # Evaluate any remaining unevaluated samples
        if self.eval_every > 0 and queries_since_eval > 0:
            ok_count = len(self.ragas_samples)
            self._run_interleaved_eval(ok_count)

    def _run_interleaved_eval(self, step: int):
        """Evaluate unevaluated samples since last eval and print cumulative scores."""
        if not RAGAS_AVAILABLE:
            return

        # Get unevaluated OK samples
        unevaluated = [
            s for s in self.ragas_samples[self._eval_cursor:]
            if s["status"] == "OK" and s["answer"]
        ]
        if not unevaluated:
            self._eval_cursor = len(self.ragas_samples)
            return

        # Build evaluator LLM
        try:
            if self.evaluator == "groq":
                if not GROQ_AVAILABLE or not os.getenv("GROQ_API_KEY"):
                    return
                evaluator_llm = ChatGroq(
                    model="llama-3.3-70b-versatile",
                    api_key=os.getenv("GROQ_API_KEY"),
                    request_timeout=60, max_retries=3,
                )
            else:
                if not LANGCHAIN_AVAILABLE or not os.getenv("OPENAI_API_KEY"):
                    return
                evaluator_llm = ChatOpenAI(
                    model="gpt-4o-mini",
                    api_key=os.getenv("OPENAI_API_KEY"),
                    request_timeout=60, max_retries=3,
                )

            metrics = self._get_ragas_metrics(evaluator_llm)

            ragas_samples = [
                SingleTurnSample(
                    user_input=s["question"],
                    response=s["answer"],
                    retrieved_contexts=s["contexts"] if s["contexts"] else ["No context retrieved"],
                    reference=s["ground_truth"],
                )
                for s in unevaluated
            ]

            batch_dataset = EvaluationDataset(samples=ragas_samples)
            result = evaluate(dataset=batch_dataset, metrics=metrics)
            batch_df = result.to_pandas()
            self._interleaved_eval_dfs.append(batch_df)

            # Print per-sample scores for this batch
            import pandas as pd
            score_cols = [c for c in batch_df.columns
                          if c not in ("user_input", "response", "retrieved_contexts", "reference")]
            total_evaluated = sum(len(df) for df in self._interleaved_eval_dfs)
            for row_idx in range(len(batch_df)):
                row = batch_df.iloc[row_idx]
                q = str(row.get("user_input", ""))[:60]
                parts = []
                for col in score_cols:
                    val = row[col]
                    if pd.notna(val):
                        parts.append(f"{col}={val:.2f}")
                    else:
                        parts.append(f"{col}=NaN")
                print(f"    eval: {', '.join(parts)}  — {q}")

            # Print cumulative scores
            cum_df = pd.concat(self._interleaved_eval_dfs, ignore_index=True)
            cum_cols = [c for c in cum_df.columns
                        if c not in ("user_input", "response", "retrieved_contexts", "reference")]

            name_map = {
                "faithfulness": "Faithfulness",
                "llm_context_precision_with_reference": "Context Precision",
                "context_recall": "Context Recall",
                "factual_correctness(mode=f1)": "Factual Correctness",
            }

            # Refusal tracking in cumulative view
            ok_all = [s for s in self.ragas_samples if s["status"] == "OK"]
            refusals_all = [s for s in ok_all if s.get("is_refusal")]
            refusal_line = f"  ⛔ Refusals: {len(refusals_all)}/{len(ok_all)} ({len(refusals_all)/len(ok_all)*100:.1f}%)" if refusals_all else ""

            print(f"\n  {'🎯 RAGAS CUMULATIVE SCORES':=<86}")
            print(f"  {total_evaluated} samples evaluated (step {step})")
            if refusal_line:
                print(refusal_line)
            for col in cum_cols:
                vals = cum_df[col].dropna()
                if len(vals) > 0:
                    mean_val = vals.mean()
                    nan_count = cum_df[col].isna().sum()
                    bar = "█" * int(mean_val * 30)
                    label = name_map.get(col, col)
                    nan_str = f" (NaN={nan_count})" if nan_count > 0 else ""
                    print(f"  {label:<22} {mean_val:.3f}  {bar}{nan_str}")
            print(f"  {'':=<86}")

            # Retrieval metrics cumulative (from all OK samples, not just RAGAS-evaluated)
            ok_samples = [s for s in self.ragas_samples if s["status"] == "OK"]
            ret_keys = ["mrr", "ndcg", "hit_rate_at_1", "hit_rate_at_3", "hit_rate_at_5",
                        "hit_rate_at_10", "recall_at_1", "recall_at_3", "recall_at_5", "recall_at_10"]
            ret_label = {
                "mrr": "MRR", "ndcg": "NDCG",
                "hit_rate_at_1": "Hit@1", "hit_rate_at_3": "Hit@3",
                "hit_rate_at_5": "Hit@5", "hit_rate_at_10": "Hit@10",
                "recall_at_1": "Recall@1", "recall_at_3": "Recall@3",
                "recall_at_5": "Recall@5", "recall_at_10": "Recall@10",
            }
            print(f"  {'📏 RETRIEVAL METRICS CUMULATIVE':=<86}")
            print(f"  {len(ok_samples)} queries")
            for key in ret_keys:
                vals = [s[key] for s in ok_samples if s.get(key) is not None]
                if vals:
                    avg = sum(vals) / len(vals)
                    bar = "█" * int(avg * 30)
                    print(f"  {ret_label[key]:<22} {avg:.3f}  {bar}")
            print(f"  {'':=<86}")

            # Question fallback stats
            fb_samples = [s for s in ok_samples if s.get("question_fallback")]
            nfb_samples = [s for s in ok_samples if not s.get("question_fallback")]
            if fb_samples:
                fb_mrr = [s["mrr"] for s in fb_samples if s.get("mrr") is not None]
                nfb_mrr = [s["mrr"] for s in nfb_samples if s.get("mrr") is not None]
                fb_avg = sum(fb_mrr) / len(fb_mrr) if fb_mrr else 0
                nfb_avg = sum(nfb_mrr) / len(nfb_mrr) if nfb_mrr else 0
                print(f"  {'🔄 QUESTION FALLBACK (short ground truth → used question for relevance)':=<86}")
                print(f"  Fallback samples: {len(fb_samples)}/{len(ok_samples)} ({len(fb_samples)/len(ok_samples)*100:.1f}%)")
                print(f"  MRR (fallback):     {fb_avg:.3f}  {'█' * int(fb_avg * 30)}")
                print(f"  MRR (non-fallback): {nfb_avg:.3f}  {'█' * int(nfb_avg * 30)}")
                print(f"  {'':=<86}")

            # Evidence-based metrics cumulative (multihop only)
            multihop_ok = [s for s in ok_samples if s.get("source") == "multihop"]
            if multihop_ok:
                ev_keys = [
                    "evidence_mrr", "evidence_hit_at_1", "evidence_hit_at_3",
                    "evidence_hit_at_5", "evidence_hit_at_10",
                    "evidence_recall_at_3", "evidence_recall_at_5", "evidence_recall_at_10",
                ]
                ev_label = {
                    "evidence_mrr": "Evidence MRR",
                    "evidence_hit_at_1": "Evidence Hit@1",
                    "evidence_hit_at_3": "Evidence Hit@3",
                    "evidence_hit_at_5": "Evidence Hit@5",
                    "evidence_hit_at_10": "Evidence Hit@10",
                    "evidence_recall_at_3": "Evidence Recall@3",
                    "evidence_recall_at_5": "Evidence Recall@5",
                    "evidence_recall_at_10": "Evidence Recall@10",
                }
                print(f"  {'🔗 EVIDENCE METRICS CUMULATIVE':=<86}")
                print(f"  {len(multihop_ok)} multihop queries")
                for key in ev_keys:
                    vals = [s[key] for s in multihop_ok if s.get(key) is not None]
                    if vals:
                        avg = sum(vals) / len(vals)
                        bar = "█" * int(avg * 30)
                        print(f"  {ev_label[key]:<22} {avg:.3f}  {bar}")

                # Per question_type breakdown (with refusal rate)
                for qt in ("comparison", "inference_query", "temporal", "null_query"):
                    qt_samples = [s for s in multihop_ok if s.get("question_type") == qt]
                    if qt_samples:
                        qt_refusals = sum(1 for s in qt_samples if s.get("is_refusal"))
                        ev_mrr_vals = [s["evidence_mrr"] for s in qt_samples if s.get("evidence_mrr") is not None]
                        ev_hit3_vals = [s["evidence_hit_at_3"] for s in qt_samples if s.get("evidence_hit_at_3") is not None]
                        ev_recall5_vals = [s["evidence_recall_at_5"] for s in qt_samples if s.get("evidence_recall_at_5") is not None]
                        parts = []
                        if ev_mrr_vals:
                            parts.append(f"MRR={sum(ev_mrr_vals)/len(ev_mrr_vals):.3f}")
                        if ev_hit3_vals:
                            parts.append(f"Hit@3={sum(ev_hit3_vals)/len(ev_hit3_vals):.3f}")
                        if ev_recall5_vals:
                            parts.append(f"Recall@5={sum(ev_recall5_vals)/len(ev_recall5_vals):.3f}")
                        refusal_pct = f"  refusals={qt_refusals}/{len(qt_samples)}" if qt_refusals else ""
                        print(f"    {qt:<20} n={len(qt_samples):>3}  {', '.join(parts)}{refusal_pct}")
                print(f"  {'':=<86}")

            # BERTScore cumulative (compute for new samples, display cumulative)
            if self.bertscore_enabled and BERTSCORE_AVAILABLE:
                # Score only samples that don't have bertscore yet
                unscored = [s for s in ok_samples if s.get("bertscore_f1") is None]
                if unscored:
                    try:
                        _cands = [s["answer"] for s in unscored]
                        _refs = [s["ground_truth"] for s in unscored]
                        _P, _R, _F1 = bert_score_fn(
                            _cands, _refs, lang="en",
                            model_type=self.bertscore_model, verbose=False,
                        )
                        for j, s in enumerate(unscored):
                            s["bertscore_p"] = round(_P[j].item(), 4)
                            s["bertscore_r"] = round(_R[j].item(), 4)
                            s["bertscore_f1"] = round(_F1[j].item(), 4)
                    except Exception as bs_err:
                        log.debug(f"BERTScore batch failed: {bs_err}")

                # Display cumulative
                bs_scored = [s for s in ok_samples if s.get("bertscore_f1") is not None]
                if bs_scored:
                    bs_f1 = sum(s["bertscore_f1"] for s in bs_scored) / len(bs_scored)
                    bs_p = sum(s["bertscore_p"] for s in bs_scored) / len(bs_scored)
                    bs_r = sum(s["bertscore_r"] for s in bs_scored) / len(bs_scored)
                    print(f"  {'📊 BERTSCORE CUMULATIVE':=<86}")
                    print(f"  {len(bs_scored)} samples ({self.bertscore_model.split('/')[-1]})")
                    print(f"  {'Precision':<22} {bs_p:.3f}  {'█' * int(bs_p * 30)}")
                    print(f"  {'Recall':<22} {bs_r:.3f}  {'█' * int(bs_r * 30)}")
                    print(f"  {'F1':<22} {bs_f1:.3f}  {'█' * int(bs_f1 * 30)}")
                    print(f"  {'':=<86}")
            print()

        except Exception as e:
            log.warning(f"Interleaved RAGAS eval failed at step {step}: {e}")

        self._eval_cursor = len(self.ragas_samples)
        # Save checkpoint after interleaved eval so RAGAS + BERTScore scores persist
        self._save_checkpoint()

    def _compute_bertscore(self):
        """Compute BERTScore (P/R/F1) for all OK samples in batch. No LLM, deterministic."""
        if not self.bertscore_enabled:
            return
        if not BERTSCORE_AVAILABLE:
            log.warning("bert-score not installed. Run: pip install bert-score")
            return

        ok_samples = [s for s in self.ragas_samples if s["status"] == "OK" and s.get("answer")]
        if not ok_samples:
            return

        cands = [s["answer"] for s in ok_samples]
        refs = [s["ground_truth"] for s in ok_samples]

        print(f"\n{SEPARATOR}")
        print(f"  BERTSCORE — {len(ok_samples)} samples, model: {self.bertscore_model}")
        print(f"{SEPARATOR}")
        print(f"  Loading model (first run downloads ~900MB)...")

        t0 = time.time()
        P, R, F1 = bert_score_fn(
            cands, refs, lang="en",
            model_type=self.bertscore_model,
            verbose=False,
        )
        elapsed = time.time() - t0

        # Store per-sample scores
        p_list = P.tolist()
        r_list = R.tolist()
        f1_list = F1.tolist()
        for i, s in enumerate(ok_samples):
            s["bertscore_p"] = round(p_list[i], 4)
            s["bertscore_r"] = round(r_list[i], 4)
            s["bertscore_f1"] = round(f1_list[i], 4)

        # Aggregate
        avg_p = sum(p_list) / len(p_list)
        avg_r = sum(r_list) / len(r_list)
        avg_f1 = sum(f1_list) / len(f1_list)

        print(f"  Computed in {elapsed:.1f}s")
        print(f"  {'Precision':<15} {avg_p:.4f}  {'█' * int(avg_p * 30)}")
        print(f"  {'Recall':<15} {avg_r:.4f}  {'█' * int(avg_r * 30)}")
        print(f"  {'F1':<15} {avg_f1:.4f}  {'█' * int(avg_f1 * 30)}")

        # Breakdown by source
        custom = [s for s in ok_samples if s.get("source") == "custom"]
        squad = [s for s in ok_samples if s.get("source") == "squad_v2"]
        if custom and squad:
            c_f1 = sum(s["bertscore_f1"] for s in custom) / len(custom)
            s_f1 = sum(s["bertscore_f1"] for s in squad) / len(squad)
            print(f"\n  Custom ({len(custom)}):  F1={c_f1:.4f}")
            print(f"  SQuAD  ({len(squad)}):  F1={s_f1:.4f}")

        print(f"{SEPARATOR}\n")

    def _run_queries_concurrent(self, pending_pairs: list, total: int):
        """Run queries concurrently using ThreadPoolExecutor."""
        # Create per-thread sessions (requests.Session is not thread-safe)
        def _make_session() -> requests.Session:
            s = requests.Session()
            s.headers.update(self.session.headers)
            return s

        completed_count = len(self._completed_questions)

        with ThreadPoolExecutor(max_workers=self.concurrency) as executor:
            futures = {}
            for i, qa in pending_pairs:
                if _shutdown_requested:
                    break
                s = _make_session()
                future = executor.submit(self._execute_single_query, i, qa, total, s)
                futures[future] = (i, qa)

            for future in as_completed(futures):
                if _shutdown_requested:
                    break
                i, qa = futures[future]
                try:
                    sample = future.result(timeout=180)
                except Exception as e:
                    sample = {
                        "question": qa["question"], "ground_truth": qa["ground_truth"],
                        "answer": "", "contexts": [], "latency_ms": 0,
                        "doc_id": qa["doc_id"], "source": qa.get("source", "custom"),
                        "status": "ERROR",
                    }

                self.ragas_samples.append(sample)
                if sample["status"] == "OK":
                    self._completed_questions.add(qa["question"])
                self._save_checkpoint()
                completed_count += 1

                if sample["status"] == "OK":
                    self._print_live_qa(i, total, sample)
                else:
                    print(f"\n  ❌ QUERY {i}/{total}  [{sample['status']}]")
                    print(f"  ┌─ Q: {qa['question']}")
                    print(f"  └─ GT: {qa['ground_truth']}")

                if completed_count % self.report_every == 0:
                    self._maybe_report_progress(completed_count)

    # ------------------------------------------------------------------
    # Live Q/A display per query
    # ------------------------------------------------------------------

    def _print_live_qa(self, idx: int, total: int, sample: dict):
        """Print full question, answer, ground truth, and metadata for a single query."""
        source = sample.get("source", "custom")
        latency = round(sample.get("latency_ms", 0))
        confidence = sample.get("confidence")
        citations = sample.get("citations_count", 0)
        chunks = len(sample.get("contexts", []))
        model = sample.get("model_used", "?")

        # Keyword overlap heuristic
        gt_words = set(sample["ground_truth"].lower().split())
        gt_words -= {"the", "a", "an", "is", "are", "was", "were", "of", "in", "to", "and", "for", "it", "on", "at", "by", "with", "as", "that", "this", "from"}
        ans_words = set(sample["answer"].lower().split())
        overlap = len(gt_words & ans_words) / len(gt_words) if gt_words else 0

        icon = "🟢" if overlap >= 0.5 else ("🟡" if overlap >= 0.2 else "🔴")

        refusal_tag = "  ⛔ REFUSAL" if sample.get("is_refusal") else ""
        print(f"\n  {icon} QUERY {idx}/{total}  [{source}]  {latency}ms  conf={confidence}  cites={citations}  chunks={chunks}  model={model}{refusal_tag}")
        print(f"  ┌─ Q: {sample['question']}")
        print(f"  ├─ A: {sample['answer']}")
        print(f"  ├─ GT: {sample['ground_truth']}")
        print(f"  ├─ Keyword overlap: {overlap:.0%}")
        # Retrieval quality metrics
        mrr = sample.get("mrr")
        ndcg = sample.get("ndcg")
        hit3 = sample.get("hit_rate_at_3")
        recall5 = sample.get("recall_at_5")
        ev_mrr = sample.get("evidence_mrr")
        if mrr is not None:
            branch = "├─" if ev_mrr is not None else "└─"
            print(f"  {branch} Retrieval: MRR={mrr:.2f}  NDCG={ndcg:.2f}  Hit@3={hit3:.1f}  Recall@5={recall5:.2f}")
        if ev_mrr is not None:
            ev_hit3 = sample.get("evidence_hit_at_3", 0)
            ev_recall5 = sample.get("evidence_recall_at_5", 0)
            qt = sample.get("question_type", "?")
            print(f"  └─ Evidence: MRR={ev_mrr:.2f}  Hit@3={ev_hit3:.1f}  Recall@5={ev_recall5:.2f}  type={qt}")

    # ------------------------------------------------------------------
    # Progress reporting every report_every steps
    # ------------------------------------------------------------------

    def _maybe_report_progress(self, step: int):
        """Print detailed interim metrics every report_every steps."""
        if step % self.report_every != 0:
            return

        completed = [s for s in self.ragas_samples if s["status"] == "OK"]
        failed = [s for s in self.ragas_samples if s["status"] != "OK"]

        total_qa = len(BENCHMARK_QA_PAIRS) + len(self.squad_qa_pairs)

        if not completed:
            print(f"\n{'='*90}")
            print(f"  INTERIM REPORT (Step {step}/{total_qa})")
            print(f"  No successful queries yet. {len(failed)} failures.")
            print(f"{'='*90}")
            return

        # Compute interim metrics
        avg_latency = sum(s["latency_ms"] for s in completed) / len(completed)
        avg_confidence = sum(s.get("confidence") or 0 for s in completed) / len(completed)
        avg_citations = sum(s.get("citations_count", 0) for s in completed) / len(completed)
        avg_contexts = sum(len(s.get("contexts", [])) for s in completed) / len(completed)

        # Heuristic answer quality
        answer_quality_scores = []
        for s in completed:
            gt_words = set(s["ground_truth"].lower().split())
            gt_words -= {"the", "a", "an", "is", "are", "was", "were", "of", "in", "to", "and", "for", "it", "on", "at", "by", "with", "as", "that", "this", "from"}
            ans_words = set(s["answer"].lower().split())
            overlap = len(gt_words & ans_words) / len(gt_words) if gt_words else 0
            answer_quality_scores.append(overlap)
        avg_keyword_overlap = sum(answer_quality_scores) / len(answer_quality_scores)

        # Split by source
        by_source: Dict[str, List[dict]] = {}
        by_source_scores: Dict[str, List[float]] = {}
        for s, score in zip(completed, answer_quality_scores):
            src = s.get("source", "custom")
            by_source.setdefault(src, []).append(s)
            by_source_scores.setdefault(src, []).append(score)

        # Group by domain
        domain_stats: Dict[str, List[float]] = {}
        for s, score in zip(completed, answer_quality_scores):
            domain = s.get("doc_id", "unknown")
            domain_stats.setdefault(domain, []).append(score)

        print(f"\n{'='*90}")
        print(f"  📊 INTERIM REPORT — Step {step}/{total_qa}")
        print(f"{'='*90}")
        refusals = [s for s in completed if s.get("is_refusal")]
        refusal_str = f"  Refusals: {len(refusals)}/{len(completed)} ({len(refusals)/len(completed)*100:.1f}%)" if refusals else ""
        print(f"  Queries:  {len(completed)} OK / {len(failed)} FAIL / {step} total")
        if refusal_str:
            print(refusal_str)
        print(f"  Latency:  avg={avg_latency:.0f}ms")
        print(f"  Quality:  confidence={avg_confidence:.3f}  citations={avg_citations:.1f}/q  contexts={avg_contexts:.1f}/q")
        print(f"  Keyword overlap (heuristic): {avg_keyword_overlap:.1%}")
        print()

        # Per-source breakdown
        print(f"  {'Source':<12} {'Count':>6} {'Refusals':>9} {'Avg Latency':>12} {'Keyword Ovlp':>13} {'Avg Conf':>9} {'Avg Cites':>10}")
        print(f"  {'-'*12} {'-'*6} {'-'*9} {'-'*12} {'-'*13} {'-'*9} {'-'*10}")
        for src in sorted(by_source.keys()):
            src_samples = by_source[src]
            src_scores = by_source_scores[src]
            src_refusals = sum(1 for s in src_samples if s.get("is_refusal"))
            src_lat = sum(s["latency_ms"] for s in src_samples) / len(src_samples)
            src_ovlp = sum(src_scores) / len(src_scores)
            src_conf = sum(s.get("confidence") or 0 for s in src_samples) / len(src_samples)
            src_cite = sum(s.get("citations_count", 0) for s in src_samples) / len(src_samples)
            ref_str = f"{src_refusals}/{len(src_samples)}" if src_refusals else "0"
            print(f"  {src:<12} {len(src_samples):>6} {ref_str:>9} {src_lat:>11.0f}ms {src_ovlp:>12.1%} {src_conf:>9.3f} {src_cite:>10.1f}")
        print()

        # Per-domain breakdown (top 10)
        sorted_domains = sorted(domain_stats.items(), key=lambda x: -len(x[1]))
        print(f"  Per-domain keyword overlap (top 10):")
        for domain, scores in sorted_domains[:10]:
            avg = sum(scores) / len(scores)
            bar = "█" * int(avg * 20)
            print(f"    {domain:30s}  {avg:.1%}  {bar}  (n={len(scores)})")

        # Show last report_every Q/A pairs as a quick-scan table
        recent = completed[-self.report_every:]
        print(f"\n  Last {len(recent)} answers (quick scan):")
        print(f"  {'#':>4} {'Src':>7} {'Ovlp':>5} {'ms':>6}  {'Question':40s}  {'Answer (first 60 chars)'}")
        print(f"  {'-'*4} {'-'*7} {'-'*5} {'-'*6}  {'-'*40}  {'-'*40}")
        recent_with_scores = list(zip(recent, answer_quality_scores[-len(recent):]))
        for s, score in recent_with_scores:
            icon = "🟢" if score >= 0.5 else ("🟡" if score >= 0.2 else "🔴")
            src = s.get("source", "custom")[:7]
            lat = round(s.get("latency_ms", 0))
            q = s["question"][:40]
            a = s["answer"][:60].replace("\n", " ")
            ref = " ⛔" if s.get("is_refusal") else ""
            print(f"  {icon} {src:>7} {score:>4.0%} {lat:>5}  {q:40s}  {a}{ref}")

        print(f"{'='*90}\n")

    # ------------------------------------------------------------------
    # Step 3: Run RAGAS evaluation
    # ------------------------------------------------------------------

    def run_ragas_evaluation(self) -> Dict[str, float]:
        """Run RAGAS metrics on collected samples.

        Uses old-style ragas.metrics imports (Faithfulness, LLMContextPrecisionWithReference,
        LLMContextRecall, FactualCorrectness) which are compatible with evaluate().
        AnswerRelevancy is excluded — requires embeddings arg that causes compatibility issues.
        """
        print(f"\n{SEPARATOR}\n  STEP 3: RAGAS EVALUATION\n{SEPARATOR}")

        # If interleaved eval already covered all samples, just aggregate
        if self._interleaved_eval_dfs:
            import pandas as pd
            df = pd.concat(self._interleaved_eval_dfs, ignore_index=True)
            ragas_metric_cols = [
                c for c in df.columns
                if c not in ("user_input", "response", "retrieved_contexts", "reference")
            ]
            scores = {}
            for col in ragas_metric_cols:
                vals = df[col].dropna()
                if len(vals) > 0:
                    scores[col] = round(float(vals.mean()), 4)

            total_cells = len(df) * len(ragas_metric_cols)
            nan_cells = sum(df[col].isna().sum() for col in ragas_metric_cols)
            eval_coverage = round((1 - nan_cells / total_cells) * 100, 1) if total_cells else 0

            self._ragas_per_sample_df = df
            self._ragas_metric_cols = ragas_metric_cols

            evaluator_label = "llama-3.3-70b (Groq)" if self.evaluator == "groq" else "gpt-4o-mini (OpenAI)"
            nan_detail = {col: int(df[col].isna().sum()) for col in ragas_metric_cols if df[col].isna().sum() > 0}
            self.proof("RAGAS.Coverage", "INFO",
                       f"Evaluation coverage: {eval_coverage}% ({total_cells - nan_cells}/{total_cells} metric values computed) "
                       f"| evaluator={evaluator_label} | samples={len(df)}",
                       nan_detail if nan_detail else None)
            self.proof("RAGAS.Results", "PASS",
                       f"RAGAS evaluation complete (interleaved) — {len(scores)} metrics "
                       f"| evaluator={evaluator_label}",
                       scores)
            return scores

        if not RAGAS_AVAILABLE:
            self.proof("RAGAS.Check", "WARN",
                       "RAGAS not installed — running heuristic evaluation only")
            return self._heuristic_evaluation()

        if self.evaluator == "groq":
            if not GROQ_AVAILABLE:
                self.proof("RAGAS.Check", "WARN",
                           "langchain-groq not installed — running heuristic evaluation only")
                return self._heuristic_evaluation()
            groq_key = os.getenv("GROQ_API_KEY")
            if not groq_key:
                self.proof("RAGAS.Check", "WARN",
                           "GROQ_API_KEY not set — running heuristic evaluation only")
                return self._heuristic_evaluation()
        else:
            if not LANGCHAIN_AVAILABLE:
                self.proof("RAGAS.Check", "WARN",
                           "langchain-openai not installed — running heuristic evaluation only")
                return self._heuristic_evaluation()
            openai_key = os.getenv("OPENAI_API_KEY")
            if not openai_key:
                self.proof("RAGAS.Check", "WARN",
                           "OPENAI_API_KEY not set — running heuristic evaluation only")
                return self._heuristic_evaluation()

        # Build RAGAS dataset from successful samples
        ok_samples = [s for s in self.ragas_samples if s["status"] == "OK" and s["answer"]]
        if not ok_samples:
            self.proof("RAGAS.Dataset", "FAIL", "No successful samples to evaluate")
            return {}

        self.proof("RAGAS.Dataset", "INFO", f"Building RAGAS dataset from {len(ok_samples)} samples")

        try:
            ragas_dataset_samples = []
            for s in ok_samples:
                contexts = s["contexts"] if s["contexts"] else ["No context retrieved"]
                sample = SingleTurnSample(
                    user_input=s["question"],
                    response=s["answer"],
                    retrieved_contexts=contexts,
                    reference=s["ground_truth"],
                )
                ragas_dataset_samples.append(sample)

            dataset = EvaluationDataset(samples=ragas_dataset_samples)

            # Configure RAGAS evaluator LLM
            if self.evaluator == "groq":
                evaluator_model = "llama-3.3-70b-versatile"
                evaluator_llm = ChatGroq(
                    model=evaluator_model,
                    api_key=os.getenv("GROQ_API_KEY"),
                    request_timeout=60,
                    max_retries=5,
                )
            else:
                evaluator_model = "gpt-4o-mini"
                evaluator_llm = ChatOpenAI(
                    model=evaluator_model,
                    api_key=openai_key,
                    request_timeout=60,
                    max_retries=5,
                )

            metrics = self._get_ragas_metrics(evaluator_llm)

            # Evaluate in batches to avoid exhausting GPT-4o-mini rate limits
            # (200K TPM / 500 RPM). Each sample generates ~8-12 LLM calls (4 metrics).
            # batch_size=5 → ~40-60 calls/batch, safe for rate limits.
            num_batches = (len(ok_samples) + self.eval_batch_size - 1) // self.eval_batch_size

            self.proof("RAGAS.Running", "INFO",
                       f"Evaluating {len(ok_samples)} samples in {num_batches} batches "
                       f"(batch_size={self.eval_batch_size}, 4 RAGAS metrics, {evaluator_model} evaluator)")

            # Hard timeout: scale with sample count (3 min per 10 samples, min 5 min)
            timeout_s = max(300, (len(ok_samples) // 10) * 180)

            def _ragas_timeout_handler(signum, frame):
                raise TimeoutError(f"RAGAS evaluation timed out after {timeout_s}s")

            old_handler = signal.signal(signal.SIGALRM, _ragas_timeout_handler)
            signal.alarm(timeout_s)

            all_batch_dfs = []
            consecutive_failures = 0
            try:
                for batch_idx in range(num_batches):
                    if _shutdown_requested:
                        log.warning("Shutdown requested, stopping RAGAS evaluation")
                        break

                    start = batch_idx * self.eval_batch_size
                    end = min(start + self.eval_batch_size, len(ragas_dataset_samples))
                    batch_samples = ragas_dataset_samples[start:end]
                    batch_dataset = EvaluationDataset(samples=batch_samples)

                    log.info(f"  RAGAS batch {batch_idx + 1}/{num_batches} "
                             f"(samples {start + 1}-{end}/{len(ok_samples)})")

                    # Per-batch retry with exponential backoff (3 attempts)
                    batch_success = False
                    for retry in range(3):
                        try:
                            batch_result = evaluate(dataset=batch_dataset, metrics=metrics)
                            batch_df = batch_result.to_pandas()
                            all_batch_dfs.append(batch_df)
                            batch_success = True
                            consecutive_failures = 0
                            break
                        except Exception as batch_err:
                            if retry < 2:
                                wait = (2 ** (retry + 1)) + random.uniform(0, 2)
                                log.warning(f"  Batch {batch_idx+1} attempt {retry+1} failed: "
                                            f"{type(batch_err).__name__}. Retrying in {wait:.0f}s...")
                                time.sleep(wait)
                            else:
                                log.warning(f"  Batch {batch_idx+1} failed after 3 attempts: {batch_err}")
                                consecutive_failures += 1

                    # Print per-sample scores for this batch
                    if batch_success and all_batch_dfs:
                        import pandas as pd
                        batch_df = all_batch_dfs[-1]
                        score_cols = [c for c in batch_df.columns
                                      if c not in ("user_input", "response", "retrieved_contexts", "reference")]
                        for row_idx in range(len(batch_df)):
                            sample_num = start + row_idx + 1
                            row = batch_df.iloc[row_idx]
                            q = str(row.get("user_input", ""))[:60]
                            parts = []
                            for col in score_cols:
                                val = row[col]
                                if pd.notna(val):
                                    parts.append(f"{col}={val:.2f}")
                                else:
                                    parts.append(f"{col}=NaN")
                            print(f"    eval #{sample_num}: {', '.join(parts)}  — {q}")

                    # Log cumulative scores every 10 batches (report_every samples)
                    batches_per_report = max(1, self.report_every // self.eval_batch_size)
                    if batch_success and all_batch_dfs and (batch_idx + 1) % batches_per_report == 0:
                        cum_df = pd.concat(all_batch_dfs, ignore_index=True)
                        cum_cols = [c for c in cum_df.columns
                                    if c not in ("user_input", "response", "retrieved_contexts", "reference")]
                        evaluated = len(cum_df)
                        print(f"\n  {'='*80}")
                        print(f"  📊 RAGAS CUMULATIVE — {evaluated} samples evaluated")
                        print(f"  {'='*80}")
                        for col in cum_cols:
                            vals = cum_df[col].dropna()
                            if len(vals) > 0:
                                mean_val = vals.mean()
                                min_val = vals.min()
                                max_val = vals.max()
                                nan_count = cum_df[col].isna().sum()
                                bar = "█" * int(mean_val * 20)
                                print(f"    {col:45s}  {mean_val:.4f}  {bar}  (min={min_val:.2f} max={max_val:.2f} NaN={nan_count})")
                        print(f"  {'='*80}\n")

                    # Adaptive pause between batches: back off on failures
                    if batch_idx < num_batches - 1:
                        if consecutive_failures > 0:
                            pause = min(5.0 * (2 ** consecutive_failures) + random.uniform(0, 3), 60)
                            log.info(f"  Rate limit backoff: {pause:.0f}s (consecutive failures: {consecutive_failures})")
                        else:
                            pause = 3.0 + random.uniform(0, 1)  # jitter to avoid thundering herd
                        time.sleep(pause)
            finally:
                signal.alarm(0)
                signal.signal(signal.SIGALRM, old_handler)

            if not all_batch_dfs:
                self.proof("RAGAS.Error", "FAIL", "All RAGAS batches failed")
                return self._heuristic_evaluation()

            # Merge all batch DataFrames
            import pandas as pd
            df = pd.concat(all_batch_dfs, ignore_index=True)

            scores = {}
            ragas_metric_cols = [
                c for c in df.columns
                if c not in ("user_input", "response", "retrieved_contexts", "reference")
            ]
            for col in ragas_metric_cols:
                vals = df[col].dropna()
                if len(vals) > 0:
                    scores[col] = round(float(vals.mean()), 4)

            # Report NaN coverage
            total_cells = len(df) * len(ragas_metric_cols)
            nan_cells = sum(df[col].isna().sum() for col in ragas_metric_cols)
            eval_coverage = round((1 - nan_cells / total_cells) * 100, 1) if total_cells else 0
            evaluator_label = "llama-3.3-70b (Groq)" if self.evaluator == "groq" else "gpt-4o-mini (OpenAI)"
            nan_detail = {col: int(df[col].isna().sum()) for col in ragas_metric_cols if df[col].isna().sum() > 0}
            self.proof("RAGAS.Coverage", "INFO",
                       f"Evaluation coverage: {eval_coverage}% ({total_cells - nan_cells}/{total_cells} metric values computed) "
                       f"| evaluator={evaluator_label} | samples={len(df)}",
                       nan_detail if nan_detail else None)

            # Also store per-sample scores for per-domain breakdown
            self._ragas_per_sample_df = df
            self._ragas_metric_cols = ragas_metric_cols

            self.proof("RAGAS.Results", "PASS",
                       f"RAGAS evaluation complete — {len(scores)} metrics "
                       f"| evaluator={evaluator_label}",
                       scores)

            return scores

        except Exception as e:
            self.proof("RAGAS.Error", "FAIL", f"RAGAS evaluation failed: {e}", {
                "error": str(e),
                "type": type(e).__name__,
            })
            log.exception("RAGAS evaluation error")
            return self._heuristic_evaluation()

    def _heuristic_evaluation(self) -> Dict[str, float]:
        """Fallback heuristic evaluation when RAGAS is not available."""
        ok_samples = [s for s in self.ragas_samples if s["status"] == "OK" and s["answer"]]
        if not ok_samples:
            return {}

        scores: Dict[str, List[float]] = {
            "keyword_overlap": [],
            "context_coverage": [],
            "answer_length_ratio": [],
            "citation_rate": [],
            "confidence_avg": [],
        }

        for s in ok_samples:
            # Keyword overlap (proxy for factual correctness)
            gt_words = set(s["ground_truth"].lower().split())
            stopwords = {"the", "a", "an", "is", "are", "was", "were", "of", "in", "to", "and", "for", "it", "on", "at", "by", "with", "as", "that", "this", "from", "or", "its", "has", "had"}
            gt_words -= stopwords
            ans_words = set(s["answer"].lower().split())
            overlap = len(gt_words & ans_words) / len(gt_words) if gt_words else 0
            scores["keyword_overlap"].append(overlap)

            # Context coverage (how many contexts mention ground truth keywords)
            contexts = s.get("contexts", [])
            if contexts and gt_words:
                ctx_text = " ".join(contexts).lower()
                ctx_words = set(ctx_text.split())
                ctx_overlap = len(gt_words & ctx_words) / len(gt_words)
                scores["context_coverage"].append(ctx_overlap)
            else:
                scores["context_coverage"].append(0.0)

            # Answer length ratio (answer should be substantive vs ground truth)
            if s["ground_truth"]:
                ratio = min(len(s["answer"]) / max(len(s["ground_truth"]), 1), 3.0) / 3.0
                scores["answer_length_ratio"].append(ratio)
            else:
                scores["answer_length_ratio"].append(0.0)

            # Citation rate
            scores["citation_rate"].append(1.0 if s.get("citations_count", 0) > 0 else 0.0)

            # Confidence
            scores["confidence_avg"].append(s.get("confidence") or 0.0)

        result = {}
        for metric, vals in scores.items():
            result[metric] = round(sum(vals) / len(vals), 4) if vals else 0.0

        # Composite score
        result["composite_quality"] = round(
            0.35 * result["keyword_overlap"] +
            0.25 * result["context_coverage"] +
            0.15 * result["citation_rate"] +
            0.15 * result["confidence_avg"] +
            0.10 * result["answer_length_ratio"],
            4,
        )

        self.proof("Heuristic.Results", "PASS",
                   "Heuristic evaluation complete (RAGAS unavailable)",
                   result)

        return result

    @staticmethod
    def _get_ragas_version() -> str:
        """Get installed RAGAS version."""
        try:
            import ragas
            return ragas.__version__
        except Exception:
            return "unknown"

    def _append_to_benchmark_md(self, ragas_scores: Dict[str, float], ok_total: int,
                                 total_qa: int, elapsed_s: float, timestamp: str,
                                 nan_rate_str: str = "N/A"):
        """Auto-append RAGAS results to RAG_BENCHMARK.md for historical tracking."""
        md_path = Path(__file__).parent.parent.parent / "RAG_BENCHMARK.md"
        if not md_path.exists():
            log.warning(f"RAG_BENCHMARK.md not found at {md_path}")
            return

        # Normalize metric names for display
        metric_display = {
            "faithfulness": "Faithfulness",
            "llm_context_precision_with_reference": "Context Precision",
            "context_recall": "Context Recall",
            "factual_correctness(mode=f1)": "Factual Correctness (F1)",
        }

        date_str = f"{timestamp[:4]}-{timestamp[4:6]}-{timestamp[6:8]}"
        ragas_ver = self._get_ragas_version()
        custom_ct = len([s for s in self.ragas_samples if s.get("source") == "custom" and s["status"] == "OK"])
        squad_ct = len([s for s in self.ragas_samples if s.get("source") == "squad_v2" and s["status"] == "OK"])

        lines = [
            f"\n### RAGAS Run: {date_str} ({self.env})\n",
            f"| Parameter | Value |",
            f"|-----------|-------|",
            f"| Samples | {ok_total}/{total_qa} ({custom_ct} custom, {squad_ct} SQuAD) |",
            f"| RAGAS Version | {ragas_ver} |",
            f"| Evaluator LLM | {'llama-3.3-70b-versatile (Groq)' if self.evaluator == 'groq' else 'gpt-4o-mini (OpenAI)'} |",
            f"| Reranker | jinaai/jina-reranker-v2-base-multilingual |",
            f"| Duration | {elapsed_s:.0f}s |",
            f"| Eval NaN Rate | {nan_rate_str} |",
            f"",
            f"| Metric | Score |",
            f"|--------|-------|",
        ]
        for key, val in ragas_scores.items():
            display = metric_display.get(key, key)
            lines.append(f"| {display} | {val:.1%} |")

        # Add retrieval metrics if available
        ok_for_ret = [s for s in self.ragas_samples if s["status"] == "OK"]
        ret_keys = ["mrr", "ndcg", "hit_rate_at_1", "hit_rate_at_3",
                     "hit_rate_at_5", "hit_rate_at_10",
                     "recall_at_1", "recall_at_3", "recall_at_5", "recall_at_10"]
        ret_display = {
            "mrr": "MRR", "ndcg": "NDCG",
            "hit_rate_at_1": "Hit Rate@1", "hit_rate_at_3": "Hit Rate@3",
            "hit_rate_at_5": "Hit Rate@5", "hit_rate_at_10": "Hit Rate@10",
            "recall_at_1": "Recall@1", "recall_at_3": "Recall@3",
            "recall_at_5": "Recall@5", "recall_at_10": "Recall@10",
        }
        ret_agg = {}
        for key in ret_keys:
            vals = [s[key] for s in ok_for_ret if s.get(key) is not None]
            if vals:
                ret_agg[key] = sum(vals) / len(vals)
        if ret_agg:
            lines.append(f"| **Retrieval Metric** | **Score** |")
            lines.append(f"|----------------------|-----------|")
            for key in ret_keys:
                if key in ret_agg:
                    lines.append(f"| {ret_display[key]} | {ret_agg[key]:.1%} |")
            lines.append(f"")

        # BERTScore if available
        bs_vals = [s["bertscore_f1"] for s in ok_for_ret if s.get("bertscore_f1") is not None]
        if bs_vals:
            bs_f1 = sum(bs_vals) / len(bs_vals)
            bs_p = sum(s["bertscore_p"] for s in ok_for_ret if s.get("bertscore_p") is not None) / len(bs_vals)
            bs_r = sum(s["bertscore_r"] for s in ok_for_ret if s.get("bertscore_r") is not None) / len(bs_vals)
            lines.append(f"| **BERTScore** | **Score** |")
            lines.append(f"|---------------|-----------|")
            lines.append(f"| Precision | {bs_p:.1%} |")
            lines.append(f"| Recall | {bs_r:.1%} |")
            lines.append(f"| F1 | {bs_f1:.1%} |")
            lines.append(f"| Model | {self.bertscore_model} |")
            lines.append(f"")

        lines.append(f"Reports: `ragas_benchmark_{self.env}_{timestamp}.json/html`")
        lines.append(f"")

        entry = "\n".join(lines)

        try:
            content = md_path.read_text()
            # Insert before "## Report Files" section, or append at end
            marker = "## Report Files"
            if marker in content:
                content = content.replace(marker, entry + "\n---\n\n" + marker)
            else:
                content += "\n" + entry
            md_path.write_text(content)
            log.info(f"Appended RAGAS results to {md_path}")
        except Exception as e:
            log.warning(f"Failed to append to RAG_BENCHMARK.md: {e}")

    # ------------------------------------------------------------------
    # Step 4: Final report
    # ------------------------------------------------------------------

    def generate_report(self, ragas_scores: Dict[str, float], elapsed_s: float):
        """Generate HTML and JSON reports with source breakdown."""
        print(f"\n{SEPARATOR}\n  STEP 4: GENERATING REPORTS\n{SEPARATOR}")

        # Print run metadata so results are never ambiguous
        ok_count = len([s for s in self.ragas_samples if s["status"] == "OK"])
        custom_count = len([s for s in self.ragas_samples if s.get("source") == "custom" and s["status"] == "OK"])
        squad_count = len([s for s in self.ragas_samples if s.get("source") == "squad_v2" and s["status"] == "OK"])
        multihop_count = len([s for s in self.ragas_samples if s.get("source") == "multihop" and s["status"] == "OK"])
        evaluator_model = "llama-3.3-70b-versatile (Groq)" if self.evaluator == "groq" else "gpt-4o-mini (OpenAI)"
        ragas_ver = self._get_ragas_version()
        # Extract RAG config details
        rag_cfg = self._system_config.get("rag_config", {})
        tier = self._system_config.get("tier", "unknown")

        print(f"\n  {'─' * 60}")
        print(f"  RUN METADATA")
        print(f"  {'─' * 60}")
        print(f"  Environment:    {self.env}")
        print(f"  Date:           {datetime.now().strftime('%Y-%m-%d %H:%M')}")
        refusal_count = len([s for s in self.ragas_samples if s["status"] == "OK" and s.get("is_refusal")])
        samples_detail = f"{custom_count} custom, {squad_count} SQuAD"
        if multihop_count:
            samples_detail += f", {multihop_count} MultiHop"
        print(f"  Samples:        {ok_count} OK ({samples_detail})")
        if refusal_count:
            print(f"  Refusals:       {refusal_count}/{ok_count} ({refusal_count/ok_count*100:.1f}%)")
        dataset_detail = f"{len(BENCHMARK_DOCUMENTS)} built-in docs + {len(self.squad_qa_pairs)} SQuAD pairs"
        if self.multihop_qa_pairs:
            dataset_detail += f" + {len(self.multihop_qa_pairs)} MultiHop pairs ({len(self.multihop_doc_map)} articles)"
        print(f"  Dataset:        {dataset_detail}")
        print(f"  Tier:           {tier}")
        print(f"  {'─' * 60}")
        print(f"  EVALUATION")
        print(f"  Evaluator:      {evaluator_model}")
        print(f"  RAGAS version:  {ragas_ver}")
        print(f"  Duration:       {elapsed_s:.0f}s")
        print(f"  {'─' * 60}")
        print(f"  RAG PIPELINE CONFIG")
        print(f"  LLM:            {rag_cfg.get('default_model', 'N/A')}")
        print(f"  Strategy:       {rag_cfg.get('default_strategy', 'N/A')}")
        print(f"  Reranker:       {'ON' if rag_cfg.get('rerank_enabled') else 'OFF'} (jinaai/jina-reranker-v2-base-multilingual)")
        print(f"  Top-K:          {rag_cfg.get('default_top_k', 'N/A')}")
        print(f"  Dynamic K:      {'ON' if rag_cfg.get('dynamic_k_enabled') else 'OFF'} (min={rag_cfg.get('min_k', '?')}, max={rag_cfg.get('max_k', '?')})")
        print(f"  Query Expansion: {'ON' if rag_cfg.get('query_expansion_enabled') else 'OFF'}")
        print(f"  Spell Correct:  {'ON' if rag_cfg.get('spell_correction_enabled', True) else 'OFF'}")
        print(f"  Guardrails:     hallucination={'ON' if rag_cfg.get('hallucination_check_enabled') else 'OFF'}, relevance={'ON' if rag_cfg.get('relevance_check_enabled') else 'OFF'}")
        print(f"  Max Context:    {rag_cfg.get('max_context_tokens', 'N/A')} tokens")
        # Feature flags (from direct settings import)
        flags = self._system_config.get("feature_flags", {})
        if flags:
            print(f"  {'─' * 60}")
            print(f"  FEATURE FLAGS")
            print(f"  {'─' * 60}")
            for k, v in sorted(flags.items()):
                status = "ON" if v else "OFF"
                print(f"    {k:44s} {status}")

        # Models (actual runtime values)
        models = self._system_config.get("models", {})
        if models:
            print(f"  {'─' * 60}")
            print(f"  MODELS (actual runtime)")
            print(f"  {'─' * 60}")
            for k, v in models.items():
                print(f"    {k:44s} {v}")

        # Pipeline settings
        pipeline = self._system_config.get("pipeline_settings", {})
        if pipeline:
            print(f"  {'─' * 60}")
            print(f"  PIPELINE SETTINGS")
            print(f"  {'─' * 60}")
            for k, v in pipeline.items():
                print(f"    {k:44s} {v}")

        # Qdrant state
        qdrant = self._system_config.get("qdrant_state", {})
        if qdrant:
            print(f"  {'─' * 60}")
            print(f"  QDRANT STATE")
            print(f"  {'─' * 60}")
            print(f"    points_count:                {qdrant.get('points_count')}")
            print(f"    indexed_vectors_count:       {qdrant.get('indexed_vectors_count')}")
            print(f"    vector_size:                 {qdrant.get('vector_size')}")
            print(f"    status:                      {qdrant.get('status')}")

        pg_count = self._system_config.get("postgres_doc_count")
        if pg_count is not None:
            print(f"    postgres_doc_count:           {pg_count}")

        print(f"  {'─' * 60}\n")

        total_qa = len(BENCHMARK_QA_PAIRS) + len(self.squad_qa_pairs)

        # Source-level breakdown
        source_breakdown: Dict[str, Dict] = {}
        # Determine source names from actual samples (covers golden_ prefixed sources too)
        all_sources = set(s.get("source", "unknown") for s in self.ragas_samples)
        if not self.golden:
            all_sources = {"custom", "squad_v2", "multihop"} & all_sources  # standard mode
        for source_name in sorted(all_sources):
            source_samples = [s for s in self.ragas_samples if s.get("source") == source_name]
            ok = [s for s in source_samples if s["status"] == "OK"]
            if ok:
                src_refusals = len([s for s in ok if s.get("is_refusal")])
                src_fallbacks = len([s for s in ok if s.get("question_fallback")])
                entry = {
                    "total": len(source_samples),
                    "success": len(ok),
                    "refusals": src_refusals,
                    "refusal_rate": round(src_refusals / len(ok) * 100, 1) if ok else 0,
                    "question_fallbacks": src_fallbacks,
                    "question_fallback_rate": round(src_fallbacks / len(ok) * 100, 1) if ok else 0,
                    "avg_latency_ms": round(sum(s["latency_ms"] for s in ok) / len(ok), 0),
                    "avg_confidence": round(sum(s.get("confidence") or 0 for s in ok) / len(ok), 3),
                    "avg_citations": round(sum(s.get("citations_count", 0) for s in ok) / len(ok), 1),
                }
                # Add evidence-based metrics for multihop sources
                if "multihop" in source_name:
                    evidence_keys = [
                        "evidence_mrr", "evidence_hit_at_1", "evidence_hit_at_3",
                        "evidence_hit_at_5", "evidence_hit_at_10",
                        "evidence_recall_at_3", "evidence_recall_at_5", "evidence_recall_at_10",
                    ]
                    for ek in evidence_keys:
                        vals = [s[ek] for s in ok if s.get(ek) is not None]
                        if vals:
                            entry[ek] = round(sum(vals) / len(vals), 4)
                    # Per question_type breakdown
                    type_breakdown = {}
                    for qt in ("comparison", "inference_query", "temporal", "null_query"):
                        qt_samples = [s for s in ok if s.get("question_type") == qt]
                        if qt_samples:
                            qt_refusals = len([s for s in qt_samples if s.get("is_refusal")])
                            qt_entry = {"count": len(qt_samples), "refusals": qt_refusals}
                            for ek in evidence_keys:
                                vals = [s[ek] for s in qt_samples if s.get(ek) is not None]
                                if vals:
                                    qt_entry[ek] = round(sum(vals) / len(vals), 4)
                            type_breakdown[qt] = qt_entry
                    if type_breakdown:
                        entry["by_question_type"] = type_breakdown
                source_breakdown[source_name] = entry

        if source_breakdown:
            self.proof("Source.Breakdown", "INFO",
                       f"Custom: {source_breakdown.get('custom', {}).get('total', 0)} queries, "
                       f"SQuAD: {source_breakdown.get('squad_v2', {}).get('total', 0)} queries",
                       source_breakdown)

        # Per-domain breakdown
        domain_results: Dict[str, List[Dict]] = {}
        for s in self.ragas_samples:
            domain = s.get("doc_id", "unknown")
            domain_results.setdefault(domain, []).append(s)

        # Build per-domain RAGAS score lookup from stored DataFrame
        # RAGAS column names may have suffixes like "factual_correctness(mode=f1)"
        per_domain_ragas: Dict[str, Dict[str, float]] = {}
        if hasattr(self, "_ragas_per_sample_df") and self._ragas_per_sample_df is not None:
            df = self._ragas_per_sample_df
            # Map each row to its domain via question → sample lookup
            ok_samples = [s for s in self.ragas_samples if s["status"] == "OK" and s["answer"]]
            if len(ok_samples) == len(df):
                for idx, s in enumerate(ok_samples):
                    domain = s.get("doc_id", "unknown")
                    per_domain_ragas.setdefault(domain, {})
                    for col in self._ragas_metric_cols:
                        val = df.iloc[idx][col]
                        if val is not None and not (isinstance(val, float) and val != val):  # not NaN
                            per_domain_ragas[domain].setdefault(col, []).append(float(val))

        domain_summary = {}
        for domain, samples in domain_results.items():
            ok = [s for s in samples if s["status"] == "OK"]
            if ok:
                avg_lat = sum(s["latency_ms"] for s in ok) / len(ok)
                avg_conf = sum(s.get("confidence") or 0 for s in ok) / len(ok)
                avg_cit = sum(s.get("citations_count", 0) for s in ok) / len(ok)
                domain_entry = {
                    "total": len(samples),
                    "success": len(ok),
                    "avg_latency_ms": round(avg_lat, 0),
                    "avg_confidence": round(avg_conf, 3),
                    "avg_citations": round(avg_cit, 1),
                }
                # Add per-domain RAGAS scores
                if domain in per_domain_ragas:
                    for col, vals in per_domain_ragas[domain].items():
                        if vals:
                            domain_entry[col] = round(sum(vals) / len(vals), 4)
                domain_summary[domain] = domain_entry

        # Final proof entry with all scores
        ok_total = len([s for s in self.ragas_samples if s["status"] == "OK"])
        fail_total = len([s for s in self.ragas_samples if s["status"] != "OK"])

        self.proof("Final.Summary", "PASS",
                   f"Benchmark complete: {ok_total}/{total_qa} successful, {elapsed_s:.1f}s",
                   {
                       "ragas_scores": ragas_scores,
                       "source_breakdown": source_breakdown,
                       "domain_breakdown": domain_summary,
                       "total_queries": total_qa,
                       "successful": ok_total,
                       "failed": fail_total,
                       "total_time_s": round(elapsed_s, 1),
                   })

        # Save JSON results
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        # Aggregate retrieval metrics
        ok_for_ret = [s for s in self.ragas_samples if s["status"] == "OK"]
        ret_metric_keys = ["mrr", "ndcg", "hit_rate_at_1", "hit_rate_at_3",
                           "hit_rate_at_5", "hit_rate_at_10",
                           "recall_at_1", "recall_at_3", "recall_at_5", "recall_at_10"]
        retrieval_agg = {}
        for key in ret_metric_keys:
            vals = [s[key] for s in ok_for_ret if s.get(key) is not None]
            if vals:
                retrieval_agg[key] = round(sum(vals) / len(vals), 4)

        # Aggregate question-fallback stats
        fallback_samples = [s for s in ok_for_ret if s.get("question_fallback")]
        non_fallback_samples = [s for s in ok_for_ret if not s.get("question_fallback")]
        fb_mrr_vals = [s["mrr"] for s in fallback_samples if s.get("mrr") is not None]
        nfb_mrr_vals = [s["mrr"] for s in non_fallback_samples if s.get("mrr") is not None]
        question_fallback_stats = {
            "total_samples": len(ok_for_ret),
            "fallback_count": len(fallback_samples),
            "fallback_rate": round(len(fallback_samples) / len(ok_for_ret) * 100, 1) if ok_for_ret else 0,
            "fallback_mrr": round(sum(fb_mrr_vals) / len(fb_mrr_vals), 4) if fb_mrr_vals else None,
            "non_fallback_mrr": round(sum(nfb_mrr_vals) / len(nfb_mrr_vals), 4) if nfb_mrr_vals else None,
        }

        # Aggregate evidence-based metrics (multihop only)
        evidence_metric_keys = [
            "evidence_mrr", "evidence_hit_at_1", "evidence_hit_at_3",
            "evidence_hit_at_5", "evidence_hit_at_10",
            "evidence_recall_at_3", "evidence_recall_at_5", "evidence_recall_at_10",
        ]
        evidence_agg = {}
        multihop_ok = [s for s in ok_for_ret if s.get("source") == "multihop"]
        for key in evidence_metric_keys:
            vals = [s[key] for s in multihop_ok if s.get(key) is not None]
            if vals:
                evidence_agg[key] = round(sum(vals) / len(vals), 4)

        # Compute NaN rate for metadata
        if hasattr(self, "_ragas_per_sample_df") and self._ragas_per_sample_df is not None:
            _rdf = self._ragas_per_sample_df
            _rcols = [c for c in _rdf.columns if c not in ("user_input", "response", "retrieved_contexts", "reference")]
            _rtotal = len(_rdf) * len(_rcols)
            _rnans = sum(_rdf[c].isna().sum() for c in _rcols)
            nan_rate_str = f"{_rnans}/{_rtotal} ({_rnans/_rtotal*100:.0f}%)" if _rtotal else "N/A"
        else:
            nan_rate_str = "N/A"

        # Aggregate BERTScore if available
        bertscore_agg = {}
        bs_vals = [s["bertscore_f1"] for s in ok_for_ret if s.get("bertscore_f1") is not None]
        if bs_vals:
            bertscore_agg = {
                "precision": round(sum(s["bertscore_p"] for s in ok_for_ret if s.get("bertscore_p") is not None) / len(bs_vals), 4),
                "recall": round(sum(s["bertscore_r"] for s in ok_for_ret if s.get("bertscore_r") is not None) / len(bs_vals), 4),
                "f1": round(sum(bs_vals) / len(bs_vals), 4),
                "model": self.bertscore_model,
                "samples": len(bs_vals),
            }

        json_path = f"ragas_benchmark_{self.env}_{timestamp}.json"
        with open(json_path, "w") as f:
            json.dump({
                "ragas_scores": ragas_scores,
                "retrieval_scores": retrieval_agg,
                "question_fallback_stats": question_fallback_stats,
                "evidence_scores": evidence_agg if evidence_agg else None,
                "bertscore": bertscore_agg if bertscore_agg else None,
                "source_breakdown": source_breakdown,
                "domain_breakdown": domain_summary,
                "samples": self.ragas_samples,
                "metadata": {
                    "env": self.env,
                    "base_url": self.base_url,
                    "uid": self.uid,
                    "timestamp": timestamp,
                    "total_queries": total_qa,
                    "successful": ok_total,
                    "failed": fail_total,
                    "refusals": refusal_count,
                    "refusal_rate": round(refusal_count / ok_total * 100, 1) if ok_total else 0,
                    "elapsed_s": round(elapsed_s, 1),
                    "custom_samples": len([s for s in self.ragas_samples if s.get("source") == "custom" and s["status"] == "OK"]),
                    "squad_samples": len([s for s in self.ragas_samples if s.get("source") == "squad_v2" and s["status"] == "OK"]),
                    "squad_enabled": self.squad_enabled,
                    "squad_pairs": len(self.squad_qa_pairs),
                    "dataset": self.dataset,
                    "multihop_samples": multihop_count,
                    "multihop_articles": len(self.multihop_doc_map),
                    "multihop_pairs": len(self.multihop_qa_pairs),
                    "report_every": self.report_every,
                    "ragas_version": self._get_ragas_version(),
                    "evaluator": self.evaluator,
                    "evaluator_model": "llama-3.3-70b-versatile" if self.evaluator == "groq" else "gpt-4o-mini",
                    "reranker_model": "jinaai/jina-reranker-v2-base-multilingual",
                    "concurrency": self.concurrency,
                    "eval_batch_size": self.eval_batch_size,
                    "nan_rate": nan_rate_str,
                    "tier": self._system_config.get("tier", "unknown"),
                    "rag_config": self._system_config.get("rag_config", {}),
                    "golden_mode": self.golden,
                    "golden_metadata": self.golden_metadata if self.golden else None,
                    "git_commit": self._get_git_commit(),
                    "feature_flags": self._system_config.get("feature_flags", {}),
                    "models": self._system_config.get("models", {}),
                    "pipeline_settings": self._system_config.get("pipeline_settings", {}),
                    "qdrant_state": self._system_config.get("qdrant_state", {}),
                    "postgres_doc_count": self._system_config.get("postgres_doc_count"),
                    "runtime": self._system_config.get("runtime", {}),
                    "railway_env": self._system_config.get("railway_env"),
                },
            }, f, indent=2, default=str)
        log.info(f"JSON report: {json_path}")

        # Export per-sample CSV if RAGAS DataFrame available
        if self._ragas_per_sample_df is not None:
            csv_path = f"ragas_per_sample_{self.env}_{timestamp}.csv"
            try:
                df = self._ragas_per_sample_df.copy()
                ok_samples = [s for s in self.ragas_samples if s["status"] == "OK" and s["answer"]]
                if len(ok_samples) == len(df):
                    df["source"] = [s.get("source", "custom") for s in ok_samples]
                    df["doc_id"] = [s.get("doc_id", "unknown") for s in ok_samples]
                    # Append debug trace columns
                    debug_cols = [
                        "routing_complexity", "routing_confidence", "spell_corrected",
                        "chunks_after_filter", "retrieval_is_fallback",
                        "retrieval_min_score", "retrieval_max_score", "retrieval_avg_score",
                        "context_tokens", "context_truncated",
                        "tokens_input", "tokens_output", "finish_reason",
                        "latency_retrieval_ms", "latency_synthesis_ms",
                        # Detailed pipeline latency breakdown
                        "latency_guard_ms", "latency_spell_ms", "latency_rewrite_ms",
                        "latency_route_ms", "latency_cache_ms", "latency_optimization_ms",
                        "latency_strategy_ms", "latency_guardrail_ms", "latency_citation_ms",
                        "latency_total_ms",
                        # Retrieval & strategy detail
                        "retrieval_reranked", "context_chunks_count",
                        "query_variants_count", "optimization_used",
                        "strategy_requested", "guardrail_passed",
                        # Retrieval quality metrics (pure computation, no LLM)
                        "mrr", "ndcg",
                        "hit_rate_at_1", "hit_rate_at_3", "hit_rate_at_5", "hit_rate_at_10",
                        "recall_at_1", "recall_at_3", "recall_at_5", "recall_at_10",
                        # BERTScore (semantic similarity, no LLM)
                        "bertscore_p", "bertscore_r", "bertscore_f1",
                        # Evidence-based metrics (multihop only)
                        "evidence_mrr", "evidence_hit_at_1", "evidence_hit_at_3",
                        "evidence_hit_at_5", "evidence_hit_at_10",
                        "evidence_recall_at_3", "evidence_recall_at_5", "evidence_recall_at_10",
                        "question_type",
                        "is_refusal",
                    ]
                    for col in debug_cols:
                        df[col] = [s.get(col) for s in ok_samples]
                df.to_csv(csv_path, index=False)
                log.info(f"Per-sample CSV: {csv_path}")
            except Exception as e:
                log.warning(f"CSV export failed: {e}")

        # Export per-chunk detail JSONL for deep debugging
        try:
            ok_samples = [s for s in self.ragas_samples if s["status"] == "OK" and s["answer"]]
            chunks_path = f"ragas_chunks_detail_{self.env}_{timestamp}.jsonl"
            with open(chunks_path, "w") as f:
                for s in ok_samples:
                    detail = s.get("chunks_detail_json", "[]")
                    f.write(json.dumps({
                        "question": s["question"],
                        "doc_id": s.get("doc_id", "unknown"),
                        "chunks_detail": json.loads(detail) if isinstance(detail, str) else detail,
                    }) + "\n")
            log.info(f"Chunk detail JSONL: {chunks_path}")
        except Exception as e:
            log.warning(f"Chunk detail JSONL export failed: {e}")

        # Generate HTML report (legacy light-theme proof-entry style)
        try:
            builder = HTMLReportBuilder(
                title="RAGAS Benchmark",
                env=self.env,
                base_url=self.base_url,
                uid=self.uid,
            )
            html_path = builder.build(
                results=self.results,
                output_prefix="ragas_benchmark",
                duration_s=elapsed_s,
                extra_meta={
                    "benchmark_queries": total_qa,
                    "documents": len(BENCHMARK_DOCUMENTS),
                    "ragas_scores": ragas_scores,
                },
            )
            log.info(f"HTML report: {html_path}")
        except Exception as e:
            log.warning(f"HTML report generation failed: {e}")

        # Generate dashboard-style HTML report (dark theme with Chart.js)
        try:
            dash_path = self._generate_dashboard_html(
                ragas_scores, retrieval_agg, evidence_agg, bertscore_agg,
                source_breakdown, ok_total, total_qa, elapsed_s, timestamp,
            )
            log.info(f"Dashboard report: {dash_path}")
        except Exception as e:
            log.warning(f"Dashboard report generation failed: {e}")

        # Auto-append to RAG_BENCHMARK.md for historical tracking
        self._append_to_benchmark_md(ragas_scores, ok_total, total_qa, elapsed_s, timestamp, nan_rate_str)

    def _generate_dashboard_html(
        self,
        ragas_scores: Dict,
        retrieval_agg: Dict,
        evidence_agg: Dict,
        bertscore_agg: Dict,
        source_breakdown: Dict,
        ok_total: int,
        total_qa: int,
        elapsed_s: float,
        timestamp: str,
    ) -> str:
        """Generate a dark-themed dashboard HTML report with Chart.js visualizations."""
        import math as _math

        ok_samples = [s for s in self.ragas_samples if s["status"] == "OK"]
        refusal_count = len([s for s in ok_samples if s.get("is_refusal")])

        # Build per-sample data for JS embedding (strip large text fields)
        js_samples = []
        for s in ok_samples:
            js_samples.append({
                "question": (s.get("question", "")[:120] + "...") if len(s.get("question", "")) > 120 else s.get("question", ""),
                "source": s.get("source", "unknown"),
                "question_type": s.get("question_type"),
                "is_refusal": bool(s.get("is_refusal")),
                "latency_ms": s.get("latency_ms"),
                "confidence": s.get("confidence"),
                "citations_count": s.get("citations_count", 0),
                "mrr": s.get("mrr"),
                "ndcg": s.get("ndcg"),
                "hit_rate_at_3": s.get("hit_rate_at_3"),
                "hit_rate_at_5": s.get("hit_rate_at_5"),
                "recall_at_5": s.get("recall_at_5"),
                "recall_at_10": s.get("recall_at_10"),
                "bertscore_f1": s.get("bertscore_f1"),
                "chunks_after_filter": s.get("chunks_after_filter"),
                "context_tokens": s.get("context_tokens"),
                "retrieval_reranked": s.get("retrieval_reranked"),
                "spell_corrected": s.get("spell_corrected"),
                "strategy_requested": s.get("strategy_requested"),
                "optimization_used": s.get("optimization_used"),
                "latency_retrieval_ms": s.get("latency_retrieval_ms"),
                "latency_synthesis_ms": s.get("latency_synthesis_ms"),
                "question_fallback": bool(s.get("question_fallback")),
            })

        data_json = json.dumps({
            "env": self.env,
            "date": datetime.now().strftime("%Y-%m-%d %H:%M"),
            "total": ok_total,
            "total_qa": total_qa,
            "elapsed_s": round(elapsed_s, 1),
            "refusals": refusal_count,
            "golden": self.golden,
            "ragas": ragas_scores,
            "retrieval": retrieval_agg,
            "evidence": evidence_agg,
            "bertscore": bertscore_agg,
            "source_breakdown": source_breakdown,
            "samples": js_samples,
            "question_fallback": {
                "total": len(ok_samples),
                "count": len([s for s in ok_samples if s.get("question_fallback")]),
                "rate_pct": round(len([s for s in ok_samples if s.get("question_fallback")]) / len(ok_samples) * 100, 1) if ok_samples else 0,
                "fallback_mrr": round(sum(s.get("mrr", 0) for s in ok_samples if s.get("question_fallback")) / max(1, len([s for s in ok_samples if s.get("question_fallback")])), 4),
                "non_fallback_mrr": round(sum(s.get("mrr", 0) for s in ok_samples if not s.get("question_fallback")) / max(1, len([s for s in ok_samples if not s.get("question_fallback")])), 4),
            },
        }, default=str, separators=(",", ":"))

        path = f"ragas_dashboard_{self.env}_{timestamp}.html"
        with open(path, "w", encoding="utf-8") as f:
            f.write(self._dashboard_html_template(data_json))
        return path

    @staticmethod
    def _dashboard_html_template(data_json: str) -> str:
        return f'''<!DOCTYPE html>
<html lang="en"><head><meta charset="UTF-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>RAGAS Benchmark Dashboard</title>
<script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.4/dist/chart.umd.min.js"></script>
<style>
:root {{ --bg:#0f172a; --card:#1e293b; --card2:#283548; --border:#334155; --text:#e2e8f0; --muted:#94a3b8; --accent:#3b82f6; --accent2:#8b5cf6; --success:#10b981; --danger:#ef4444; --warn:#f59e0b; }}
*{{ box-sizing:border-box; margin:0; padding:0; }}
body{{ background:var(--bg); color:var(--text); font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',sans-serif; font-size:14px; }}
.header{{ background:var(--card); border-bottom:1px solid var(--border); padding:16px 24px; }}
.header h1{{ font-size:20px; font-weight:600; }}
.header p{{ color:var(--muted); font-size:12px; margin-top:4px; }}
.tabs{{ display:flex; gap:0; background:var(--card); border-bottom:2px solid var(--border); padding:0 24px; overflow-x:auto; }}
.tab{{ padding:10px 20px; cursor:pointer; color:var(--muted); font-size:13px; font-weight:500; border-bottom:2px solid transparent; margin-bottom:-2px; white-space:nowrap; transition:all .15s; }}
.tab:hover{{ color:var(--text); }}
.tab.active{{ color:var(--accent); border-bottom-color:var(--accent); }}
.content{{ padding:24px; max-width:1400px; margin:0 auto; }}
.section{{ display:none; }}
.section.active{{ display:block; }}
.card{{ background:var(--card); border:1px solid var(--border); border-radius:8px; padding:20px; margin-bottom:16px; }}
.card h2{{ font-size:16px; font-weight:600; margin-bottom:12px; }}
.card h3{{ font-size:14px; font-weight:500; color:var(--muted); margin-bottom:8px; }}
.grid{{ display:grid; gap:16px; }}
.grid-2{{ grid-template-columns:1fr 1fr; }}
.grid-3{{ grid-template-columns:1fr 1fr 1fr; }}
.grid-4{{ grid-template-columns:1fr 1fr 1fr 1fr; }}
@media(max-width:900px){{ .grid-2,.grid-3,.grid-4{{ grid-template-columns:1fr; }} }}
.stat{{ text-align:center; padding:12px; }}
.stat .val{{ font-size:28px; font-weight:700; }}
.stat .lbl{{ font-size:11px; color:var(--muted); margin-top:2px; }}
.badge{{ display:inline-block; padding:2px 8px; border-radius:4px; font-size:11px; font-weight:600; }}
.badge-prod{{ background:#1a3f2c; color:#34d399; }}
.badge-docker{{ background:#1e293b; color:#94a3b8; }}
table{{ width:100%; border-collapse:collapse; font-size:13px; }}
th{{ text-align:left; padding:8px 10px; border-bottom:2px solid var(--border); color:var(--muted); font-weight:600; font-size:11px; text-transform:uppercase; letter-spacing:.5px; }}
td{{ padding:8px 10px; border-bottom:1px solid var(--border); }}
tr:hover{{ background:var(--card2); }}
.heatmap-cell{{ padding:6px 8px; text-align:center; font-weight:600; font-size:12px; border-radius:3px; }}
.chart-container{{ position:relative; height:320px; }}
.chart-container-lg{{ position:relative; height:420px; }}
</style></head><body>

<div class="header">
  <h1>RAGAS Benchmark Dashboard</h1>
  <p id="headerMeta"></p>
</div>

<div class="tabs" id="mainTabs">
  <div class="tab active" data-tab="overview">Overview</div>
  <div class="tab" data-tab="sources">By Source</div>
  <div class="tab" data-tab="retrieval">Retrieval</div>
  <div class="tab" data-tab="latency">Latency</div>
</div>

<div class="content">
  <div class="section active" id="sec-overview"></div>
  <div class="section" id="sec-sources"></div>
  <div class="section" id="sec-retrieval"></div>
  <div class="section" id="sec-latency"></div>
</div>

<script>
const D = {data_json};

function avg(arr,f){{ const v=arr.map(r=>r[f]).filter(v=>v!=null&&!isNaN(v)); return v.length?v.reduce((a,b)=>a+b,0)/v.length:null; }}
function pct(v){{ return v!=null?(v*100).toFixed(1)+'%':'N/A'; }}
function fmt(v,d=3){{ return v!=null?v.toFixed(d):'N/A'; }}
function fmtMs(v){{ return v!=null?Math.round(v)+'ms':'N/A'; }}
function groupBy(arr,f){{ const m={{}}; arr.forEach(r=>{{ const k=r[f]||'unknown'; (m[k]=m[k]||[]).push(r); }}); return m; }}
function heatColor(v){{ if(v==null) return 'background:#1e293b;color:#64748b'; const g=Math.round(60+195*v),r=Math.round(60+100*(1-v)); return `background:rgba(${{r}},${{g}},80,0.35);color:#e2e8f0`; }}

Chart.defaults.color='#94a3b8'; Chart.defaults.borderColor='#334155';
Chart.defaults.plugins.legend.labels.boxWidth=12; Chart.defaults.plugins.legend.labels.padding=12;

const COLORS=['#3b82f6','#8b5cf6','#ec4899','#f97316','#14b8a6','#84cc16','#f43f5e','#6b7280','#a855f7','#06b6d4','#eab308'];

document.querySelectorAll('.tab').forEach(tab=>{{
  tab.addEventListener('click',()=>{{
    document.querySelectorAll('.tab').forEach(t=>t.classList.remove('active'));
    document.querySelectorAll('.section').forEach(s=>s.classList.remove('active'));
    tab.classList.add('active');
    document.getElementById('sec-'+tab.dataset.tab).classList.add('active');
  }});
}});

// ── OVERVIEW ──
document.getElementById('headerMeta').textContent=`${{D.env}} | ${{D.date}} | ${{D.total}}/${{D.total_qa}} queries | ${{D.elapsed_s}}s${{D.golden?' | Golden Benchmark':''}}`;

let ov='<div class="grid grid-4">';
ov+=`<div class="stat"><div class="val" style="color:var(--accent)">${{pct(D.ragas.faithfulness)}}</div><div class="lbl">Faithfulness</div></div>`;
ov+=`<div class="stat"><div class="val" style="color:var(--accent2)">${{pct(D.ragas.llm_context_precision_with_reference)}}</div><div class="lbl">Context Precision</div></div>`;
ov+=`<div class="stat"><div class="val" style="color:var(--success)">${{pct(D.ragas.context_recall)}}</div><div class="lbl">Context Recall</div></div>`;
const fcKey=Object.keys(D.ragas).find(k=>k.startsWith('factual'));
ov+=`<div class="stat"><div class="val" style="color:var(--warn)">${{fcKey?pct(D.ragas[fcKey]):'N/A'}}</div><div class="lbl">Factual Correctness</div></div>`;
ov+='</div>';

if(D.retrieval && Object.keys(D.retrieval).length){{
  ov+='<div class="card" style="margin-top:16px"><h2>Retrieval Metrics</h2><div class="grid grid-4">';
  for(const [k,v] of Object.entries(D.retrieval)){{ ov+=`<div class="stat"><div class="val">${{fmt(v)}}</div><div class="lbl">${{k}}</div></div>`; }}
  ov+='</div></div>';
}}
if(D.bertscore && Object.keys(D.bertscore).length){{
  ov+='<div class="card"><h2>BERTScore</h2><div class="grid grid-3">';
  for(const [k,v] of Object.entries(D.bertscore)){{ ov+=`<div class="stat"><div class="val">${{fmt(v)}}</div><div class="lbl">${{k}}</div></div>`; }}
  ov+='</div></div>';
}}
ov+=`<div class="card"><h2>Run Stats</h2><div class="grid grid-4"><div class="stat"><div class="val">${{D.total}}</div><div class="lbl">Queries OK</div></div><div class="stat"><div class="val">${{D.refusals}}</div><div class="lbl">Refusals (${{(D.refusals/D.total*100).toFixed(1)}}%)</div></div><div class="stat"><div class="val">${{fmtMs(avg(D.samples,'latency_ms'))}}</div><div class="lbl">Avg Latency</div></div><div class="stat"><div class="val">${{fmt(avg(D.samples,'bertscore_f1'))}}</div><div class="lbl">Avg BERTScore F1</div></div></div></div>`;
document.getElementById('sec-overview').innerHTML=ov;

// ── BY SOURCE ──
const bySrc=groupBy(D.samples,'source');
const sources=Object.keys(bySrc).sort();
const ragasM=['faithfulness','llm_context_precision_with_reference','context_recall'];

// Source breakdown from server-computed data
let src='<div class="card"><h2>RAGAS by Source</h2><div class="chart-container-lg"><canvas id="chartSrc"></canvas></div>';
src+='<table style="margin-top:16px"><thead><tr><th>Source</th><th>N</th><th>Refusal%</th><th>MRR</th><th>NDCG</th><th>BERTScore F1</th><th>Avg Latency</th></tr></thead><tbody>';
sources.forEach(s=>{{
  const rows=bySrc[s]; const refs=rows.filter(r=>r.is_refusal).length;
  src+=`<tr><td><strong>${{s}}</strong></td><td>${{rows.length}}</td><td>${{(refs/rows.length*100).toFixed(1)}}%</td><td>${{fmt(avg(rows,'mrr'))}}</td><td>${{fmt(avg(rows,'ndcg'))}}</td><td>${{fmt(avg(rows,'bertscore_f1'))}}</td><td>${{fmtMs(avg(rows,'latency_ms'))}}</td></tr>`;
}});
src+='</tbody></table></div>';

// By question type if available
const byType=groupBy(D.samples,'question_type');
const types=Object.keys(byType).filter(t=>t!=='unknown'&&t!=='null').sort();
if(types.length>1){{
  src+='<div class="card"><h2>RAGAS by Question Type</h2><div class="chart-container-lg"><canvas id="chartType"></canvas></div>';
  src+='<table style="margin-top:16px"><thead><tr><th>Type</th><th>N</th><th>Refusal%</th><th>MRR</th><th>Recall@5</th><th>BERTScore F1</th><th>Avg Latency</th></tr></thead><tbody>';
  types.forEach(t=>{{
    const rows=byType[t]; const refs=rows.filter(r=>r.is_refusal).length;
    src+=`<tr><td><strong>${{t}}</strong></td><td>${{rows.length}}</td><td>${{(refs/rows.length*100).toFixed(1)}}%</td><td>${{fmt(avg(rows,'mrr'))}}</td><td>${{fmt(avg(rows,'recall_at_5'))}}</td><td>${{fmt(avg(rows,'bertscore_f1'))}}</td><td>${{fmtMs(avg(rows,'latency_ms'))}}</td></tr>`;
  }});
  src+='</tbody></table></div>';
}}
document.getElementById('sec-sources').innerHTML=src;

new Chart(document.getElementById('chartSrc'),{{
  type:'bar',data:{{ labels:sources, datasets:['mrr','ndcg','recall_at_5'].map((m,i)=>({{ label:['MRR','NDCG','Recall@5'][i], data:sources.map(s=>avg(bySrc[s],m)), backgroundColor:COLORS[i]+'99', borderColor:COLORS[i], borderWidth:1 }})) }},
  options:{{ responsive:true, maintainAspectRatio:false, scales:{{ y:{{beginAtZero:true,max:1}} }} }}
}});

if(types.length>1 && document.getElementById('chartType')){{
  new Chart(document.getElementById('chartType'),{{
    type:'bar',data:{{ labels:types, datasets:['mrr','ndcg','recall_at_5'].map((m,i)=>({{ label:['MRR','NDCG','Recall@5'][i], data:types.map(t=>avg(byType[t],m)), backgroundColor:COLORS[i]+'99', borderColor:COLORS[i], borderWidth:1 }})) }},
    options:{{ responsive:true, maintainAspectRatio:false, scales:{{ y:{{beginAtZero:true,max:1}} }} }}
  }});
}}

// ── RETRIEVAL HEATMAP ──
const retM=['mrr','ndcg','hit_rate_at_3','hit_rate_at_5','recall_at_5','recall_at_10'];
const retL=['MRR','NDCG','Hit@3','Hit@5','Rcl@5','Rcl@10'];
let ret='<div class="card"><h2>Retrieval Heatmap by Source</h2><div style="overflow-x:auto"><table><thead><tr><th>Source</th><th>N</th>';
retL.forEach(l=>{{ ret+=`<th style="text-align:center">${{l}}</th>`; }});
ret+='</tr></thead><tbody>';
sources.forEach(s=>{{
  const rows=bySrc[s];
  ret+=`<tr><td><strong>${{s}}</strong></td><td>${{rows.length}}</td>`;
  retM.forEach(m=>{{ const v=avg(rows,m); ret+=`<td><div class="heatmap-cell" style="${{heatColor(v)}}">${{v!=null?v.toFixed(2):'—'}}</div></td>`; }});
  ret+='</tr>';
}});
ret+=`<tr style="font-weight:600"><td>OVERALL</td><td>${{D.samples.length}}</td>`;
retM.forEach(m=>{{ const v=avg(D.samples,m); ret+=`<td><div class="heatmap-cell" style="${{heatColor(v)}}">${{v!=null?v.toFixed(2):'—'}}</div></td>`; }});
ret+='</tr></tbody></table></div></div>';

// Question fallback breakdown
if(D.question_fallback){{
  const qf=D.question_fallback;
  const fbSamples=D.samples.filter(r=>r.question_fallback);
  const nfbSamples=D.samples.filter(r=>!r.question_fallback);
  ret+=`<div class="card"><h2>Question Fallback (short ground truth &rarr; question-based relevance)</h2>`;
  ret+=`<p style="color:#94a3b8;margin-bottom:12px">When ground truth has &lt;3 key terms (e.g. &quot;yes&quot;/&quot;no&quot;), retrieval metrics use question text instead for relevance scoring.</p>`;
  ret+=`<table><thead><tr><th>Metric</th><th>Fallback (${{qf.count}} samples)</th><th>Standard (${{qf.total-qf.count}} samples)</th></tr></thead><tbody>`;
  ret+=`<tr><td>Count</td><td>${{qf.count}} (${{qf.rate_pct}}%)</td><td>${{qf.total-qf.count}} (${{(100-qf.rate_pct).toFixed(1)}}%)</td></tr>`;
  ret+=`<tr><td>Avg MRR</td><td>${{fmt(qf.fallback_mrr)}}</td><td>${{fmt(qf.non_fallback_mrr)}}</td></tr>`;
  ret+=`<tr><td>Avg NDCG</td><td>${{fmt(avg(fbSamples,'ndcg'))}}</td><td>${{fmt(avg(nfbSamples,'ndcg'))}}</td></tr>`;
  ret+=`<tr><td>Hit@5</td><td>${{fmt(avg(fbSamples,'hit_rate_at_5'))}}</td><td>${{fmt(avg(nfbSamples,'hit_rate_at_5'))}}</td></tr>`;
  ret+=`<tr><td>Recall@5</td><td>${{fmt(avg(fbSamples,'recall_at_5'))}}</td><td>${{fmt(avg(nfbSamples,'recall_at_5'))}}</td></tr>`;
  ret+=`</tbody></table>`;
  // Per-source fallback breakdown
  ret+=`<h3 style="margin-top:16px">By Source</h3><table><thead><tr><th>Source</th><th>Fallback</th><th>Total</th><th>Rate</th><th>Fallback MRR</th><th>Standard MRR</th></tr></thead><tbody>`;
  sources.forEach(s=>{{
    const all=bySrc[s]; const fb=all.filter(r=>r.question_fallback); const nfb=all.filter(r=>!r.question_fallback);
    if(fb.length>0){{
      ret+=`<tr><td>${{s}}</td><td>${{fb.length}}</td><td>${{all.length}}</td><td>${{(fb.length/all.length*100).toFixed(1)}}%</td><td>${{fmt(avg(fb,'mrr'))}}</td><td>${{fmt(avg(nfb,'mrr'))}}</td></tr>`;
    }}
  }});
  ret+=`</tbody></table></div>`;
}}

// BERTScore histogram
const bsVals=D.samples.map(r=>r.bertscore_f1).filter(v=>v!=null).sort((a,b)=>a-b);
if(bsVals.length){{
  const bins=Array.from({{length:20}},(_,i)=>i*0.05);
  const bc=bins.map(b=>bsVals.filter(v=>v>=b&&v<b+0.05).length);
  ret+=`<div class="card"><h2>BERTScore F1 Distribution (N=${{bsVals.length}})</h2><div class="chart-container"><canvas id="chartBert"></canvas></div></div>`;
}}
document.getElementById('sec-retrieval').innerHTML=ret;

if(bsVals.length && document.getElementById('chartBert')){{
  const bins=Array.from({{length:20}},(_,i)=>i*0.05);
  const bc=bins.map(b=>bsVals.filter(v=>v>=b&&v<b+0.05).length);
  new Chart(document.getElementById('chartBert'),{{
    type:'bar',data:{{ labels:bins.map(b=>b.toFixed(2)), datasets:[{{ label:'Count',data:bc,backgroundColor:'#3b82f699',borderColor:'#3b82f6',borderWidth:1 }}] }},
    options:{{ responsive:true,maintainAspectRatio:false,plugins:{{legend:{{display:false}}}},scales:{{y:{{beginAtZero:true}}}} }}
  }});
}}

// ── LATENCY ──
let lat='<div class="card"><h2>Latency by Source</h2><div class="chart-container-lg"><canvas id="chartLat"></canvas></div>';
lat+='<table style="margin-top:16px"><thead><tr><th>Source</th><th>Total</th><th>Retrieval</th><th>Synthesis</th></tr></thead><tbody>';
sources.forEach(s=>{{
  const rows=bySrc[s];
  lat+=`<tr><td><strong>${{s}}</strong></td><td>${{fmtMs(avg(rows,'latency_ms'))}}</td><td>${{fmtMs(avg(rows,'latency_retrieval_ms'))}}</td><td>${{fmtMs(avg(rows,'latency_synthesis_ms'))}}</td></tr>`;
}});
lat+='</tbody></table></div>';
document.getElementById('sec-latency').innerHTML=lat;

new Chart(document.getElementById('chartLat'),{{
  type:'bar',data:{{
    labels:sources,
    datasets:[
      {{ label:'Retrieval',data:sources.map(s=>avg(bySrc[s],'latency_retrieval_ms')),backgroundColor:'#3b82f699',borderColor:'#3b82f6',borderWidth:1 }},
      {{ label:'Synthesis',data:sources.map(s=>avg(bySrc[s],'latency_synthesis_ms')),backgroundColor:'#8b5cf699',borderColor:'#8b5cf6',borderWidth:1 }},
    ]
  }},
  options:{{ responsive:true,maintainAspectRatio:false,plugins:{{legend:{{position:'top'}}}},scales:{{ x:{{stacked:true}},y:{{stacked:true,ticks:{{callback:v=>v+'ms'}}}} }} }}
}});
</script></body></html>'''

    # ------------------------------------------------------------------
    # Step 5: Cleanup
    # ------------------------------------------------------------------

    def cleanup(self):
        """Delete uploaded benchmark documents (built-in + MultiHop-RAG)."""
        print(f"\n{SEPARATOR}\n  STEP 5: CLEANUP\n{SEPARATOR}")

        deleted = 0
        # Delete built-in benchmark docs
        for logical_id, doc_id in self.doc_id_map.items():
            try:
                resp = self.session.delete(f"{self.base_url}/api/v1/documents/{doc_id}")
                if resp.status_code in (200, 204):
                    deleted += 1
                else:
                    log.warning(f"  Delete {doc_id[:8]} returned HTTP {resp.status_code}")
            except Exception as e:
                log.warning(f"  Delete {doc_id[:8]} failed: {e}")

        # Delete MultiHop-RAG docs (skip if --skip-upload — docs are shared, not ours)
        multihop_deleted = 0
        if self.multihop_doc_map and not self.skip_upload:
            log.info(f"  Cleaning up {len(self.multihop_doc_map)} MultiHop-RAG documents...")
            for title, doc_id in self.multihop_doc_map.items():
                try:
                    resp = self.session.delete(f"{self.base_url}/api/v1/documents/{doc_id}")
                    if resp.status_code in (200, 204):
                        multihop_deleted += 1
                except Exception as e:
                    log.warning(f"  Delete multihop {doc_id[:8]} failed: {e}")
                if multihop_deleted % 50 == 0 and multihop_deleted > 0:
                    log.info(f"  Deleted {multihop_deleted}/{len(self.multihop_doc_map)} MultiHop-RAG docs...")

        total = deleted + multihop_deleted
        total_expected = len(self.doc_id_map) + len(self.multihop_doc_map)
        self.proof("Cleanup", "PASS", f"Deleted {total}/{total_expected} documents "
                   f"({deleted} built-in, {multihop_deleted} MultiHop-RAG)")

    # ------------------------------------------------------------------
    # Run
    # ------------------------------------------------------------------

    def run(self):
        """Execute the full RAGAS benchmark pipeline."""
        global _active_agent
        _active_agent = self
        t0 = time.time()
        self._start_time = t0

        # Install SIGINT handler for graceful shutdown
        def _sigint_handler(signum, frame):
            global _shutdown_requested
            _shutdown_requested = True
            log.warning("\n⚠️  Shutdown requested (Ctrl+C). Saving checkpoint...")
            self._save_checkpoint()
            # Generate partial report
            try:
                elapsed = time.time() - self._start_time
                ok = len([s for s in self.ragas_samples if s["status"] == "OK"])
                log.info(f"  Partial results: {ok} queries completed")
                if ok > 0:
                    ragas_scores = self._heuristic_evaluation()
                    self.generate_report(ragas_scores, elapsed)
                    log.info("  Partial report generated. Resume with --resume")
            except Exception as e:
                log.warning(f"  Partial report failed: {e}")
            log.info(f"  Checkpoint saved to {self.checkpoint_path}")
            sys.exit(130)

        old_sigint = signal.signal(signal.SIGINT, _sigint_handler)
        old_sigterm = signal.signal(signal.SIGTERM, _sigint_handler)

        mode = "UPLOAD ONLY" if self.upload_only else ("GOLDEN BENCHMARK" if self.golden else "BENCHMARK")
        if self.golden:
            dataset_label = f"Golden Benchmark ({self.golden_file})"
        else:
            dataset_label = {"squad": "SQuAD", "multihop": "MultiHop-RAG (609 articles)", "both": "SQuAD + MultiHop-RAG"}[self.dataset]
        evaluator_label = "Groq llama-3.3-70b" if self.evaluator == "groq" else "OpenAI gpt-4o-mini"

        print(f"\n{'#'*72}")
        print(f"  LEEPI.AI — RAGAS {mode}")
        print(f"  {'─'*68}")
        print(f"  Environment:  {self.env} ({self.base_url})")
        print(f"  Dataset:      {dataset_label}")
        if self.dataset in ("squad", "both"):
            print(f"  SQuAD:        {len(BENCHMARK_DOCUMENTS)} built-in docs + {len(BENCHMARK_QA_PAIRS)} QA pairs")
        if self.dataset in ("multihop", "both"):
            print(f"  MultiHop:     609 news articles, 2,556 queries (4 types)")
        if not self.upload_only:
            print(f"  Samples:      {self.target_samples}")
            print(f"  Evaluator:    {evaluator_label}")
            print(f"  Eval every:   {self.eval_every} queries")
            print(f"  Concurrency:  {self.concurrency}")
            print(f"  Report every: {self.report_every} steps")
        print(f"  Resume:       {self.resume}")
        print(f"  UID:          {self.uid}")
        print(f"{'#'*72}")

        try:
            self.authenticate()
            self._fetch_system_config()

            # Load checkpoint if resuming
            checkpoint_loaded = False
            if self.resume:
                checkpoint_loaded = self._load_checkpoint()
                if checkpoint_loaded:
                    self.proof("Checkpoint.Loaded", "PASS",
                               f"Resumed from checkpoint: {len(self._completed_questions)} queries completed",
                               {"checkpoint": str(self.checkpoint_path)})

            if not checkpoint_loaded:
                self.clear_cache()

            if self.golden:
                # GOLDEN MODE: Load frozen golden set + upload golden docs
                self.load_golden_data()
                print(f"\n  >>> Total QA pairs: {len(self.golden_qa_pairs)} golden")

                # Upload golden docs — checks existing first, only uploads missing
                if not checkpoint_loaded or not self.golden_doc_map:
                    self.upload_golden_docs()
                else:
                    self.proof("Golden.Upload.Skipped", "INFO",
                               f"Using {len(self.golden_doc_map)} golden docs from checkpoint")

                # Map MultiHop-RAG docs (already uploaded separately)
                has_multihop = any(q.get("golden_dataset", "").startswith("multihop") for q in self.golden_qa_pairs)
                if has_multihop:
                    if checkpoint_loaded and self.multihop_doc_map:
                        self.proof("MultiHop.Upload.Skipped", "INFO",
                                   f"Using {len(self.multihop_doc_map)} MultiHop-RAG docs from checkpoint")
                    else:
                        # Check for existing multihop docs first, upload missing ones
                        self.load_multihop_data()
                        self._map_existing_multihop_docs()
                        # Upload any that weren't mapped
                        if len(self.multihop_doc_map) < len(self.multihop_articles):
                            self.upload_multihop_docs()
                        else:
                            self.proof("MultiHop.Upload.Skipped", "INFO",
                                       f"All {len(self.multihop_doc_map)} MultiHop-RAG docs already exist")

            else:
                # STANDARD MODE: existing behavior
                if self.dataset in ("squad", "both"):
                    self.load_squad_data()

                self.load_multihop_data()

                # Print updated totals
                total_qa = (len(BENCHMARK_QA_PAIRS) if self.dataset in ("squad", "both") else 0) + len(self.squad_qa_pairs) + len(self.multihop_qa_pairs)
                parts = []
                if self.dataset in ("squad", "both"):
                    parts.append(f"{len(BENCHMARK_QA_PAIRS)} built-in + {len(self.squad_qa_pairs)} SQuAD")
                if self.multihop_qa_pairs:
                    parts.append(f"{len(self.multihop_qa_pairs)} MultiHop-RAG")
                if parts:
                    print(f"\n  >>> Total QA pairs: {' + '.join(parts)} = {total_qa}")

                # Upload built-in docs (skip if checkpoint has doc_id_map)
                if self.dataset in ("squad", "both"):
                    if not checkpoint_loaded or not self.doc_id_map:
                        self.upload_documents()
                    else:
                        self.proof("Upload.Skipped", "INFO",
                                   f"Using {len(self.doc_id_map)} docs from checkpoint")

                # Upload or map MultiHop-RAG docs — always check existing first
                if self.dataset in ("multihop", "both"):
                    if checkpoint_loaded and self.multihop_doc_map:
                        self.proof("MultiHop.Upload.Skipped", "INFO",
                                   f"Using {len(self.multihop_doc_map)} MultiHop-RAG docs from checkpoint")
                    else:
                        self._map_existing_multihop_docs()
                        if len(self.multihop_doc_map) < len(self.multihop_articles):
                            self.upload_multihop_docs()
                        else:
                            self.proof("MultiHop.Upload.Skipped", "INFO",
                                       f"All {len(self.multihop_doc_map)} MultiHop-RAG docs already exist")

            # --upload-only: stop after upload, save checkpoint for later --resume
            if self.upload_only:
                self._save_checkpoint()
                elapsed = time.time() - t0
                total_docs = len(self.doc_id_map) + len(self.multihop_doc_map)
                print(f"\n{'#'*72}")
                print(f"  UPLOAD COMPLETE — {total_docs} documents uploaded")
                if self.doc_id_map:
                    print(f"  Built-in: {len(self.doc_id_map)} docs")
                if self.multihop_doc_map:
                    print(f"  MultiHop-RAG: {len(self.multihop_doc_map)} articles")
                print(f"  Time: {elapsed:.1f}s")
                print(f"  Checkpoint: {self.checkpoint_path}")
                print(f"  Run queries later: python3 ragas_benchmark.py --dataset {self.dataset} --env {self.env} --resume --samples {self.target_samples} --evaluator groq")
                print(f"{'#'*72}\n")
                signal.signal(signal.SIGINT, old_sigint)
                signal.signal(signal.SIGTERM, old_sigterm)
                _active_agent = None
                return

            self.run_benchmark_queries()
            self._compute_bertscore()
            ragas_scores = self.run_ragas_evaluation()
            elapsed = time.time() - t0
            self.generate_report(ragas_scores, elapsed)

            # Clean up checkpoint on success
            self._delete_checkpoint()
        finally:
            if not self.upload_only:
                self.cleanup()
            signal.signal(signal.SIGINT, old_sigint)
            signal.signal(signal.SIGTERM, old_sigterm)
            _active_agent = None

        elapsed = time.time() - t0

        # Final summary
        total_qa = len(BENCHMARK_QA_PAIRS) + len(self.squad_qa_pairs)
        ok = len([s for s in self.ragas_samples if s["status"] == "OK"])
        fail = len([s for s in self.ragas_samples if s["status"] != "OK"])
        print(f"\n{'#'*72}")
        print(f"  BENCHMARK COMPLETE")
        print(f"  Queries: {ok}/{total_qa} successful, {fail} failed")
        if self.squad_qa_pairs:
            ok_custom = len([s for s in self.ragas_samples if s["status"] == "OK" and s.get("source") == "custom"])
            ok_squad = len([s for s in self.ragas_samples if s["status"] == "OK" and s.get("source") == "squad_v2"])
            print(f"  Custom: {ok_custom}/{len(BENCHMARK_QA_PAIRS)}, SQuAD: {ok_squad}/{len(self.squad_qa_pairs)}")
        print(f"  Time: {elapsed:.1f}s")
        print(f"{'#'*72}\n")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def resolve_base_url(env: str) -> str:
    urls = {
        "local": "http://localhost:8001",
        "docker": "http://localhost:8001",
        "prod": "https://api.example.com",
    }
    url = urls.get(env)
    if not url:
        print(f"Unknown env: {env}. Use: local, docker, prod")
        sys.exit(1)
    return url


def main():
    parser = argparse.ArgumentParser(description="RAGAS Benchmark for Leepi.ai")
    parser.add_argument("--env", required=True, choices=["local", "docker", "prod"],
                        help="Target environment")
    parser.add_argument("--samples", type=int, default=500,
                        help="Total QA sample count (min 50, includes 50 built-in)")
    parser.add_argument("--no-squad", action="store_true",
                        help="Disable SQuAD v2 dataset (enabled by default)")
    parser.add_argument("--dataset", choices=["squad", "multihop", "both"], default="squad",
                        help="Dataset: squad (default), multihop (MultiHop-RAG 609 news articles), both")
    parser.add_argument("--report-every", type=int, default=50,
                        help="Report progress every N steps (default: 50)")
    parser.add_argument("--no-cache-clear", action="store_true",
                        help="Skip semantic cache clearing step")
    # New flags
    parser.add_argument("--resume", action="store_true",
                        help="Resume from checkpoint (skip completed queries)")
    parser.add_argument("--concurrency", type=int, default=1,
                        help="Number of concurrent query workers (default: 1)")
    parser.add_argument("--eval-batch-size", type=int, default=5,
                        help="RAGAS evaluation batch size (default: 5, lower = fewer rate limits)")
    parser.add_argument("--max-query-retries", type=int, default=3,
                        help="Max retry attempts per query (default: 3)")
    parser.add_argument("--evaluator", choices=["openai", "groq"], default="openai",
                        help="LLM evaluator for RAGAS (default: openai/gpt-4o-mini, groq/llama-3.3-70b)")
    parser.add_argument("--eval-every", type=int, default=10,
                        help="Evaluate RAGAS scores every N queries (default: 10, 0=batch at end)")
    parser.add_argument("--eval-only", type=str, default=None,
                        help="Path to existing JSON report — runs RAGAS eval + retrieval metrics without re-querying")
    parser.add_argument("--no-bertscore", action="store_true",
                        help="Disable BERTScore (enabled by default if bert-score is installed)")
    parser.add_argument("--bertscore-model", type=str, default="microsoft/deberta-xlarge-mnli",
                        help="BERTScore model (default: microsoft/deberta-xlarge-mnli, alt: distilbert-base-uncased)")
    parser.add_argument("--upload-only", action="store_true",
                        help="Upload documents only (no queries). Saves checkpoint for later --resume")
    parser.add_argument("--skip-upload", action="store_true",
                        help="Skip document upload — map existing docs by title (for MultiHop-RAG with pre-uploaded articles)")
    parser.add_argument("--golden", action="store_true", default=True,
                        help="Use frozen golden benchmark (507 Qs from 3 academic datasets + custom). ON by default")
    parser.add_argument("--no-golden", action="store_true",
                        help="Disable golden mode — use dynamic SQuAD/MultiHop sampling instead")
    parser.add_argument("--golden-file", type=str,
                        default="backend/scripts/golden_benchmark_500.json",
                        help="Path to golden benchmark JSON file")
    args = parser.parse_args()

    # --no-golden overrides --golden default
    if args.no_golden:
        args.golden = False

    # Load env files — project root .env has OPENAI_API_KEY
    # Load order: .env.test first (lowest priority), then backend/.env, then project root .env (highest priority)
    # Last-loaded wins, so real keys in root .env override test keys
    project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    load_env_file(os.path.join(os.path.dirname(__file__), "..", ".env.test"))
    load_env_file(os.path.join(os.path.dirname(__file__), "..", ".env"))
    load_env_file(os.path.join(project_root, ".env"))

    # --eval-only: load existing JSON, run RAGAS eval + retrieval metrics, generate new reports
    if args.eval_only:
        json_path = args.eval_only
        if not os.path.exists(json_path):
            print(f"File not found: {json_path}")
            sys.exit(1)

        import json as _json
        with open(json_path) as f:
            existing = _json.load(f)

        # Support both report format ("samples") and checkpoint format ("ragas_samples")
        samples = existing.get("samples", existing.get("ragas_samples", []))
        ok_samples = [s for s in samples if s.get("status") == "OK" and s.get("answer")]
        if not ok_samples:
            print(f"No OK samples found in {json_path}")
            sys.exit(1)

        env = existing.get("metadata", {}).get("env", args.env)
        base_url = resolve_base_url(env)
        agent = RAGASBenchmarkAgent(
            base_url, env,
            squad_enabled=False,
            target_samples=len(ok_samples),
            skip_cache_clear=True,
            evaluator=args.evaluator,
            eval_batch_size=args.eval_batch_size,
            eval_every=0,  # batch eval at end
            bertscore=not args.no_bertscore,
            bertscore_model=args.bertscore_model,
        )
        agent.ragas_samples = samples

        # Compute retrieval metrics for each sample
        from retrieval_metrics import compute_all_retrieval_metrics as _compute_ret, used_question_fallback as _used_qfb
        for s in ok_samples:
            if s.get("mrr") is not None:
                # Backfill question_fallback flag for pre-existing metrics
                if "question_fallback" not in s:
                    s["question_fallback"] = _used_qfb(s.get("ground_truth", ""), s.get("question"))
                continue
            ret = _compute_ret(s.get("contexts", []), s.get("ground_truth", ""), question=s.get("question"))
            s.update(ret)

        # Print retrieval metrics summary
        ret_keys = ["mrr", "ndcg", "hit_rate_at_1", "hit_rate_at_3", "hit_rate_at_5",
                     "hit_rate_at_10", "recall_at_1", "recall_at_3", "recall_at_5", "recall_at_10"]
        ret_display = {"mrr": "MRR", "ndcg": "NDCG", "hit_rate_at_1": "Hit Rate@1",
                       "hit_rate_at_3": "Hit Rate@3", "hit_rate_at_5": "Hit Rate@5",
                       "hit_rate_at_10": "Hit Rate@10", "recall_at_1": "Recall@1",
                       "recall_at_3": "Recall@3", "recall_at_5": "Recall@5", "recall_at_10": "Recall@10"}
        print(f"\n{'=' * 65}")
        print(f"  RETRIEVAL METRICS — {len(ok_samples)} samples from {json_path}")
        print(f"{'=' * 65}")
        for key in ret_keys:
            vals = [s[key] for s in ok_samples if s.get(key) is not None]
            if vals:
                avg = sum(vals) / len(vals)
                bar = "\u2588" * int(avg * 20)
                print(f"  {ret_display[key]:<15} {avg:.4f}  {bar:<20}  (min={min(vals):.2f} max={max(vals):.2f})")
        print(f"{'=' * 65}")

        # Compute BERTScore if requested
        agent._compute_bertscore()

        # Run RAGAS LLM evaluation
        print(f"\nRunning RAGAS evaluation with {args.evaluator}...")
        t0 = time.time()
        ragas_scores = agent.run_ragas_evaluation()
        elapsed = time.time() - t0

        if ragas_scores:
            agent.generate_report(ragas_scores, elapsed)
            print(f"\nDone in {elapsed:.1f}s")
        else:
            print("RAGAS evaluation returned no scores")
        return

    base_url = resolve_base_url(args.env)
    agent = RAGASBenchmarkAgent(
        base_url, args.env,
        squad_enabled=not args.no_squad,
        target_samples=args.samples,
        report_every=args.report_every,
        skip_cache_clear=args.no_cache_clear,
        resume=args.resume,
        concurrency=args.concurrency,
        eval_batch_size=args.eval_batch_size,
        max_query_retries=args.max_query_retries,
        evaluator=args.evaluator,
        eval_every=args.eval_every,
        bertscore=not args.no_bertscore,
        bertscore_model=args.bertscore_model,
        dataset=args.dataset,
        upload_only=args.upload_only,
        skip_upload=args.skip_upload,
        golden=args.golden,
        golden_file=args.golden_file,
    )
    agent.run()


if __name__ == "__main__":
    main()
