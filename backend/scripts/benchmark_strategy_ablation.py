#!/usr/bin/env python3
"""
Leepi.ai — Strategy Ablation Benchmark

Proves whether query routing adds value by running every query through
ALL 3 strategies (simple, sub_question, multi_hop) and comparing:
  - Answer quality (keyword overlap + RAGAS if available)
  - Latency (total, retrieval, synthesis, strategy breakdown)
  - Cost (chunks retrieved, tokens used, rerank calls)

Uses the same 50 built-in QA pairs from the RAGAS benchmark (5 domains,
ground truth available) to keep runs fast and deterministic.

Usage:
    python backend/scripts/benchmark_strategy_ablation.py --env prod
    python backend/scripts/benchmark_strategy_ablation.py --env prod --queries 20
    python backend/scripts/benchmark_strategy_ablation.py --env prod --ragas --evaluator groq
"""

import os
import sys
import json
import time
import uuid
import random
import logging
import argparse
import signal
import threading
from datetime import datetime
from pathlib import Path
from typing import Dict, Any, List, Optional

import requests

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(message)s",
    datefmt="%H:%M:%S",
    handlers=[logging.StreamHandler(sys.stdout)],
)
log = logging.getLogger("StrategyAblation")

# Add backend/scripts to path for shared report builder
sys.path.insert(0, os.path.join(os.path.dirname(__file__)))
from test_report_builder import load_env_file, pretty, HTMLReportBuilder

# ---------------------------------------------------------------------------
# RAGAS imports (optional — benchmark works without them)
# ---------------------------------------------------------------------------
try:
    from ragas import SingleTurnSample, EvaluationDataset, evaluate
    from ragas.metrics import (
        Faithfulness,
        LLMContextPrecisionWithReference,
        LLMContextRecall,
    )
    RAGAS_AVAILABLE = True
except ImportError:
    RAGAS_AVAILABLE = False

try:
    from langchain_openai import ChatOpenAI
    LANGCHAIN_AVAILABLE = True
except ImportError:
    LANGCHAIN_AVAILABLE = False

try:
    from langchain_groq import ChatGroq
    GROQ_AVAILABLE = True
except ImportError:
    GROQ_AVAILABLE = False

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
SEPARATOR = "=" * 72
THIN_SEP = "-" * 72

STRATEGIES = ["sub_question", "multi_hop"]

# Router-expected categories for each query (from the 200-query benchmark)
# This lets us tag which queries the router WOULD route to which strategy
QUERY_EXPECTED_CATEGORY = {
    # simple → SimpleRAG
    "What is the diameter of Mercury": "simple",
    "How many chambers does the human heart have": "simple",
    "What is the definition of GDP": "simple",
    "What does CNN stand for in deep learning": "simple",
    "When did World War II begin": "simple",
    # comparison → SubQuestion
    "Compare the temperatures of Venus and Mercury": "comparison",
    "What are the differences between CNN and RNN": "comparison",
    "Compare fiscal and monetary policy": "comparison",
    # complex → MultiHop
    "How does Earth's magnetic field protect it from solar wind": "complex",
    "Explain how the 2008 financial crisis led to bank regulation changes": "complex",
    "What role did radar play in the Battle of Britain": "complex",
}

# ---------------------------------------------------------------------------
# QA pairs — reuse the 50 from RAGAS benchmark for consistency
# ---------------------------------------------------------------------------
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
- Linear Regression: Predicts continuous values by fitting a line (y = wx + b). Used for house price prediction, stock forecasting. R-squared measures fit quality (1.0 = perfect).
- Logistic Regression: Despite its name, it's a classification algorithm. Uses the sigmoid function to predict probabilities. Used for spam detection, disease diagnosis.
- Decision Trees: Tree-like structures making sequential decisions. Split nodes based on information gain (entropy reduction) or Gini impurity. Prone to overfitting without pruning.
- Random Forest: Ensemble of decision trees using bagging (bootstrap aggregating). Typically uses 100-500 trees. Reduces overfitting compared to single trees.
- Support Vector Machines (SVM): Finds optimal hyperplane maximizing margin between classes. Kernel trick maps data to higher dimensions.
- k-Nearest Neighbors (k-NN): Instance-based learning. Classifies based on majority vote of k nearest training examples.

Unsupervised Learning finds patterns in unlabeled data:
- K-Means Clustering: Partitions data into k clusters by minimizing within-cluster variance.
- Principal Component Analysis (PCA): Dimensionality reduction technique projecting data onto axes of maximum variance.
- DBSCAN: Density-based clustering that can find arbitrarily shaped clusters.

Deep Learning uses neural networks with multiple layers:
- Convolutional Neural Networks (CNN): Specialized for image processing. Key layers: convolutional, pooling, fully connected.
- Recurrent Neural Networks (RNN): Process sequential data. LSTM solves vanishing gradient problem.
- Transformers (2017): Self-attention mechanism. BERT (2018), GPT series (2018-2024), T5 (2019).

Key ML Concepts:
- Bias-Variance Tradeoff: High bias = underfitting, high variance = overfitting.
- Cross-Validation: k-fold CV provides robust performance estimates.
- Regularization: L1 (Lasso), L2 (Ridge), Dropout.
- Gradient Descent: Batch, Mini-batch, Stochastic. Adam optimizer adapts learning rates.
- Evaluation Metrics: Accuracy, Precision, Recall, F1-Score, AUC-ROC, RMSE, MAE.""",
    },
    {
        "id": "economics",
        "title": "Economics — Core Principles and Systems",
        "content": """ECONOMICS — FUNDAMENTAL PRINCIPLES AND SYSTEMS

Economics is the social science studying production, distribution, and consumption of goods and services.

Supply and Demand: The Law of Demand states that as price increases, quantity demanded decreases. The Law of Supply states that as price increases, quantity supplied increases. Market equilibrium occurs where supply equals demand. Price elasticity of demand (PED) measures responsiveness.

Gross Domestic Product (GDP): The total monetary value of all finished goods and services produced within a country's borders. GDP can be measured three ways: expenditure (C + I + G + (X-M)), income, or production approach. The United States had a GDP of approximately $25.5 trillion in 2022.

Inflation: A sustained increase in the general price level. The Consumer Price Index (CPI) measures inflation. The Federal Reserve targets 2% annual inflation. Hyperinflation occurred in Zimbabwe (2008), Weimar Germany (1923), and Venezuela (2018).

Monetary Policy: Central banks control money supply and interest rates. Tools include open market operations, reserve requirements, discount rate, and quantitative easing.

Fiscal Policy: Government use of spending and taxation. Expansionary policy stimulates during recessions. Contractionary policy cools overheating economies. The fiscal multiplier measures total economic impact per dollar of government spending.

International Trade: Countries trade based on comparative advantage (David Ricardo, 1817). The WTO has 164 member nations. The US trade deficit was approximately $948 billion in 2022.

Market Structures: Perfect competition, monopolistic competition, oligopoly, monopoly. The Herfindahl-Hirschman Index (HHI) measures market concentration.

Banking and Finance: Fractional reserve banking allows banks to lend out a portion of deposits. The money multiplier = 1/reserve requirement. An inverted yield curve has predicted every US recession since 1955. The 2008 Global Financial Crisis was triggered by subprime mortgage defaults.""",
    },
]

# 50 QA pairs — 10 per document, with ground truth
BENCHMARK_QA_PAIRS: List[Dict[str, str]] = [
    # --- Solar System (10) ---
    {"doc_id": "solar_system", "question": "What is the diameter of Mercury and how long is its orbital period?",
     "ground_truth": "Mercury has a diameter of 4,879 km and completes one orbit around the Sun in 88 Earth days."},
    {"doc_id": "solar_system", "question": "Why is Venus hotter than Mercury despite being farther from the Sun?",
     "ground_truth": "Venus is hotter due to a runaway greenhouse effect from its thick atmosphere of carbon dioxide, reaching surface temperatures of about 465°C."},
    {"doc_id": "solar_system", "question": "What causes seasons on Earth?",
     "ground_truth": "Earth's axial tilt of 23.5 degrees causes seasons."},
    {"doc_id": "solar_system", "question": "How tall is Olympus Mons compared to Mount Everest?",
     "ground_truth": "Olympus Mons stands 21.9 km tall, nearly 3 times the height of Mount Everest."},
    {"doc_id": "solar_system", "question": "How many moons does Jupiter have and what are the Galilean moons?",
     "ground_truth": "Jupiter has at least 95 known moons. The four Galilean moons are Io, Europa, Ganymede, and Callisto."},
    {"doc_id": "solar_system", "question": "Why would Saturn float in water?",
     "ground_truth": "Saturn's density is less than water, so it would float if placed in a sufficiently large body of water."},
    {"doc_id": "solar_system", "question": "Compare the temperatures of Venus and Mercury.",
     "ground_truth": "Venus has surface temperatures of about 465°C due to greenhouse effect. Mercury ranges from -180°C at night to 430°C during the day. Venus is hotter despite being farther from the Sun."},
    {"doc_id": "solar_system", "question": "Who discovered Uranus and when?",
     "ground_truth": "Uranus was discovered by William Herschel in 1781 using a telescope."},
    {"doc_id": "solar_system", "question": "What is special about Neptune's moon Triton?",
     "ground_truth": "Triton orbits Neptune in the opposite direction (retrograde), suggesting it was captured from the Kuiper Belt. It is Neptune's largest moon."},
    {"doc_id": "solar_system", "question": "When was Pluto reclassified and how many moons does it have?",
     "ground_truth": "Pluto was reclassified as a dwarf planet in 2006 by the IAU. It has five known moons: Charon, Nix, Hydra, Kerberos, and Styx."},
    # --- World War II (10) ---
    {"doc_id": "world_war_2", "question": "When did World War II begin and what triggered it?",
     "ground_truth": "World War II began on September 1, 1939, when Nazi Germany invaded Poland."},
    {"doc_id": "world_war_2", "question": "What role did radar play in the Battle of Britain?",
     "ground_truth": "The RAF's use of radar technology proved decisive in the Battle of Britain, helping defend against the German Luftwaffe despite being outnumbered."},
    {"doc_id": "world_war_2", "question": "What happened at the Battle of Stalingrad?",
     "ground_truth": "The Battle of Stalingrad (August 1942 - February 1943) was a turning point. The Soviet victory cost Germany approximately 800,000 casualties and marked the beginning of the German retreat."},
    {"doc_id": "world_war_2", "question": "How many Americans were killed in the Pearl Harbor attack?",
     "ground_truth": "The Pearl Harbor attack killed 2,403 Americans."},
    {"doc_id": "world_war_2", "question": "How many troops landed on D-Day and what were the beach names?",
     "ground_truth": "Over 156,000 Allied troops landed on five beaches: Utah, Omaha, Gold, Juno, and Sword."},
    {"doc_id": "world_war_2", "question": "What was the Holocaust?",
     "ground_truth": "The Holocaust was the systematic, state-sponsored persecution and murder of six million Jews by the Nazi regime."},
    {"doc_id": "world_war_2", "question": "When did Hitler die and how?",
     "ground_truth": "Hitler committed suicide in his bunker in Berlin on April 30, 1945."},
    {"doc_id": "world_war_2", "question": "What were the immediate casualties of the Hiroshima and Nagasaki bombings?",
     "ground_truth": "Hiroshima: approximately 80,000 killed immediately (August 6). Nagasaki: approximately 40,000 killed immediately (August 9)."},
    {"doc_id": "world_war_2", "question": "What was the Marshall Plan?",
     "ground_truth": "The Marshall Plan (1948) provided over $13 billion (approximately $150 billion in 2023 dollars) in economic aid to rebuild Western European economies."},
    {"doc_id": "world_war_2", "question": "Explain how the 2008 financial crisis led to bank regulation changes.",
     "ground_truth": "The 2008 Global Financial Crisis was triggered by subprime mortgage defaults, causing bank failures including Lehman Brothers."},
    # --- Human Biology (10) ---
    {"doc_id": "human_biology", "question": "How many chambers does the human heart have and what are they?",
     "ground_truth": "The heart has four chambers: right atrium, right ventricle, left atrium, and left ventricle."},
    {"doc_id": "human_biology", "question": "How long do red blood cells live?",
     "ground_truth": "Red blood cells live for about 120 days."},
    {"doc_id": "human_biology", "question": "How many alveoli are in the lungs and what is their surface area?",
     "ground_truth": "The lungs contain approximately 300 million alveoli, providing a surface area of about 70 square meters."},
    {"doc_id": "human_biology", "question": "How many neurons are in the human brain?",
     "ground_truth": "The human brain contains approximately 86 billion neurons."},
    {"doc_id": "human_biology", "question": "What percentage of body oxygen does the brain use?",
     "ground_truth": "The brain uses 20% of the body's oxygen despite being only 2% of body weight."},
    {"doc_id": "human_biology", "question": "How long is the human digestive tract?",
     "ground_truth": "The digestive tract is approximately 9 meters (30 feet) long from mouth to anus."},
    {"doc_id": "human_biology", "question": "How many bones does an adult human have?",
     "ground_truth": "The adult human skeleton has 206 bones."},
    {"doc_id": "human_biology", "question": "What is the smallest bone in the human body?",
     "ground_truth": "The stapes in the middle ear is the smallest bone, only 3 mm long."},
    {"doc_id": "human_biology", "question": "What are the five classes of antibodies?",
     "ground_truth": "Antibodies (immunoglobulins) come in five classes: IgG, IgA, IgM, IgD, and IgE."},
    {"doc_id": "human_biology", "question": "How does Earth's magnetic field protect it from solar wind?",
     "ground_truth": "Earth's magnetic field, generated by its liquid iron outer core, protects the planet from solar wind."},
    # --- Machine Learning (10) ---
    {"doc_id": "machine_learning", "question": "Who coined the term 'machine learning' and when?",
     "ground_truth": "The term Machine Learning was coined by Arthur Samuel in 1959."},
    {"doc_id": "machine_learning", "question": "What does CNN stand for in deep learning?",
     "ground_truth": "CNN stands for Convolutional Neural Networks, specialized for image processing."},
    {"doc_id": "machine_learning", "question": "What are the differences between CNN and RNN?",
     "ground_truth": "CNNs are specialized for image processing with convolutional and pooling layers. RNNs process sequential data and use LSTM to solve vanishing gradient problem."},
    {"doc_id": "machine_learning", "question": "What is the bias-variance tradeoff?",
     "ground_truth": "High bias = underfitting, high variance = overfitting. Goal is to minimize total error (bias² + variance + irreducible noise)."},
    {"doc_id": "machine_learning", "question": "What year was the Transformer architecture introduced?",
     "ground_truth": "Transformers were introduced in 2017 with the 'Attention Is All You Need' paper."},
    {"doc_id": "machine_learning", "question": "What is the purpose of dropout in neural networks?",
     "ground_truth": "Dropout randomly zeroes neurons (typically 20-50%) to prevent neural network overfitting. It is a regularization technique."},
    {"doc_id": "machine_learning", "question": "What is the difference between supervised and unsupervised learning?",
     "ground_truth": "Supervised learning uses labeled training data to learn input-output mappings. Unsupervised learning finds patterns in unlabeled data."},
    {"doc_id": "machine_learning", "question": "What algorithms are used for clustering?",
     "ground_truth": "K-Means Clustering, DBSCAN (density-based), and PCA (dimensionality reduction) are common unsupervised learning approaches."},
    {"doc_id": "machine_learning", "question": "What is the Adam optimizer?",
     "ground_truth": "Adam optimizer (2014) adapts learning rates per parameter. It is used in gradient descent optimization."},
    {"doc_id": "machine_learning", "question": "What is Random Forest and how does it reduce overfitting?",
     "ground_truth": "Random Forest is an ensemble of decision trees using bagging (bootstrap aggregating). It typically uses 100-500 trees and reduces overfitting compared to single trees."},
    # --- Economics (10) ---
    {"doc_id": "economics", "question": "What is the definition of GDP?",
     "ground_truth": "GDP is the total monetary value of all finished goods and services produced within a country's borders in a specific time period."},
    {"doc_id": "economics", "question": "What was US GDP in 2022?",
     "ground_truth": "The United States had a GDP of approximately $25.5 trillion in 2022."},
    {"doc_id": "economics", "question": "What inflation rate does the Federal Reserve target?",
     "ground_truth": "The Federal Reserve targets 2% annual inflation."},
    {"doc_id": "economics", "question": "What is hyperinflation and where has it occurred?",
     "ground_truth": "Hyperinflation is typically defined as >50% per month. It occurred in Zimbabwe (2008), Weimar Germany (1923), and Venezuela (2018)."},
    {"doc_id": "economics", "question": "Compare fiscal and monetary policy.",
     "ground_truth": "Fiscal policy is government spending and taxation. Monetary policy is central bank control of money supply and interest rates. Fiscal policy tools include spending and taxes. Monetary policy tools include open market operations, reserve requirements, and interest rates."},
    {"doc_id": "economics", "question": "What is the Herfindahl-Hirschman Index?",
     "ground_truth": "The HHI measures market concentration: <1,500 = competitive, 1,500-2,500 = moderately concentrated, >2,500 = highly concentrated."},
    {"doc_id": "economics", "question": "What is fractional reserve banking?",
     "ground_truth": "Fractional reserve banking allows banks to lend out a portion of deposits. The money multiplier = 1/reserve requirement."},
    {"doc_id": "economics", "question": "What triggered the 2008 Global Financial Crisis?",
     "ground_truth": "The 2008 Global Financial Crisis was triggered by subprime mortgage defaults, causing bank failures including Lehman Brothers."},
    {"doc_id": "economics", "question": "Who developed the theory of comparative advantage?",
     "ground_truth": "Comparative advantage was developed by David Ricardo in 1817."},
    {"doc_id": "economics", "question": "What does an inverted yield curve predict?",
     "ground_truth": "An inverted yield curve (short-term rates exceeding long-term) has predicted every US recession since 1955 with one false positive."},
]


# ---------------------------------------------------------------------------
# Keyword overlap scorer (fast heuristic, no LLM needed)
# ---------------------------------------------------------------------------
STOPWORDS = {
    "the", "a", "an", "is", "are", "was", "were", "of", "in", "to", "and",
    "for", "it", "on", "at", "by", "with", "as", "that", "this", "from",
    "or", "its", "has", "had", "be", "not", "but", "which", "who", "what",
    "how", "when", "where", "why", "do", "does", "did", "can", "could",
}


def keyword_overlap(answer: str, ground_truth: str) -> float:
    """Compute keyword overlap between answer and ground truth."""
    gt_words = set(ground_truth.lower().split()) - STOPWORDS
    ans_words = set(answer.lower().split())
    if not gt_words:
        return 0.0
    return len(gt_words & ans_words) / len(gt_words)


# ---------------------------------------------------------------------------
# Strategy Ablation Agent
# ---------------------------------------------------------------------------

class StrategyAblationAgent:
    def __init__(
        self,
        base_url: str,
        env: str,
        max_queries: int = 50,
        run_ragas: bool = False,
        evaluator: str = "openai",
    ):
        self.base_url = base_url.rstrip("/")
        self.env = env
        self.max_queries = min(max_queries, len(BENCHMARK_QA_PAIRS))
        self.run_ragas = run_ragas
        self.evaluator = evaluator
        self.session = requests.Session()
        self.token: Optional[str] = None
        self.uid = uuid.uuid4().hex
        self.doc_id_map: Dict[str, str] = {}
        self.results: List[Dict] = []
        self.email = "test@example.com"
        self.password = "CHANGE_ME"
        self._token_lock = threading.Lock()

        # Per-strategy results: strategy -> list of sample dicts
        self.strategy_results: Dict[str, List[Dict]] = {s: [] for s in STRATEGIES}
        # Unique run IDs per strategy to bust DB cache (strategy not in cache key)
        self._strategy_run_ids = {s: uuid.uuid4().hex[:6] for s in STRATEGIES}
        # Track which docs we uploaded (vs found existing) — only cleanup ours
        self._uploaded_doc_ids: set = set()

    # ------------------------------------------------------------------
    # Auth
    # ------------------------------------------------------------------

    def authenticate(self):
        print(f"\n{SEPARATOR}\n  STEP 0: AUTHENTICATION\n{SEPARATOR}")
        resp = self.session.post(f"{self.base_url}/api/v1/auth/login", json={
            "username": self.email, "email": self.email, "password": self.password,
        })
        if resp.status_code != 200:
            self._proof("Auth.Login", "FAIL", f"HTTP {resp.status_code}", resp.text)
            sys.exit(1)

        data = resp.json()
        self.token = data["access_token"]
        self.session.headers.update({"Authorization": f"Bearer {self.token}"})

        me = self.session.get(f"{self.base_url}/api/v1/auth/me").json()
        self.user_id = me["id"]
        self.org_id = me.get("org_id") or me.get("current_org_id")
        self.session.headers.update({"X-User-Id": self.user_id, "X-Org-Id": self.org_id})

        self._proof("Auth.Login", "PASS", f"Logged in as {self.email}")

    def _refresh_token(self):
        with self._token_lock:
            try:
                resp = self.session.post(f"{self.base_url}/api/v1/auth/login", json={
                    "username": self.email, "email": self.email, "password": self.password,
                })
                if resp.status_code == 200:
                    self.token = resp.json()["access_token"]
                    self.session.headers["Authorization"] = f"Bearer {self.token}"
            except Exception as e:
                log.warning(f"Token refresh failed: {e}")

    def _proof(self, step: str, status: str, summary: str, data: Any = None):
        icon = {"PASS": "✅", "FAIL": "❌", "WARN": "⚠️", "INFO": "📋"}.get(status, "❓")
        entry = {"step": step, "status": status, "summary": summary, "data": data, "ts": datetime.now().isoformat()}
        self.results.append(entry)
        print(f"\n{SEPARATOR}")
        print(f"{icon}  [{status}] {step}")
        print(f"   {summary}")
        if data is not None:
            print(f"{THIN_SEP}")
            proof_str = pretty(data)
            for line in proof_str.split("\n")[:20]:
                print(f"   {line}")
        print(SEPARATOR)

    # ------------------------------------------------------------------
    # Upload docs
    # ------------------------------------------------------------------

    def upload_documents(self):
        print(f"\n{SEPARATOR}\n  STEP 1: UPLOADING {len(BENCHMARK_DOCUMENTS)} DOCUMENTS\n{SEPARATOR}")

        # Check for existing docs first (avoid 422 on re-upload)
        # Existing docs may have titles like "ragas_benchmark_solar_system_abc123"
        try:
            resp = self.session.get(f"{self.base_url}/api/v1/documents", timeout=30)
            if resp.status_code == 200:
                existing = resp.json()
                docs_list = existing if isinstance(existing, list) else existing.get("documents", existing.get("items", []))
                for edoc in docs_list:
                    title = edoc.get("title", "")
                    doc_id = edoc.get("id", "")
                    status = edoc.get("status", "")
                    if status != "completed":
                        continue
                    for bdoc in BENCHMARK_DOCUMENTS:
                        # Match by exact title OR by logical ID in title
                        if bdoc["id"] not in self.doc_id_map and (
                            bdoc["title"] == title or bdoc["id"] in title
                        ):
                            self.doc_id_map[bdoc["id"]] = doc_id
                            log.info(f"  Found existing {bdoc['id']} → {doc_id[:8]} ({title[:40]})")
        except Exception as e:
            log.warning(f"  Existing doc check failed: {e}")

        # Upload missing docs
        for doc in BENCHMARK_DOCUMENTS:
            if doc["id"] in self.doc_id_map:
                continue
            try:
                resp = self.session.post(
                    f"{self.base_url}/api/v1/documents",
                    files={"file": (f"{doc['id']}.txt", doc["content"].encode(), "text/plain")},
                    data={"title": doc["title"]},
                    timeout=60,
                )
                if resp.status_code in (200, 201):
                    doc_id = resp.json()["id"]
                    self.doc_id_map[doc["id"]] = doc_id
                    self._uploaded_doc_ids.add(doc_id)
                    log.info(f"  Uploaded {doc['id']} → {doc_id[:8]}")
                else:
                    log.warning(f"  Upload {doc['id']} failed: HTTP {resp.status_code}")
            except Exception as e:
                log.warning(f"  Upload {doc['id']} failed: {e}")

        self._proof("Upload", "PASS", f"Mapped {len(self.doc_id_map)}/{len(BENCHMARK_DOCUMENTS)} documents")

        # Wait for processing
        self._wait_for_processing()

    def _wait_for_processing(self, timeout: int = 120):
        """Wait for all documents to reach 'completed' status."""
        pending = set(self.doc_id_map.values())
        start = time.time()
        while pending and (time.time() - start) < timeout:
            time.sleep(3)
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

        if pending:
            log.warning(f"  {len(pending)} documents still pending after {timeout}s")

    # ------------------------------------------------------------------
    # Clear cache
    # ------------------------------------------------------------------

    def clear_cache(self):
        print(f"\n{SEPARATOR}\n  CLEARING SEMANTIC CACHE\n{SEPARATOR}")
        try:
            resp = self.session.delete(f"{self.base_url}/api/v1/rag/cache")
            log.info(f"  Cache clear: HTTP {resp.status_code}")
        except Exception as e:
            log.warning(f"  Cache clear failed: {e}")

    # ------------------------------------------------------------------
    # Execute single query with a forced strategy
    # ------------------------------------------------------------------

    def _execute_query(
        self, qa: Dict, strategy: str, query_idx: int, total: int,
    ) -> Dict:
        """Execute a single RAG query with a specific strategy. Returns sample dict."""
        question = qa["question"]
        ground_truth = qa["ground_truth"]
        doc_logical_id = qa["doc_id"]
        target_doc_id = self.doc_id_map.get(doc_logical_id)
        query_doc_ids = [target_doc_id] if target_doc_id else list(self.doc_id_map.values())

        # DB cache key = sha256(org_id|query|doc_ids) — strategy NOT included.
        # Until backend fix is deployed (clear_semantic_cache now clears DB too),
        # append a unique run ID per strategy to avoid cross-strategy cache hits.
        effective_query = f"{question} (run:{self._strategy_run_ids[strategy]})"

        for attempt in range(3):
            t0 = time.time()
            try:
                resp = self.session.post(
                    f"{self.base_url}/api/v1/rag/query",
                    json={
                        "query": effective_query,
                        "document_ids": query_doc_ids,
                        "top_k": 10,
                        "rerank": True,
                        "strategy": strategy,
                        "include_citations": True,
                        "include_confidence": True,
                        "include_debug": True,
                        "temperature": 0.3,
                        "max_tokens": 1000,
                        "model": "llama-3.3-70b-versatile",
                    },
                    timeout=120,
                )
                latency_ms = (time.time() - t0) * 1000

                if resp.status_code == 401:
                    self._refresh_token()
                    continue
                if resp.status_code == 429 or resp.status_code >= 500:
                    if attempt < 2:
                        time.sleep(2 ** attempt + random.uniform(0, 1))
                        continue

                if resp.status_code not in (200, 201):
                    return self._error_sample(question, ground_truth, doc_logical_id,
                                              strategy, f"HTTP_{resp.status_code}", latency_ms)

                data = resp.json()
                debug = data.get("debug") or {}

                return {
                    "question": question,
                    "ground_truth": ground_truth,
                    "doc_id": doc_logical_id,
                    "strategy_requested": strategy,
                    "strategy_used": data.get("strategy_used", strategy),
                    "answer": data.get("response", ""),
                    "contexts": data.get("retrieved_contexts", []),
                    "status": "OK",
                    # Quality metrics
                    "confidence": data.get("confidence_score"),
                    "citations_count": len(data.get("citations", [])),
                    "chunks_retrieved": data.get("chunks_retrieved", 0),
                    "tokens_used": data.get("tokens_used", 0),
                    "model_used": data.get("model_used", "unknown"),
                    # Timing breakdown (ms)
                    "latency_total_ms": latency_ms,
                    "latency_retrieval_ms": debug.get("retrieval_ms"),
                    "latency_synthesis_ms": debug.get("synthesis_ms"),
                    "latency_strategy_ms": debug.get("strategy_ms"),
                    "latency_guard_ms": debug.get("guard_ms"),
                    "latency_spell_ms": debug.get("spell_ms"),
                    "latency_rewrite_ms": debug.get("rewrite_ms"),
                    "latency_route_ms": debug.get("route_ms"),
                    "latency_optimization_ms": debug.get("optimization_ms"),
                    "latency_guardrail_ms": debug.get("guardrail_ms"),
                    "latency_citation_ms": debug.get("citation_ms"),
                    "latency_total_pipeline_ms": debug.get("total_ms"),
                    # Retrieval detail
                    "retrieval_reranked": debug.get("retrieval_reranked"),
                    "context_chunks_count": debug.get("context_chunks_count"),
                    "query_variants_count": debug.get("query_variants_count"),
                    "optimization_used": debug.get("optimization_used"),
                    "routing_complexity": debug.get("routing_complexity"),
                    "context_tokens": debug.get("context_tokens"),
                    "tokens_input": debug.get("tokens_input"),
                    "tokens_output": debug.get("tokens_output"),
                }

            except requests.exceptions.Timeout:
                if attempt < 2:
                    continue
                return self._error_sample(question, ground_truth, doc_logical_id,
                                          strategy, "TIMEOUT", 120000)
            except Exception as e:
                if attempt < 2:
                    time.sleep(2 ** attempt)
                    continue
                return self._error_sample(question, ground_truth, doc_logical_id,
                                          strategy, "ERROR", 0)

        return self._error_sample(question, ground_truth, doc_logical_id,
                                  strategy, "MAX_RETRIES", 0)

    @staticmethod
    def _error_sample(question, ground_truth, doc_id, strategy, status, latency_ms):
        return {
            "question": question, "ground_truth": ground_truth, "doc_id": doc_id,
            "strategy_requested": strategy, "strategy_used": strategy,
            "answer": "", "contexts": [], "status": status,
            "latency_total_ms": latency_ms,
        }

    # ------------------------------------------------------------------
    # Run all strategies
    # ------------------------------------------------------------------

    def run_ablation(self):
        """Run every query through all 3 strategies sequentially."""
        qa_pairs = BENCHMARK_QA_PAIRS[:self.max_queries]
        total = len(qa_pairs)

        print(f"\n{'#'*72}")
        print(f"  STRATEGY ABLATION: {total} queries × {len(STRATEGIES)} strategies = {total * len(STRATEGIES)} calls")
        print(f"{'#'*72}")

        for strategy in STRATEGIES:
            print(f"\n{SEPARATOR}")
            print(f"  STRATEGY: {strategy.upper()}")
            print(f"  Running {total} queries...")
            print(SEPARATOR)

            # Clear cache before each strategy run for fair comparison
            self.clear_cache()

            for i, qa in enumerate(qa_pairs, 1):
                sample = self._execute_query(qa, strategy, i, total)
                self.strategy_results[strategy].append(sample)

                # Live progress
                if sample["status"] == "OK":
                    overlap = keyword_overlap(sample["answer"], sample["ground_truth"])
                    lat = round(sample["latency_total_ms"])
                    strat_ms = sample.get("latency_strategy_ms") or 0
                    retr_ms = sample.get("latency_retrieval_ms") or 0
                    synth_ms = sample.get("latency_synthesis_ms") or 0
                    chunks = sample.get("context_chunks_count") or sample.get("chunks_retrieved", 0)
                    icon = "🟢" if overlap >= 0.5 else ("🟡" if overlap >= 0.2 else "🔴")

                    print(f"  {icon} {i}/{total}  {lat:>5}ms  strat={strat_ms:>5.0f}ms  "
                          f"retr={retr_ms:>5.0f}ms  synth={synth_ms:>5.0f}ms  "
                          f"chunks={chunks}  overlap={overlap:.0%}  "
                          f"Q: {qa['question'][:50]}")
                else:
                    print(f"  ❌ {i}/{total}  [{sample['status']}]  Q: {qa['question'][:50]}")

    # ------------------------------------------------------------------
    # Analyze results
    # ------------------------------------------------------------------

    def analyze(self) -> Dict[str, Any]:
        """Compute per-strategy metrics and head-to-head comparison."""
        analysis: Dict[str, Any] = {"strategies": {}, "head_to_head": [], "per_query": []}

        # Per-strategy aggregates
        for strategy in STRATEGIES:
            samples = self.strategy_results[strategy]
            ok = [s for s in samples if s["status"] == "OK"]
            if not ok:
                analysis["strategies"][strategy] = {"success_rate": 0, "count": len(samples)}
                continue

            overlaps = [keyword_overlap(s["answer"], s["ground_truth"]) for s in ok]
            latencies = [s["latency_total_ms"] for s in ok]
            strategy_ms = [s.get("latency_strategy_ms") or 0 for s in ok]
            retrieval_ms = [s.get("latency_retrieval_ms") or 0 for s in ok]
            synthesis_ms = [s.get("latency_synthesis_ms") or 0 for s in ok]
            chunks = [s.get("context_chunks_count") or s.get("chunks_retrieved", 0) for s in ok]
            citations = [s.get("citations_count", 0) for s in ok]
            confidences = [s.get("confidence") or 0 for s in ok]
            tokens_in = [s.get("tokens_input") or 0 for s in ok]
            tokens_out = [s.get("tokens_output") or 0 for s in ok]
            variants = [s.get("query_variants_count") or 0 for s in ok]

            # Check if strategy was actually honored
            overridden = sum(1 for s in ok if s.get("strategy_used") != s.get("strategy_requested"))

            analysis["strategies"][strategy] = {
                "count": len(samples),
                "success": len(ok),
                "success_rate": round(len(ok) / len(samples), 3),
                "overridden_count": overridden,
                # Quality
                "avg_keyword_overlap": round(sum(overlaps) / len(overlaps), 4),
                "median_keyword_overlap": round(sorted(overlaps)[len(overlaps) // 2], 4),
                "avg_confidence": round(sum(confidences) / len(confidences), 4),
                "avg_citations": round(sum(citations) / len(citations), 2),
                # Timing
                "avg_latency_ms": round(sum(latencies) / len(latencies), 0),
                "median_latency_ms": round(sorted(latencies)[len(latencies) // 2], 0),
                "p95_latency_ms": round(sorted(latencies)[int(len(latencies) * 0.95)], 0),
                "min_latency_ms": round(min(latencies), 0),
                "max_latency_ms": round(max(latencies), 0),
                # Timing breakdown
                "avg_strategy_ms": round(sum(strategy_ms) / len(strategy_ms), 0),
                "avg_retrieval_ms": round(sum(retrieval_ms) / len(retrieval_ms), 0),
                "avg_synthesis_ms": round(sum(synthesis_ms) / len(synthesis_ms), 0),
                # Cost
                "avg_chunks": round(sum(chunks) / len(chunks), 1),
                "avg_tokens_input": round(sum(tokens_in) / len(tokens_in), 0),
                "avg_tokens_output": round(sum(tokens_out) / len(tokens_out), 0),
                "avg_query_variants": round(sum(variants) / len(variants), 1),
            }

        # Per-query head-to-head comparison
        qa_pairs = BENCHMARK_QA_PAIRS[:self.max_queries]
        for i, qa in enumerate(qa_pairs):
            row = {
                "question": qa["question"],
                "doc_id": qa["doc_id"],
                "ground_truth": qa["ground_truth"][:80],
            }
            best_strategy = None
            best_overlap = -1
            for strategy in STRATEGIES:
                samples = self.strategy_results[strategy]
                if i < len(samples) and samples[i]["status"] == "OK":
                    s = samples[i]
                    overlap = keyword_overlap(s["answer"], s["ground_truth"])
                    row[f"{strategy}_overlap"] = round(overlap, 3)
                    row[f"{strategy}_latency_ms"] = round(s["latency_total_ms"])
                    row[f"{strategy}_strategy_ms"] = round(s.get("latency_strategy_ms") or 0)
                    row[f"{strategy}_chunks"] = s.get("context_chunks_count") or s.get("chunks_retrieved", 0)
                    row[f"{strategy}_used"] = s.get("strategy_used", strategy)
                    if overlap > best_overlap:
                        best_overlap = overlap
                        best_strategy = strategy
                else:
                    row[f"{strategy}_overlap"] = None
                    row[f"{strategy}_latency_ms"] = None

            row["best_strategy"] = best_strategy
            row["best_overlap"] = round(best_overlap, 3) if best_overlap >= 0 else None
            analysis["per_query"].append(row)

        # Win counts: how many queries each strategy wins
        wins = {s: 0 for s in STRATEGIES}
        ties = 0
        for row in analysis["per_query"]:
            overlaps_by_strat = {}
            for s in STRATEGIES:
                v = row.get(f"{s}_overlap")
                if v is not None:
                    overlaps_by_strat[s] = v
            if not overlaps_by_strat:
                continue
            max_val = max(overlaps_by_strat.values())
            winners = [s for s, v in overlaps_by_strat.items() if abs(v - max_val) < 0.01]
            if len(winners) > 1:
                ties += 1
            else:
                wins[winners[0]] += 1

        analysis["wins"] = wins
        analysis["ties"] = ties

        # Latency comparison: sub_question vs multi_hop
        sq_stats = analysis["strategies"].get("sub_question", {})
        mh_stats = analysis["strategies"].get("multi_hop", {})
        if sq_stats.get("avg_latency_ms") and mh_stats.get("avg_latency_ms"):
            diff = mh_stats["avg_latency_ms"] - sq_stats["avg_latency_ms"]
            analysis["latency_diff_multi_hop_vs_sub_question_ms"] = round(diff, 0)

        return analysis

    # ------------------------------------------------------------------
    # Optional RAGAS evaluation
    # ------------------------------------------------------------------

    def run_ragas_evaluation(self, analysis: Dict) -> Dict:
        """Run RAGAS on each strategy's results (optional)."""
        if not self.run_ragas:
            return {}
        if not RAGAS_AVAILABLE:
            log.warning("RAGAS not installed, skipping evaluation")
            return {}

        if self.evaluator == "groq":
            if not GROQ_AVAILABLE or not os.getenv("GROQ_API_KEY"):
                log.warning("Groq not available for RAGAS evaluation")
                return {}
            llm = ChatGroq(model="llama-3.3-70b-versatile", api_key=os.getenv("GROQ_API_KEY"),
                           request_timeout=60, max_retries=3)
        else:
            if not LANGCHAIN_AVAILABLE or not os.getenv("OPENAI_API_KEY"):
                log.warning("OpenAI not available for RAGAS evaluation")
                return {}
            llm = ChatOpenAI(model="gpt-4o-mini", api_key=os.getenv("OPENAI_API_KEY"),
                             request_timeout=60, max_retries=3)

        metrics = [
            Faithfulness(llm=llm),
            LLMContextPrecisionWithReference(llm=llm),
            LLMContextRecall(llm=llm),
        ]

        ragas_scores: Dict[str, Dict[str, float]] = {}
        for strategy in STRATEGIES:
            samples = self.strategy_results[strategy]
            ok = [s for s in samples if s["status"] == "OK" and s["answer"]]
            if not ok:
                continue

            print(f"\n  Evaluating {strategy} ({len(ok)} samples)...")

            ragas_samples = [
                SingleTurnSample(
                    user_input=s["question"],
                    response=s["answer"],
                    retrieved_contexts=s["contexts"] if s["contexts"] else ["No context"],
                    reference=s["ground_truth"],
                )
                for s in ok
            ]

            try:
                result = evaluate(dataset=EvaluationDataset(samples=ragas_samples), metrics=metrics)
                df = result.to_pandas()
                score_cols = [c for c in df.columns
                              if c not in ("user_input", "response", "retrieved_contexts", "reference")]
                scores = {}
                for col in score_cols:
                    vals = df[col].dropna()
                    if len(vals) > 0:
                        scores[col] = round(float(vals.mean()), 4)
                ragas_scores[strategy] = scores
                print(f"  {strategy}: {scores}")
            except Exception as e:
                log.warning(f"  RAGAS evaluation failed for {strategy}: {e}")
                ragas_scores[strategy] = {"error": str(e)}

            # Pause between strategy evaluations
            time.sleep(5)

        analysis["ragas_scores"] = ragas_scores
        return ragas_scores

    # ------------------------------------------------------------------
    # Report
    # ------------------------------------------------------------------

    def generate_report(self, analysis: Dict, elapsed_s: float):
        """Generate HTML and JSON reports."""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        # --- Console summary ---
        print(f"\n{'#'*72}")
        print(f"  STRATEGY ABLATION RESULTS")
        print(f"{'#'*72}")
        print(f"\n  {'Strategy':<15} {'Overlap':>8} {'Latency':>10} {'Strat ms':>10} {'Retr ms':>10} {'Synth ms':>10} {'Chunks':>7} {'Variants':>9} {'Wins':>5}")
        print(f"  {'-'*15} {'-'*8} {'-'*10} {'-'*10} {'-'*10} {'-'*10} {'-'*7} {'-'*9} {'-'*5}")

        for s in STRATEGIES:
            stats = analysis["strategies"].get(s, {})
            overlap = stats.get("avg_keyword_overlap", 0)
            lat = stats.get("avg_latency_ms", 0)
            strat = stats.get("avg_strategy_ms", 0)
            retr = stats.get("avg_retrieval_ms", 0)
            synth = stats.get("avg_synthesis_ms", 0)
            chunks = stats.get("avg_chunks", 0)
            variants = stats.get("avg_query_variants", 0)
            wins = analysis["wins"].get(s, 0)
            print(f"  {s:<15} {overlap:>7.1%} {lat:>9.0f}ms {strat:>9.0f}ms {retr:>9.0f}ms {synth:>9.0f}ms {chunks:>6.1f} {variants:>8.1f} {wins:>5}")

        print(f"\n  Ties: {analysis.get('ties', 0)}")
        if "latency_diff_multi_hop_vs_sub_question_ms" in analysis:
            print(f"  Latency diff (multi_hop vs sub_question): {analysis['latency_diff_multi_hop_vs_sub_question_ms']:+.0f}ms")

        # Per-query detail
        print(f"\n  {'#':>3} {'Question':40s} {'simple':>8} {'sub_q':>8} {'multi':>8} {'s_ms':>6} {'sq_ms':>6} {'mh_ms':>6} {'Best':>12}")
        print(f"  {'-'*3} {'-'*40} {'-'*8} {'-'*8} {'-'*8} {'-'*6} {'-'*6} {'-'*6} {'-'*12}")
        for i, row in enumerate(analysis["per_query"], 1):
            q = row["question"][:40]
            so = row.get("simple_overlap")
            sqo = row.get("sub_question_overlap")
            mho = row.get("multi_hop_overlap")
            sl = row.get("simple_latency_ms") or 0
            sql = row.get("sub_question_latency_ms") or 0
            mhl = row.get("multi_hop_latency_ms") or 0
            best = row.get("best_strategy", "?")
            print(f"  {i:>3} {q:40s} "
                  f"{so:>7.0%} " if so is not None else f"  {i:>3} {q:40s}    N/A ",
                  end="")
            # Simpler print
            pass

        # Actually, let's do a cleaner per-query table
        print(f"\n\n  PER-QUERY DETAIL (top differences):")
        diffs = []
        for row in analysis["per_query"]:
            overlaps = {}
            for s in STRATEGIES:
                v = row.get(f"{s}_overlap")
                if v is not None:
                    overlaps[s] = v
            if len(overlaps) == len(STRATEGIES):
                spread = max(overlaps.values()) - min(overlaps.values())
                diffs.append((spread, row))

        diffs.sort(key=lambda x: -x[0])
        print(f"  {'Question':45s} {'simple':>7} {'sub_q':>7} {'multi':>7} {'Best':>12} {'Spread':>7}")
        print(f"  {'-'*45} {'-'*7} {'-'*7} {'-'*7} {'-'*12} {'-'*7}")
        for spread, row in diffs[:20]:
            q = row["question"][:45]
            so = row.get("simple_overlap", 0)
            sqo = row.get("sub_question_overlap", 0)
            mho = row.get("multi_hop_overlap", 0)
            best = row.get("best_strategy", "?")
            print(f"  {q:45s} {so:>6.0%} {sqo:>6.0%} {mho:>6.0%} {best:>12} {spread:>6.0%}")

        # RAGAS scores if available
        if "ragas_scores" in analysis:
            print(f"\n  RAGAS SCORES:")
            for s in STRATEGIES:
                scores = analysis["ragas_scores"].get(s, {})
                if scores and "error" not in scores:
                    parts = [f"{k}={v:.3f}" for k, v in scores.items()]
                    print(f"  {s:15s}  {', '.join(parts)}")

        print(f"\n  Total time: {elapsed_s:.1f}s")
        print(f"{'#'*72}\n")

        # --- JSON ---
        json_path = f"strategy_ablation_{self.env}_{timestamp}.json"
        with open(json_path, "w") as f:
            json.dump({
                "analysis": analysis,
                "raw_results": {s: self.strategy_results[s] for s in STRATEGIES},
                "metadata": {
                    "env": self.env,
                    "base_url": self.base_url,
                    "uid": self.uid,
                    "timestamp": timestamp,
                    "queries": self.max_queries,
                    "strategies": STRATEGIES,
                    "elapsed_s": round(elapsed_s, 1),
                },
            }, f, indent=2, default=str)
        log.info(f"JSON report: {json_path}")

        # --- HTML ---
        try:
            builder = HTMLReportBuilder(
                title="Strategy Ablation Benchmark",
                env=self.env,
                base_url=self.base_url,
                uid=self.uid,
            )
            html_path = builder.build(
                results=self.results,
                output_prefix="strategy_ablation",
                duration_s=elapsed_s,
                extra_meta={
                    "queries": self.max_queries,
                    "strategies": STRATEGIES,
                    "analysis": analysis,
                },
            )
            log.info(f"HTML report: {html_path}")
        except Exception as e:
            log.warning(f"HTML report failed: {e}")

        # --- CSV per-query comparison ---
        csv_path = f"strategy_ablation_perquery_{self.env}_{timestamp}.csv"
        try:
            import csv
            fieldnames = ["question", "doc_id", "ground_truth"]
            for s in STRATEGIES:
                fieldnames.extend([
                    f"{s}_overlap", f"{s}_latency_ms", f"{s}_strategy_ms",
                    f"{s}_chunks", f"{s}_used",
                ])
            fieldnames.extend(["best_strategy", "best_overlap"])
            with open(csv_path, "w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
                writer.writeheader()
                for row in analysis["per_query"]:
                    writer.writerow(row)
            log.info(f"Per-query CSV: {csv_path}")
        except Exception as e:
            log.warning(f"CSV export failed: {e}")

    # ------------------------------------------------------------------
    # Cleanup
    # ------------------------------------------------------------------

    def cleanup(self):
        print(f"\n{SEPARATOR}\n  CLEANUP\n{SEPARATOR}")
        # Only delete docs we uploaded, not pre-existing ones
        if not self._uploaded_doc_ids:
            self._proof("Cleanup", "PASS", "No docs to clean up (all pre-existing)")
            return
        deleted = 0
        for doc_id in self._uploaded_doc_ids:
            try:
                resp = self.session.delete(f"{self.base_url}/api/v1/documents/{doc_id}")
                if resp.status_code in (200, 204):
                    deleted += 1
            except Exception:
                pass
        self._proof("Cleanup", "PASS", f"Deleted {deleted}/{len(self._uploaded_doc_ids)} uploaded documents")

    # ------------------------------------------------------------------
    # Run
    # ------------------------------------------------------------------

    def run(self):
        t0 = time.time()

        print(f"\n{'#'*72}")
        print(f"  LEEPI.AI — STRATEGY ABLATION BENCHMARK")
        print(f"  Environment: {self.env}")
        print(f"  Queries: {self.max_queries}")
        print(f"  Strategies: {', '.join(STRATEGIES)}")
        print(f"  Total API calls: {self.max_queries * len(STRATEGIES)}")
        print(f"  RAGAS evaluation: {self.run_ragas}")
        print(f"{'#'*72}")

        try:
            self.authenticate()
            self.upload_documents()
            self.run_ablation()
            analysis = self.analyze()
            self.run_ragas_evaluation(analysis)
            elapsed = time.time() - t0
            self.generate_report(analysis, elapsed)
        finally:
            self.cleanup()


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
    parser = argparse.ArgumentParser(description="Strategy Ablation Benchmark for Leepi.ai")
    parser.add_argument("--env", required=True, choices=["local", "docker", "prod"],
                        help="Target environment")
    parser.add_argument("--queries", type=int, default=50,
                        help="Number of queries to test (max 50, default: 50)")
    parser.add_argument("--ragas", action="store_true",
                        help="Run RAGAS evaluation on results (requires ragas + LLM API key)")
    parser.add_argument("--evaluator", choices=["openai", "groq"], default="openai",
                        help="RAGAS evaluator LLM (default: openai/gpt-4o-mini)")
    args = parser.parse_args()

    # Load env files
    project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    load_env_file(os.path.join(os.path.dirname(__file__), "..", ".env.test"))
    load_env_file(os.path.join(os.path.dirname(__file__), "..", ".env"))
    load_env_file(os.path.join(project_root, ".env"))

    base_url = resolve_base_url(args.env)
    agent = StrategyAblationAgent(
        base_url, args.env,
        max_queries=args.queries,
        run_ragas=args.ragas,
        evaluator=args.evaluator,
    )
    agent.run()


if __name__ == "__main__":
    main()
