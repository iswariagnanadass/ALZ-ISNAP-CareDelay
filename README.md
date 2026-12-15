# ISNAP — Full Pipeline (Discovery + LLM Extraction)

**Care-seeking-delay analysis of the ALZConnected corpus**

This project builds an end-to-end pipeline that identifies and characterizes care-seeking delay narratives in online dementia-caregiver forum posts. It combines keyword-based discovery, few-shot machine-learning screening (SetFit), and structured LLM extraction (Llama 3.1 8B via Ollama) to surface when and why families delay obtaining a dementia diagnosis — and maps every delay reason onto the SEIPS 2.0 human-factors framework and the Model of Pathways to Treatment.

---

## Table of Contents

1. [Data](#data)
2. [Pipeline Overview](#pipeline-overview)
3. [Requirements](#requirements)
4. [How to Run](#how-to-run)
5. [Output Files](#output-files)
6. [Validation](#validation)
7. [Key Results](#key-results)
8. [Theoretical Frameworks](#theoretical-frameworks)
9. [Repository Structure](#repository-structure)

---

## Data

- **Source:** ALZConnected online community (alzconnected.org) — a peer-support forum hosted by the Alzheimer's Association.
- **Volume:** 80,103 raw posts (10,046 original posts + 70,057 replies) from 6,361 unique users, spanning January 2021 to July 2026.
- **Format:** Individual JSON/JSONL files packaged in `raw_data.zip`.
- **Fields:** `post_id`, `user`, `date`, `text`, `type` (original_post / reply_post), `topic_url`, `category_group`, `category_name`, `author_rank`, `likes`, `comments`, `care_reactions`, `quoted_post_ids`, and others.

After cleaning (blank-text removal, deduplication of 22 cross-category duplicate post IDs, and language detection), the analysis subset contains **78,309 English-language posts** across seven caregiver cohorts.

---

## Pipeline Overview

| Step | Section | What It Does |
|------|---------|-------------|
| 0 | Setup | Import libraries, configure display/plot defaults |
| 1 | Load | Read all JSON/JSONL from `raw_data.zip` into a single DataFrame |
| 2 | Parse dates | Convert ISO-8601 timestamps, run data-quality checks |
| 3 | Clean | Drop blank-text posts, fill missing `author_rank` and `care_reactions_name` |
| 4 | Inspect labels | Examine distributions of `type`, `category_group`, `category_name`, `author_rank` |
| 5 | Cohort mapping | Map 12 forum categories → 7 analysis cohorts (Spouse, Parent, General, PWD, PWD_YoungerOnset, Bereaved, Long-Distance) + set-aside groups |
| 6 | Feature engineering | Add `word_count`, `char_count`, temporal features; create analysis subset `dfa` (English, in-scope cohorts) |
| 7 | Descriptive stats (Tier 1) | Posts per cohort, word-count distributions, author activity (power-law), engagement |
| 8 | Temporal analysis (Tier 2) | Monthly volume trends, posts-vs-users-vs-threads coverage, cohort-mix area chart, day-of-week/hour-of-day rhythm |
| 9 | Narrative-richness probe (Tier 3) | Theory-grounded keyword lexicon (symptom terms + care-seeking terms) to flag "journey-rich" candidate posts; language detection to exclude non-English |
| 10 | Save to Drive | Persist enriched DataFrames as Parquet |
| 11 | Ollama + Llama 3.1 8B | Install Ollama, pull the 8B model, verify GPU inference |
| 12 | LLM extraction | Structured prompt (Pathways to Treatment × SEIPS 2.0 schema) → JSON extraction per candidate post |
| — | Validation | Pilot coding (30 posts), enriched validation (55 posts) with two human coders; Cohen's kappa scoring |
| — | Prompt iteration | Revised prompt (v3) to improve kappa on care-seeking, delay, and interval |
| — | Few-shot ML (SetFit) | Train a SetFit classifier on ~140 labeled posts; 5-fold cross-validation; threshold sweep for high recall |
| — | Union candidate list | Combine keyword-flagged + ML-flagged originals (union = 3,450 candidates) |
| — | Full LLM run | Extract all 3,450 union candidates with the v3 prompt |
| — | Results | Stage-distribution, SEIPS-factor, and stage×factor visualizations |
| — | Reply check | Sample 300 replies to estimate care-seeking prevalence (~3%) |

---

## Requirements

The notebook is designed for **Google Colab with a GPU runtime** (T4 or better).

### Python packages

```
pandas, numpy, matplotlib, scikit-learn, langdetect, ollama, setfit, datasets
```

### System dependencies (installed in-notebook)

```
ollama (LLM server), zstd, pciutils, lshw
```

### Model

- **Llama 3.1 8B** pulled via Ollama (~4.7 GB download)

---

## How to Run

1. **Upload `raw_data.zip`** to your Colab working directory (or mount Google Drive and adjust `DATA_DIR`).
2. **Select a GPU runtime** (Runtime → Change runtime type → T4 GPU).
3. **Run all cells in order** (Sections 0–12, then validation/results cells as needed).
   - Section 11 installs Ollama and pulls the model (one-time, ~5 min).
   - Section 12's full extraction over 3,450 candidates takes approximately 5–6 hours on a T4.
4. Outputs are saved to both the working directory and `/content/drive/MyDrive/ISNAP/` (if Drive is mounted).

### Validation workflow

- The notebook generates blind coding sheets (`validation_100_blank.csv`, `validation_enriched_blank.csv`).
- Two human coders independently label posts for `care_seeking`, `delay`, and `interval`.
- Kappa-scoring cells compare human-human and model-human agreement.

---

## Output Files

| File | Description |
|------|-------------|
| `df_enriched.parquet` | Full corpus with cohort labels, text features, and temporal columns (79,943 rows) |
| `analysis_dfa_v2.parquet` | English-only, in-scope cohort subset (78,309 rows) with keyword flags |
| `corpus_clean_v2.parquet` | Master corpus: deduplicated + language-tagged |
| `candidates_union_v1.parquet` | 3,450 union-candidate original posts (keyword ∪ ML) |
| `extractions_v3_full.jsonl` | LLM-extracted structured JSON for all 3,450 candidates |
| `screen_flags.csv` | Per-post keyword, ML, and union flags with SetFit scores |
| `ml_screen_scores.csv` | SetFit probability scores for all 9,928 originals |
| `setfit_careseeking/` | Saved SetFit model weights |
| `fig_stage.png` | Bar chart of delays by Pathways to Treatment stage |
| `fig_factor.png` | Horizontal bar chart of delay reasons by SEIPS factor |
| `fig_shift.png` | Stacked bar chart showing person→system shift across stages |
| `figs/01–08_*.png` | Descriptive and temporal analysis figures |

---

## Validation

### Human-human agreement (n = 55 enriched posts, two coders)

| Dimension | Cohen's κ | Agreement |
|-----------|-----------|-----------|
| Care-seeking narrative | 0.559 | 78% |
| Delay present | 0.450 | 75% |
| Delay interval | 0.452 | 71% |

### Model v3 vs. human coders (n = 55)

| Comparison | Care-seeking κ | Delay κ | Interval κ |
|------------|---------------|---------|------------|
| Model vs. Coder 1 | 0.425 | 0.708 | 0.400 |
| Model vs. Coder 2 | 0.334 | 0.487 | 0.369 |

### SetFit classifier (5-fold CV, threshold = 0.20)

- **Mean recall:** 0.76 ± 0.15
- **Mean precision:** 0.46

### Quote grounding

- 93.8% of LLM-extracted `supporting_quote` values are verbatim matches in the source post text.

---

## Key Results

From the full extraction of 3,450 union candidates:

- **987 posts** confirmed as care-seeking narratives with an identified delay.
- **Delay stages:** Help-seeking and appraisal intervals dominate; diagnostic-stage delays are less frequent but involve system-level barriers.
- **SEIPS factors:** Patient-level factors (denial, refusal) and caregiver-level factors (normalizing symptoms) are most common at appraisal; organizational barriers (wait times, dismissive clinicians, misdiagnosis) increase at help-seeking and diagnostic stages.
- **ML-only candidates** contributed 131 additional delay narratives (24% confirmation rate) that the keyword lexicon alone would have missed.

---

## Theoretical Frameworks

### Model of Pathways to Treatment (Walter et al., 2012)

Delays are classified into four intervals:
- **Appraisal** — symptoms not yet recognized as needing medical attention
- **Help-seeking** — problem recognized but clinician not yet seen
- **Diagnostic** — clinician seen but diagnosis not yet reached
- **Treatment** — diagnosed but treatment not yet started

### SEIPS 2.0 (Carayon et al., 2014)

Each delay reason is tagged with a human-factors category:
- `person_patient` — the person with dementia (denial, refusal, hiding symptoms)
- `person_caregiver` — caregiver/family (normalized as aging, fear, avoidance)
- `organization` — healthcare system (waits, referrals, dismissive providers, cost)
- `tasks` — confusion about what to do or how to navigate the system
- `tools_technology` — screening instruments, telehealth, medical technology access
- `environment` — geography, stigma, cultural beliefs, family dynamics

---

## Repository Structure

```
ISNAP_Full_Pipeline.ipynb    # Main notebook (this file)
raw_data.zip                 # Input data (not included in repo)
README.md                    # This file
```

---



This project is for academic research purposes. The ALZConnected forum data is subject to the Alzheimer's Association's terms of use.
