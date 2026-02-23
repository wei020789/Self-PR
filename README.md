# 📚 Self-Guided Planning and Repair Framework for Code Generation


## 🚀 Overview

This repository contains the implementation of **Self-PR** (Self-Guided Planning and Repair), a framework for adaptive code generation with Large Language Models (LLMs). For full details, please refer to the [paper PDF]().

Self-PR consists of three core components:

1. **Plan Database Construction**: Clusters programming tasks and generates reusable solution plans.
2. **Selector Training**: Learns to choose the most effective plan for a new task via preference data.
3. **Iterative Repair**: Applies multi-round feedback-based refinement to correct failing code.



## ⚙️ Environment Setup

> **Python version requirement**:  
> Python **≥ 3.9.0** is required to run this project.

1. Create a `.env` file in the project root or export the following environment variables:

   ```bash
   # For GPT-4o-mini (OpenAI)
   OPENAI_API_KEY=<your_openai_api_key>

   # For Llama-3 models (via Groq API)
   GROQ_API_KEY=<your_groq_api_key>
   ```

   - `OPENAI_API_KEY` is used for calls to GPT-4o-mini.
   - `GROQ_API_KEY` is used for calls to Llama-3-8B-8192 and Llama-3-70B-8192.

2. Install required Python packages:

   ```bash
   pip install -r requirements.txt
   ```

## 📊 Reproducing Paper Results

> **Note**: Due to submission size limits, the trained **Selector model** (`models/selector_model`) is **not included** in this repository.

To fully reproduce the Self-PR results, please follow the instructions in Usage to train your own selector.

We provide the exact Plan Database used in the paper:

- **Plan Database**: `data/plan_database.jsonl`

The `results/` directory contains all output files corresponding to the tables in the paper:

- **HumanEval results**:  
  `results/Table1-Compare_with_other_models/gpt-4o-mini.jsonl_results_9695.jsonl`

- **MBPP results**:  
  `MBPP/results/Table2-Ablation_Study/self-PR/gpt-4o-mini.jsonl`

These files directly correspond to the evaluation results reported in:

- **Table 1** – HumanEval benchmark  
- **Table 2** – MBPP benchmark

### 🔍 Evaluate Functional Correctness

**HumanEval pass\@1**:

```bash
evaluate_functional_correctness results/Table1-Compare_wirh_other_model/gpt-4o-mini.jsonl_results_9695.jsonl
```

This replicates the HumanEval pass\@1 evaluation in Table 1 of the paper.

**MBPP pass\@1**:

```python
cd MBPP
python eval.py -I results/Table2-Ablation_Study/self-PR/gpt-4o-mini.jsonl
```

This replicates the MBPP pass\@1 evaluation in Table 2 of the paper.


## 🚀 Usage

All terminology and workflows follow the conventions in the paper. Replace placeholder paths or parameters as needed.

### 1. Generate Plan Database

Create a reusable database of solution plans:

```python
python generate_plan_database.py \
  --output_dir data/ \
  --num_clusters 3 \
  --num_demonstrations 5
```

- `--output_dir`: directory for clustering outputs and plan JSONL.
- `--num_clusters`: number of task clusters (K).
- `--num_demonstrations`: number of example tasks per cluster.

### 2. Train the Selector

#### a. Synthesize Preference Data

First, generate synthetic good/bad plan pairs:

```python
python synthesize_data.py \
  --model gpt-4o-mini \
  --output_dir data \
  --plan_db_path data/plan_database.jsonl
```

This produces `synthetic_good_bad_data.jsonl` under `data/`.

#### b. Train the Selector Model

Train the evaluator (selector) using synthesized data:

```python
python train.py \
  --synthetic_path ./data/synthetic_good_bad_data.jsonl \
  --plan_db_path ./data/plan_database.jsonl \
  --save_path ./models/selector_model
```

The trained model and its weights will be saved to `--save_path`.

### 3. Run Self-PR Framework

#### a. HumanEval Benchmark

```python
python main.py \
  --output_file gpt-4o-mini.jsonl \
  --model gpt-4o-mini \
  --plan_db_path data/plan_database.jsonl \
  --selector_path models/selector_model \
  --max_repair_time 6
```

Results will be stored in the `results/` folder.

#### b. MBPP Benchmark

```python
cd MBPP
python main.py \
  --output_file gpt-4o-mini.jsonl \
  --model gpt-4o-mini \
  --plan_db_path ../data/plan_database.jsonl \
  --selector_path ../models/selector_model \
  --max_repair_time 6
```

Results appear under `MBPP/results/`.


## 🧪 Code Quality Evaluation

We provide an automated code quality analysis pipeline to evaluate the generated code from Self-PR.

This module analyzes the **self-PR generated code** using:

* **Radon** – Code complexity metrics
* **Bandit** – Security vulnerability scanning
* **Pylint** – Static code analysis and style checking

### 🔧 How to Run

```bash
python scripts/run_quality.py
```

### 📁 Output Structure

After execution:

* CSV reports will be generated under:

  ```
  quality_analysis/
  ├── bandit/
  ├── pylint/
  └── radon/
  ```

* Each tool produces its own CSV file for detailed metric inspection.

* A comparison summary will also be printed directly to the console.

### 📊 Visualization (Example Output)

![alt text](figures/quality_analysis.png)

---