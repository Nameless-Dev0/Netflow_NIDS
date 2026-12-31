# NF-ToN-IoT-v2 Multi-Class Intrusion Detection Pipeline

A modular, reproducible analysis and multi-class classification workflow for the **NF-ToN-IoT-v2** dataset (43 NetFlow v9 features plus `Label` and `Attack` targets), designed for execution via **Antigravity on Google Colab** using a **Google AI Pro** subscription and **pandas**.

---

## Literature Baseline

Design decisions in this pipeline are grounded in four reference studies:

* **Le et al. (2022) — Ensemble Trees + SHAP on NF-ToN-IoT-v2**
  * *Adopt:* Tree ensembles on CPU/GPU and TreeSHAP for global and local attribution.
  * *Avoid:* Keeping `IPV4_SRC_ADDR`, `IPV4_DST_ADDR`, and `L4_SRC_PORT` as encoded features (causes host memorization), ignoring class imbalance, and tuning without a held-out test set.
* **Sarhan et al. (2020) — NetFlow Datasets for ML-Based NIDS**
  * *Adopt:* Dropping flow identifiers (IPs, ephemeral ports, timestamps), auditing TTL features for testbed leakage, using inverse-frequency class weights ($N / (K \cdot N_c)$), and reporting per-class recall and per-sample inference time in microseconds.
  * *Avoid:* Relying solely on accuracy under severe class imbalance.
* **Javed et al. (2024) — Lightweight ML IDS on ToN-IoT**
  * *Adopt:* Stratified 60-20-20 train/validation/test split and benchmarking tree ensembles (XGBoost, Random Forest) on both accuracy and inference latency.
  * *Avoid:* Blindly applying PCA or Chi-square feature reduction before tree models, which reduced accuracy and more than doubled inference latency.
* **Reis & Serôdio (2025) — Edge AI Anomaly Detection**
  * *Adopt:* Grid search hyperparameter optimization and tracking latency and memory footprint alongside classification metrics.
  * *Avoid:* Fitting scalers on the full dataset before splitting.

---

## Orchestration Plan (Google AI Pro + Antigravity + Colab)

To stay within Google AI Pro 5-hour and weekly usage quotas while handling ~16.94M rows in pandas:

1. **Antigravity Configuration**
   * Use **Orchestrator** mode.
   * Set **Planner** to **Gemini Neon** (`Medium` thinking; use `High` only for leakage auditing or grid-search design) and **Executor** to **Gemini Helium** or **Gemini 4 Hydrogen** (`Low`/`Medium` thinking).
   * Set **AI Credit Overages** to **Never**.
2. **Colab Runtime**
   * Attach Antigravity to a Colab **High-RAM + GPU (T4 or L4)** runtime.
   * Keep all logic in `src/*.py` and keep notebooks thin to minimize `.ipynb` JSON edits and token usage.
3. **Checkpoint-Driven Execution**
   * Execute in four sequential phases, saving Parquet and JSON checkpoints after each phase so runtime resets or quota pauses do not force recomputation.

---

## Project Structure

```text
.
├── src/
│   ├── data_io.py          # Memory-efficient pandas CSV loading and Parquet caching
│   ├── audit.py            # Schema, null/inf verification, duplicate, and leakage checks
│   ├── stats_plots.py      # Clean, uncluttered EDA and statistical relationship plots
│   ├── preprocess.py       # Train-only log1p, clipping, feature engineering, and RobustScaler
│   ├── modeling.py         # 60-20-20 split, class weights, models, and validation grid search
│   └── evaluate.py         # Held-out test metrics, timing benchmarks, and evaluation plots
├── 01_eda_and_audit.ipynb
├── 02_feature_analysis_and_engineering.ipynb
├── 03_modeling_and_tuning.ipynb
├── 04_evaluation_and_comparison.ipynb
└── artifacts/              # Saved Parquet splits, tuned models, and metrics JSON
```

---

## Pipeline Phases

### Phase 1: Data Audit and EDA (`01_eda_and_audit.ipynb`)
* Load NF-ToN-IoT-v2 in pandas with downcast dtypes (`int32`, `int16`, `float32`, `category`) and cache as Parquet.
* **Verify (do not assume) data integrity:** Check whether any nulls, NaNs, or `Inf` values actually exist in this testbed-simulated dataset. Only apply null/inf handling if non-zero counts are found.
* Audit negative values in non-negative counters, `Label` vs. `Attack` consistency, exact duplicates, conflicting labels, and zero/near-zero variance columns.
* Audit testbed leakage and exporter artifacts: `IPV4_SRC_ADDR`, `IPV4_DST_ADDR`, `L4_SRC_PORT`, `L4_DST_PORT`, `MIN_TTL`, `MAX_TTL`, `FLOW_DURATION_MILLISECONDS` (32-bit wraparound near 4,294,967 ms), `ICMP_TYPE` / `ICMP_IPV4_TYPE` on non-ICMP flows, and `DNS_QUERY_ID`.
* Plot clean, uncluttered EDA figures (class distribution, top protocols, key byte/duration/TTL distributions).

### Phase 2: Relationships and Feature Engineering (`02_feature_analysis_and_engineering.ipynb`)
* Drop verified leakage columns, artifact columns, and exact duplicates with quantitative justification.
* Compute standard statistical relationships only:
  * **Pearson and Spearman correlation** heatmaps (flagging collinear pairs with $|r| \ge 0.85$).
  * **Mutual Information** between features and `Attack`.
  * **Chi-square** test for discrete/non-negative features against `Attack`.
* Build a scikit-learn compatible pandas preprocessing pipeline fitted **strictly on the training split**:
  * `log1p` (or signed `log1p`) for heavy-tailed byte, packet, throughput, and duration features.
  * Train-only outlier clipping and leak-free ratio features (e.g., byte ratio, packet ratio, mean packet size).
  * `RobustScaler` fitted on train only (used directly by Logistic Regression and kept available alongside unscaled/log features for trees).

### Phase 3: Split, Models, and Grid Search (`03_modeling_and_tuning.ipynb`)
* Stratified **60-20-20** split (Train / Validation / Test) with `SEED = 42`.
* Apply inverse-frequency class weights ($N / (K \cdot N_c)$) to handle minority classes (`MITM`, `Ransomware`).
* Train and tune:
  * **Logistic Regression** (multinomial, linear baseline on scaled features)
  * **Random Forest**
  * **Extra Trees**
  * **XGBoost** (`hist` / GPU)
  * **LightGBM** (`hist` / GPU)
  * **CatBoost** (`MultiClass` / GPU, or `HistGradientBoostingClassifier` fallback)
* Run evidence-based **Grid Search** evaluated strictly on the 20% Validation set using **Macro F1** as the primary selection metric.

### Phase 4: Held-Out Test Evaluation (`04_evaluation_and_comparison.ipynb`)
* Evaluate all best-tuned models on the untouched 20% Test set.
* Report a consolidated pandas comparison table: Training Time (s), Total Inference Time (s), Per-Sample Inference Time ($\mu$s), Accuracy, Precision (macro/weighted), Recall (macro/weighted), F1 (macro/weighted), ROC AUC (OvR macro/weighted), and Model Size (MB).
* Generate clean, uncluttered evaluation plots: per-class F1 comparison, normalized confusion matrices, OvR ROC curves for the top model, Macro F1 vs. Inference Time scatter plot, and feature importance / TreeSHAP verification.

---

## Antigravity Prompt

Copy and send the following prompt to Antigravity in Google Colab:

```text
You are operating inside Antigravity connected to a Google Colab runtime. Build a modular, reproducible analysis and multi-class classification pipeline for the NF-ToN-IoT-v2 dataset (43 NetFlow v9 features plus Label and Attack targets).

ENVIRONMENT, LIBRARY, AND ORCHESTRATION CONSTRAINTS
- Use pandas exclusively for all tabular data loading, cleaning, auditing, aggregation, and feature engineering. Do not use Polars, Dask, DuckDB, PySpark, or cuDF.
- Execute in four sequential phases, stopping to verify outputs and save intermediate Parquet/JSON artifacts to disk at the end of each phase before proceeding to the next.
- Place all data loading, auditing, statistical computation, preprocessing, plotting, and training logic in modular Python files under src/ (data_io.py, audit.py, stats_plots.py, preprocess.py, modeling.py, evaluate.py). Keep Jupyter notebooks thin: each notebook imports from src/, calls pure functions, and displays tables and figures.
- Optimize pandas for Colab RAM limits (NF-ToN-IoT-v2 has ~16.94M rows):
  - Read the raw CSV with explicit downcast dtypes (int32/int16/float32/category) or pyarrow backend, using chunksize if needed, and immediately persist to Parquet via df.to_parquet(..., engine="pyarrow") so subsequent phases load via pd.read_parquet(..., columns=...).
  - Enable Copy-on-Write (pd.options.mode.copy_on_write = True when on pandas 2.x), delete large intermediate DataFrames, and call gc.collect() between heavy steps.
  - Use GPU-accelerated histogram tree training where supported, and use stratified subsampling only where necessary for slow plots or Mutual Information (document exact sample size and seed).

STRICT CODE, PROSE, AND PLOTTING RULES
- Write zero comments in all .py files and notebook code cells (no # comments, no docstrings).
- Write zero buzzwords or filler language in markdown cells. Use direct, technical prose only.
- In every plot title: use plain text only. Do not use bold formatting (no fontweight="bold", no markdown/LaTeX bold) and do not use symbols or punctuation (no colons, equals signs, slashes, percent signs, hyphens, underscores, or parentheses). Use alphanumeric words and spaces only.
- Keep all visualizations clean and uncluttered: avoid dense multi-panel grids, overlapping labels, or crowded legends. Limit categorical bar charts to top-K categories, use clear figure sizes and tight layouts, and plot only figures that directly clarify data structure, problems, or model results.
- Every notebook must be strictly reproducible and idempotent:
  - Set global deterministic seeds (SEED = 42) for numpy, random, and all estimators/splitters.
  - Running any cell twice in a row must produce the exact same output and state. Never mutate shared DataFrames in place across cells; return new pandas DataFrames or reload from deterministic Parquet checkpoints.

REFERENCE FEATURE SCHEMA (43 FEATURES)
IPV4_SRC_ADDR, IPV4_DST_ADDR, L4_SRC_PORT, L4_DST_PORT, PROTOCOL, L7_PROTO, IN_BYTES, OUT_BYTES, IN_PKTS, OUT_PKTS, FLOW_DURATION_MILLISECONDS, TCP_FLAGS, CLIENT_TCP_FLAGS, SERVER_TCP_FLAGS, DURATION_IN, DURATION_OUT, MIN_TTL, MAX_TTL, LONGEST_FLOW_PKT, SHORTEST_FLOW_PKT, MIN_IP_PKT_LEN, MAX_IP_PKT_LEN, SRC_TO_DST_SECOND_BYTES, DST_TO_SRC_SECOND_BYTES, RETRANSMITTED_IN_BYTES, RETRANSMITTED_IN_PKTS, RETRANSMITTED_OUT_BYTES, RETRANSMITTED_OUT_PKTS, SRC_TO_DST_AVG_THROUGHPUT, DST_TO_SRC_AVG_THROUGHPUT, NUM_PKTS_UP_TO_128_BYTES, NUM_PKTS_128_TO_256_BYTES, NUM_PKTS_256_TO_512_BYTES, NUM_PKTS_512_TO_1024_BYTES, NUM_PKTS_1024_TO_1514_BYTES, TCP_WIN_MAX_IN, TCP_WIN_MAX_OUT, ICMP_TYPE, ICMP_IPV4_TYPE, DNS_QUERY_ID, DNS_QUERY_TYPE, DNS_TTL_ANSWER, FTP_COMMAND_RET_CODE.
Targets: Attack (multi-class), Label (binary; verify consistency with Attack, then drop Label from predictors).

PHASE 1: DATA AUDIT AND EDA (01_eda_and_audit.ipynb)
1. Load NF-ToN-IoT-v2 in pandas with memory-efficient dtypes and save a raw Parquet cache.
2. Audit and report all data quality, testbed leakage, and exporter artifact issues:
   - First verify whether any missing values, NaNs, or positive/negative infinities actually exist (this dataset is testbed-simulated, so do not add null-imputation steps unless missing/inf values are actually detected).
   - Check negative values in non-negative counters and Label vs Attack mismatches.
   - Exact duplicate rows (count overall and per Attack class) and conflicting labels for identical feature vectors.
   - Class distribution of Attack (counts and percentages) highlighting minority classes (such as MITM and Ransomware).
   - Zero-variance and near-zero-variance features.
   - Testbed and exporter artifacts:
     - Check IPV4_SRC_ADDR, IPV4_DST_ADDR, and L4_SRC_PORT for host/topology memorization risk (drop unconditionally before modeling).
     - Check L4_DST_PORT, MIN_TTL, and MAX_TTL for single-class testbed leakage (report per-class value purity; drop if they act as testbed host fingerprints).
     - Check FLOW_DURATION_MILLISECONDS for 32-bit unsigned integer wraparound values near 4,294,967 ms vs DURATION_IN and DURATION_OUT.
     - Check ICMP_TYPE and ICMP_IPV4_TYPE for non-zero values on non-ICMP flows (PROTOCOL != 1).
     - Check DNS_QUERY_ID (random transaction ID noise) and sparse protocol-specific columns (DNS_*, FTP_COMMAND_RET_CODE).
3. Produce clean, uncluttered plots:
   - Attack class distribution (log scale bar chart with counts).
   - Top protocols (L7_PROTO and PROTOCOL) by Attack class.
   - Focused distribution/box plots for key anomalous or skewed features (FLOW_DURATION_MILLISECONDS, IN_BYTES, OUT_BYTES, MIN_TTL).

PHASE 2: RELATIONSHIPS, FEATURE ENGINEERING, AND PCA (02_feature_analysis_and_engineering.ipynb)
1. Drop verified leakage columns, exporter artifact columns, and exact duplicates before splitting and before computing model transforms. Document every dropped column with quantitative evidence.
2. Perform the stratified 60-20-20 split into Train (60%), Validation (20%), and Test (20%) using SEED = 42 and save the raw split Parquet files so all feature analysis, scalers, and PCA transformers fit strictly on the training split with zero test leakage.
3. Compute and plot feature-to-feature and feature-to-target relationships on the training split (using a documented stratified subsample where needed for runtime):
   - Spearman rank correlation heatmap and Pearson correlation heatmap; list all collinear feature pairs with abs(r) >= 0.85 and resolve redundancy.
   - Mutual Information scores between every remaining feature and Attack (horizontal bar chart).
   - Chi-square test statistics for discrete/non-negative features against Attack (horizontal bar chart and summary table).
4. Feature engineering pipeline (scikit-learn compatible transformer operating on pandas DataFrames, fitted exclusively on the training split):
   - Handle heavy right-skew in byte, packet, throughput, and duration counters using log1p (or signed log1p where negative values exist); verify skewness before and after.
   - Handle extreme outliers via domain-valid clipping (bounds fitted on train only) and add environment-invariant ratio features (for example, byte ratio, packet ratio, mean packet size in/out, flow symmetry).
   - Fit RobustScaler exclusively on the engineered training split to produce a scaled representation for Logistic Regression and PCA while retaining the unscaled log-engineered representation for tree ensembles.
5. Principal Component Analysis (PCA) feature extraction and diagnostics (fitted exclusively on the scaled training split):
   - Fit full PCA on the scaled training matrix and plot the cumulative explained variance curve (plain-text alphanumeric title only) to identify the intrinsic dimensionality at 90%, 95%, and 99% variance thresholds.
   - Report the top feature loadings for the first three principal components in a compact table to verify which flow behaviors drive variance.
   - Generate a clean 2D scatter plot of PC1 vs PC2 on a small stratified training subsample (alpha-blended, uncluttered legend) to inspect class overlap across Attack categories.
   - Save a fitted PCA transformer retaining 95% cumulative variance (and optionally test fixed component counts such as 10, 15, and 25 if fewer than 95% variance) and export both the engineered splits and the PCA-transformed splits to `/content/drive/MyDrive/GP_WORK/artifacts/`.

PHASE 3: SPLIT, MODELS, AND GRID SEARCH (03_modeling_and_tuning.ipynb)
1. Perform a stratified 60-20-20 split into Train (60%), Validation (20%), and Test (20%) using SEED = 42 after deduplication. Save split Parquet files via pandas. Never touch the Test set during preprocessing fit or hyperparameter tuning.
2. Handle class imbalance using inverse-frequency class weights (N / (K * N_c)) rather than SMOTE.
3. Train and tune the following models for multi-class classification of Attack:
  - Train Logistic Regression on both the scaled engineered features and the PCA-transformed features (to test whether removing multicollinearity improves linear separation). Run an ablation comparing the best tree-based ensemble on full engineered features vs PCA-transformed features on the validation set.
   - Logistic Regression (multinomial, fitted on scaled features as a linear baseline)
   - Random Forest (scikit-learn)
   - Extra Trees (scikit-learn)
   - XGBoost (hist / GPU)
   - LightGBM (hist / GPU)
   - CatBoost (MultiClass / GPU, if installable in Colab; otherwise HistGradientBoostingClassifier from scikit-learn)
4. Hyperparameter tuning via Grid Search evaluated strictly on the 20% Validation set (using macro F1 as the primary selection metric):
  - Include the PCA-based model variants in the consolidated test comparison table, measuring total inference time as PCA transform time plus model prediction time (in seconds and microseconds per sample) so the latency-accuracy tradeoff of PCA is directly visible.
   - Base each parameter grid on explicit evidence-based assumptions documented in markdown (for Logistic Regression: regularization strength C and solver; for tree ensembles: bounding max_depth to prevent memorizing lab artifacts, tuning min_child_weight / min_samples_leaf for minority-class stability, tuning learning_rate vs n_estimators and colsample_bytree / max_features).
   - Log validation scores and training time for every grid point and save the best estimator per model family.

PHASE 4: HELD-OUT TEST EVALUATION AND BENCHMARKING (04_evaluation_and_comparison.ipynb)
1. Evaluate every best-tuned model on the untouched 20% Test set.
2. Display a single consolidated pandas comparison DataFrame covering all models across:
   - Training time (seconds)
   - Total test inference time (seconds) and average per-sample inference time (microseconds)
   - Accuracy
   - Precision
   - Recall 
   - F1 score 
   - ROC AUC
   - Serialized model size on disk (MB)
3. Generate clean, uncluttered evaluation plots (strictly obeying the plain-text title rule):
   - Per-class F1 comparison across models.
   - Normalized confusion matrix for the top-performing model and Logistic Regression baseline.
   - Multi-class One-vs-Rest ROC curves for the top-performing model.
   - Tradeoff scatter plot of Macro F1 vs Inference Time.
   - Top-15 feature importance bar chart (or TreeSHAP on a stratified test subsample) for the best tree model to verify that predictions rely on attack mechanics rather than testbed artifacts.

Begin with Phase 1 now. Inspect the Colab workspace and dataset path first, then create the src/ modules and 01_eda_and_audit.ipynb.
```
## Execution, Git, and Colab Runtime Rules

- **Zero Local Compute:** Never run `python`, `pip`, `pytest`, or any data/ML commands in the local VS Code terminal. Lightweight `git` commands (`git status`, `git add`, `git commit`, `git push`) are permitted locally; all Python execution must occur exclusively inside Jupyter notebook cells attached to the remote Google Colab kernel.
- **Git Version Control Workflow:**
  - Keep all reusable code in `src/*.py` and notebooks in the repository root (`01_eda_and_audit.ipynb` through `04_evaluation_and_comparison.ipynb`).
  - Never commit `.csv`, `.parquet`, trained model binaries, or secrets. Keep `.gitignore` updated accordingly.
  - Make small, logical commits at the end of each phase (for example, `phase 1: data audit and eda`).
  - Cell 1 of every notebook must mount Google Drive and sync the GitHub repository into `/content/GP_WORK` (cloning if absent, otherwise `git pull --ff-only`) using `GITHUB_TOKEN` from `google.colab.userdata` (falling back to `getpass.getpass` if running via VS Code without Colab Secrets), then insert `/content/GP_WORK` into `sys.path` and enable `%load_ext autoreload` with `%autoreload 2`.
- **Google Drive Data and Artifact Paths:**
  - Dataset path: `/content/drive/MyDrive/GP_WORK/data/NF-ToN-IoT-v2.csv`
  - Checkpoints and outputs: save all Parquet splits, trained models, and evaluation JSON/CSV summaries to `/content/drive/MyDrive/GP_WORK/artifacts/`.
- **Runtime Verification Guard (Cell 2 of Every Notebook):**
  - Print hostname, CPU count, total RAM, and `nvidia-smi` output.
  - Assert that host RAM is at least 40 GiB (abort if attached to a Standard RAM runtime).
  - For Phases 3 and 4 (`03_modeling_and_tuning.ipynb` and `04_evaluation_and_comparison.ipynb`), assert that a CUDA GPU is available before training XGBoost, LightGBM, or CatBoost.
- **Auto-Disconnect on Completion:**
  - After saving all Phase 3 and Phase 4 artifacts to Google Drive, include a final cell calling `from google.colab import runtime; runtime.unassign()` so the GPU runtime releases automatically.
- **Handoff Behavior:**
  - After writing or updating `src/*.py` and notebook cells for a phase, commit and push changes (or pause for me to push) before running the notebook cells on the Colab kernel.