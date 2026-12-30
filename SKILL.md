# Business Entity Resolution — Multi-Source Matching

**Skill Name:** Business Entity Resolution — Multi-Source Matching

## When to Use This Skill

Use this skill when a user asks you to:
- Match entities across multiple data sources (e.g., business records, customer databases)
- Build an entity resolution pipeline for merging/cleaning datasets
- Generate candidate pairs using multi-key blocking
- Train or use a LightGBM matcher for entity matching
- Generate submission files in the Amazon ML Challenge format
- Validate entity resolution outputs against competition requirements

**Do not use this skill when:**
- The user wants general LLM conversation without entity resolution tasks
- The problem involves matching people (not businesses/entities)
- The data schema does not match the expected format (see "Required Input Schema" below)
- The user asks you to upload or share private datasets to external services

## Required Input Schema

The skill expects data with the following column structure (TSV format, tab-separated):

### Training Data (per source):
- `entity_id`: Unique identifier for the entity (e.g., `S1-12345`, `S2-67890`, `S3-54321`)
- `business_name_normalized`: Normalized business name (lowercase, accents stripped, punctuation removed)
- `business_address_normalized`: Normalized business address
- `country`: Country code or name (e.g., `us`, `india`, `france`)

### Test Data:
- Same schema as training sources, but without ground truth matches

### Expected Output Formats:

**matching_results.tsv** (one row per S1 entity):
```
source1_entity_id    matched_entity_ids
S1-1                 S2-123,S2-456
S1-2                 S3-789
```
- Tab-separated
- One row per source1 entity (from test_source1.tsv)
- `matched_entity_ids` is a comma-separated list of S2-/S3- IDs
- Empty string `""` means no match for that entity
- S1 entities must appear in the same order as test_source1.tsv

**candidate_pairs.tsv** (one row per S1, long format):
```
source1_entity_id    candidate_entity_ids
S1-1                 S2-123,S2-456,S3-789
S1-2                 S3-101
```
- Tab-separated
- One row per source1 entity
- Comma-separated candidate entity IDs, ranked by relevance (best first)
- Required in submission zip but optional for validator

## Expected Output Schema

### matching_results.tsv Columns:
| Column | Description |
|---|---|
| `source1_entity_id` | Entity ID from test set (S1-XXXX format) |
| `matched_entity_ids` | Comma-separated list of matching S2-/S3- entity IDs |

### candidate_pairs.tsv Columns:
| Column | Description |
|---|---|
| `source1_entity_id` | Entity ID from test set (S1-XXXX format) |
| `candidate_entity_ids` | Comma-separated candidate entity IDs |

## Dependencies

### Python Packages (from requirements.txt):
- `pandas>=2.0` - Data manipulation
- `numpy>=1.20` - Numerical computing
- `lightgbm>=4.0` - Gradient boosting model
- `rapidfuzz>=3.10` - Fuzzy string matching (similarities)
- `pyyaml>=6.0` - Configuration loading (config.yaml)

### System Dependencies:
- LightGBM requires Visual C++ Redistributable on Windows
- RapidFuzz depends on system libraries (usually pre-installed)

### Optional (for development/testing):
- `pytest>=7.0` - Testing framework
- `ruff>=0.1.0` - Linting/formatting

## Installation

### From PyPI (if package is published):
```bash
pip install er-toolkit
```

### From this repository:
```bash
# 1. Clone or download the repository
git clone https://github.com/your-org/amazon-ml-challenge.git
cd amazon-ml-challenge

# 2. Install dependencies
pip install -r requirements.txt

# 3. Install the package (optional, for CLI access)
pip install -e .

# 4. Verify installation
rtk --version      # Should show toolkit version
rtk discover       # Analyze usage history
rtk gain           # Show token savings analytics
```

### Windows Installation:
```powershell
# Install Python dependencies
pip install -r requirements.txt

# Install LightGBM system dependencies
# Download and install Visual C++ Redistributable:
# https://aka.ms/vs/17/reductable/x64

# Verify
python -c "import lightgbm; print('LightGBM OK')"
```

## Configuration

### config.yaml
The skill uses `config.yaml` as the source of truth for all pipeline settings. Default configuration is included in the repository. To override without editing the tracked default:

```bash
# Set ER_ROOT to relocate all directories
set ER_ROOT=C:\path\to\project

# Or override specific values at runtime
python run_pipeline.py train --threshold 0.75 --house-number
```

### ER_ROOT Environment Variable
Set `ER_ROOT` to any directory containing the project structure to relocate all data paths:
- `data/` → inputs
- `work/` → working files
- `models/` → trained models
- `reports/` → experiment results
- `output/` → submission files

## Windows Command Examples

### Full Training Pipeline:
```powershell
python run_pipeline.py train
```

### Training with House-Number Features:
```powershell
python run_pipeline.py train --house-number
```

### Test/Inference Pipeline (with trained model):
```powershell
python run_pipeline.py test --threshold 0.8
```

### Test with ID Checking:
```powershell
python run_pipeline.py test --threshold 0.8 --check-ids
```

### Validate Output Files:
```powershell
python run_pipeline.py validate --matching output/matching_results.tsv --check-ids
```

### Generate Synthetic Sample Data:
```powershell
python utils\generate_sample.py 1000
```

## Memory Requirements and Limitations

### Training Mode:
- **RAM**: Approximately 31 GB (matching Kaggle notebook limits)
- **Disk**: Several GB for intermediate candidate files
- **Process**: Streams TSV files in chunks of 100,000 rows
- **Candidate Index**: In-memory dict of ~15M keys per source (2 sources)

### Test/Inference Mode:
- **RAM**: Approximately 31 GB
- **Disk**: Output files only (matching_results.tsv + candidate_pairs.tsv)
- **Process**: Chunked scoring in 300,000-pair batches

### Memory Warnings:
- The ID-existence check (`--check-ids`) loads all S2/S3 entity IDs into memory
- On the full test set (~1.7M entities), this can use several GB of RAM
- Default mode (without `--check-ids`) stays light and fast
- If out of memory, drop `--candidate_pairs.tsv` to reduce memory usage

### Known Limitations:
- **France not in training**: The pipeline treats country as an open label and runs on unseen countries, but all validation is US and India
- **No leaderboard score**: The competition is closed; no leaderboard access
- **House-number model**: Evaluated post-deadline on validation only; not submitted
- **Synthetic data**: Generated ground truth must correspond to actual entities

## Error Recovery

### Common Errors and Fixes:

| Error | Cause | Fix |
|---|---|---|
| `FileNotFoundError: data/train_source1.tsv not found` | Missing input data | Place competition TSV files in `data/` directory |
| `LightGBM: Can't find dependency` | Missing VC++ redistributable | Install Visual C++ Redistributable for Visual Studio 2022 |
| `UnicodeDecodeError` | File not UTF-8 encoded | Re-save files as UTF-8, not cp1252/Latin-1 |
| `KeyError: missing column` | Wrong input schema | Ensure TSV has: entity_id, business_name_normalized, business_address_normalized, country |
| `ValueError: invalid threshold` | Threshold out of range | Use threshold between 0 and 1 |
| `pandas.errors.ParserError` | Malformed TSV | Check for extra tabs, missing headers, or incorrect quoting |
| `Model file not found` | Trained model not generated | Run training pipeline first: `python run_pipeline.py train` |

### Pipeline Failure Modes:
- If normalization fails: Check input data for NaN values or unexpected formats
- If candidate generation fails: Verify blocking keys are not all too frequent (increase MAX_KEY_FREQ in config)
- If model training fails: Reduce training data size with `--limit` flag or adjust `--train-k`
- If submission validation fails: Run `python run_pipeline.py validate` to see specific issues

## Step-by-Step Agent Workflow

### 1. Understand the Problem
- Ask the user: "Do you have multi-source business entity records that need matching?"
- Confirm the data has: entity IDs, normalized names, normalized addresses, and country info
- Determine if this is a training run (build model) or inference run (generate matches)

### 2. Inspect Available Input Files
- Check: `data/` directory for train_source{1,2,3}.tsv and test_source1.tsv
- Verify schema: entity_id, business_name_normalized, business_address_normalized, country
- Count entities: "How many S1, S2, S3 entities are there?"

### 3. Identify the Input Schema
- Confirm columns match expected format
- Check for data quality issues: missing values, duplicate entity IDs, unusual country values
- Report: "Found X S1 entities, Y S2 entities, Z S3 entities"

### 4. Check Data Quality
- Run quick normalization test: `python -c "from src.normalize import normalize_text; print(normalize_text('Test'))"`
- Check for: empty names/addresses, extremely short tokens, unusual character encodings
- Report any issues found

### 5. Configure Candidate Blocking
- Default: 8 country-scoped key types (NT, NP5, NP6, NE, NS, AT, AP6, AN)
- Adjust `config.yaml` if changing key types or stopwords
- For quick tests: use `--limit 1000` to process only first N entities

### 6. Generate Candidate Pairs
```powershell
# Training candidates (K=500 for model training)
python run_pipeline.py train

# Test candidates (K=17 for submission)
python run_pipeline.py test
```

### 7. Train or Load Matcher
- **Train from scratch**: `python run_pipeline.py train` (includes training)
- **Load existing model**: `python run_pipeline.py test --model models/matcher_lgbm.txt`
- **With house-numbers**: `python run_pipeline.py train --house-number`

### 8. Select Threshold Using Validation
```powershell
# The pipeline outputs threshold sweep results
# Review reports/threshold_sweep.csv and reports/summary.json
# Default threshold is 0.8 (as submitted)
```

### 9. Generate Final Matches
```powershell
python run_pipeline.py test --threshold 0.8
```

### 10. Validate Output
```powershell
python run_pipeline.py validate --check-ids
# Or independently:
python utils\validate_submission.py --matching output/matching_results.tsv --check-ids
```

### 11. Explain Uncertainty and Limitations
- Mention: France not represented in training validation
- Note: House-number enhancement was post-deadline on validation only
- Clarify: K=17 limits recall but keeps scoring within budget
- Explain: 90% of S1 entities received at least one match in the submitted run

## Example Usage

### Full Pipeline (Train + Test):
```powershell
# Step 1: Get competition data
# Place train_source1/2/3.tsv and test_source1/2/3.tsv in data/

# Step 2: Run full training pipeline
python run_pipeline.py train

# Step 3: Run test/inference with trained model
python run_pipeline.py test --threshold 0.8

# Step 4: Validate output
python run_pipeline.py validate --check-ids
```

### Quick Test with Limited Data:
```powershell
# Process only first 100 entities for quick iteration
python run_pipeline.py train --limit 100
python run_pipeline.py test --limit 100
```

### Synthetic Data Generation:
```powershell
# Generate a small synthetic dataset for testing
python utils\generate_sample.py 100
# This creates synthetic train/test data with known ground truth
# Suitable for automated tests and development
```

## Expected Outputs

After running the full pipeline, the following files should exist:

```
output/
├── matching_results.tsv    # Required: one row per S1 entity with matches
└── candidate_pairs.tsv     # Optional: candidate pairs from blocking

models/
├── matcher_lgbm.txt        # Trained LightGBM model
└── matcher_lgbm_v2.txt     # House-number enhanced model (if trained)

reports/
├── summary.json            # Experiment summary (best threshold, F0.5, etc.)
├── threshold_sweep.csv     # Precision/recall at different thresholds
├── recall_at_k.json        # Candidate recall at different K values
├── ablation.csv            # Feature ablation study results
└── feature_importance.csv  # LightGBM feature importances

work/
├── normalized/
│   ├── train_source1_normalized.tsv
│   ├── train_source2_normalized.tsv
│   ├── train_source3_normalized.tsv
│   ├── test_source1_normalized.tsv
│   ├── test_source2_normalized.tsv
│   └── test_source3_normalized.tsv
└── candidates/
    ├── candidates_train.tsv.gz   # Training candidate pairs
    └── candidates_test.tsv.gz    # Test candidate pairs
```

## References

### Input Schema Reference:
- `references/input-schema.md` - Detailed column descriptions and expected values

### Metrics Reference:
- `references/metrics.md` - F0.5, precision, recall definitions and calculations

### Troubleshooting:
- `references/troubleshooting.md` - Common errors and solutions

### Competition Disclosures:
- The Amazon ML Challenge 2026 is closed; no leaderboard score is claimed
- All numbers reported were measured on a held-out validation split
- The house-number enhancement (F0.5 0.884) was evaluated after the competition deadline on validation only
- The submitted model used K=17 and threshold t=0.8, achieving 0.855 entity F0.5 on validation
- France was not represented in training validation data
- Raw competition data should NOT be committed to GitHub