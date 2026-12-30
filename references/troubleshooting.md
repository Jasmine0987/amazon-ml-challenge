# Troubleshooting Guide

## Common Errors and Solutions

### Error: "FileNotFoundError: data/train_source1.tsv not found"
**Cause**: Competition data files not placed in the expected location.
**Solution**: Place `train_source1.tsv`, `train_source2.tsv`, `train_source3.tsv`, and `test_source1.tsv` (and optionally `test_source2.tsv`, `test_source3.tsv`) in the `data/` directory at the project root.

### Error: "LightGBM: Can't find dependency"
**Cause**: Missing Visual C++ Redistributable on Windows.
**Solution**: Download and install Visual C++ Redistributable for Visual Studio 2022 from https://aka.ms/vs/17/reductable/x64

### Error: "UnicodeDecodeError"
**Cause**: Input files encoded in cp1252/Latin-1 instead of UTF-8.
**Solution**: Re-save all TSV files as UTF-8. In Python:
```python
df.to_csv(path, sep='\t', index=False, encoding='utf-8')
```

### Error: "ValueError: invalid threshold"
**Cause**: Threshold value outside valid range (0 to 1).
**Solution**: Use a threshold between 0.0 and 1.0. Default is 0.8.

### Error: "pandas.errors.ParserError"
**Cause**: Malformed TSV - extra tabs, missing headers, or incorrect quoting.
**Solution**: Check the file format. Submissions must be tab-separated with exactly the expected headers:
- `matching_results.tsv`: `source1_entity_id\tmatched_entity_ids`
- `candidate_pairs.tsv`: `source1_entity_id\tcandidate_entity_ids`

### Error: "KeyError: missing column"
**Cause**: Input TSV missing expected columns (entity_id, business_name_normalized, business_address_normalized, country).
**Solution**: Ensure the TSV has all required columns with exact names (case-sensitive).

### Error: "Self-match detected: S1- ID in matched list"
**Cause**: Matched entity IDs include S1- prefixed IDs (self-matches).
**Solution**: Only S2- and S3- prefixed IDs are allowed in matched_entity_ids.

### Error: "Duplicate S1 entity_id row(s)"
**Cause**: Multiple rows in matching_results.tsv for the same S1 entity.
**Solution**: Each S1 entity must appear on exactly one row in the output.

### Error: "ID-existence check uses too much memory"
**Cause**: `--check-ids` flag loads all S2/S3 entity IDs into memory.
**Solution**: 
- Run without `--check-ids` (default, recommended for speed)
- Or drop `--candidate_pairs.tsv` to reduce memory usage
- Or process a subset with `--limit`

### Error: "Candidate IDs not in test set"
**Cause**: matched_entity_ids contains IDs not present in test_source2.tsv or test_source3.tsv.
**Solution**: Verify candidate generation produced valid IDs. This is typically a warning, not a rejection (the scorer handles it).

### Error: "Empty match list for S1 entity"
**Cause**: S1 entity has no matches above the threshold.
**Solution**: This is valid - an empty matched_entity_ids (just the tab with nothing after) means no match. The submission format allows this.

## Performance Issues

### Candidate Generation is Slow
**Cause**: Large dataset, many blocking keys, or high MAX_KEY_FREQ.
**Solution**:
- Increase MAX_KEY_FREQ in config.yaml to keep more keys (but more candidates)
- Use `--limit` to process only a subset of entities
- Ensure adequate RAM (31 GB recommended)

### Model Training is Slow
**Cause**: LightGBM training on many features or too many trees.
**Solution**:
- Reduce `--train-k` to limit candidates per S1
- Use fewer boosting rounds (early stopping handles this)
- Reduce feature set if house-number features are not needed

### Submission Generation is Slow
**Cause**: Scoring all candidate pairs in large batches.
**Solution**:
- The pipeline scores in chunks of 300,000 pairs by default
- Reduce `--chunk` size if memory is constrained
- Ensure adequate disk space for intermediate files

## Data Quality Issues

### Many "Unknown" IDs in Validation
**Cause**: Matched IDs not in test set, or ground truth not available.
**Solution**: Run without `--check-ids`. Unknown IDs only lower the score, never reject the submission.

### Low Recall Despite Good Features
**Cause**: Blocking K cap is too restrictive, or too many true matches are filtered out.
**Solution**:
- Increase K in build_candidates.py (e.g., `--k 500` instead of `--k 17`)
- Review the loss_breakdown.svg to understand where matches are lost
- Consider whether the K=17 budget is appropriate for the use case

### House-Number Features Not Improving Results
**Cause**: House-number conflicts may not be present in the data, or features need tuning.
**Solution**:
- Verify house-number data is present and varied
- Try different threshold values
- Check that the features are being extracted correctly (see build_features.py)

## Configuration Issues

### Changes to config.yaml Not Taking Effect
**Cause**: ER_ROOT environment variable pointing to different directory, or cached configuration.
**Solution**:
- Verify ER_ROOT is set correctly or unset
- Restart Python kernel to reload config
- Use explicit command-line arguments to override: `python run_pipeline.py train --threshold 0.75`

### Path Errors After Moving Project
**Cause**: Relative paths not resolving correctly after moving the repository.
**Solution**: Set ER_ROOT environment variable to the new project root:
```powershell
$env:ER_ROOT = "C:\new\project\path"
python run_pipeline.py train
```

## Pipeline Flow Issues

### Normalization Producing Unexpected Results
**Cause**: Raw data not following expected format, or normalize_text not being applied.
**Solution**: Verify that `normalize_text()` is applied to all name and address fields before they enter the pipeline. The `src/normalize.py` module provides this function.

### Candidate Generation Missing True Matches
**Cause**: Blocking keys are too selective (too many keys removed as high-frequency), or true matches have very different name/address formats.
**Solution**:
- Review the key-type contribution diagnostic
- Consider adjusting MIN_TOKEN_LEN or stopwords in config.yaml
- Check if the true matches have name/address formats that differ from the norm

### Threshold Selection Seems Wrong
**Cause**: Threshold tuned on test set (data leakage), or validation split not representative.
**Solution**:
- Always use a held-out validation split (the pipeline splits by S1 entity)
- Never tune threshold on the test set
- Review reports/summary.json for the validated best threshold

## Getting Help

If your error is not covered here:
1. Run `python run_pipeline.py validate` to see specific validation issues
2. Check the `reports/` directory for experiment results and diagnostics
3. Review `docs/diagrams/` for pipeline visualizations
4. Ensure you're using the latest version: `python -c "import er_toolkit; print('OK')"` (if installed as package)