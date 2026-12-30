# Input Schema Reference

## Expected TSV Column Structure

The entity resolution pipeline expects TSV (tab-separated values) files with the following columns:

### Required Columns (per source file):

| Column Name | Description | Example |
|---|---|---|
| `entity_id` | Unique identifier for the entity. Format: `S1-XXXX`, `S2-XXXX`, or `S3-XXXX` where XXXX is a numeric ID. | `S1-12345`, `S2-67890` |
| `business_name_normalized` | Lowercase business name with accents stripped, punctuation removed, `&` replaced with `and`, whitespace collapsed. | `primary care specialists inc` |
| `business_address_normalized` | Lowercase address with same normalization as name. Punctuation removed, house numbers preserved. | `141 08 71 road flushing ny` |
| `country` | Country code or name. Used for country-scoped blocking. Case-insensitive. | `us`, `india`, `france` |

### File Organization:

**Training data** (placed in `data/`):
- `train_source1.tsv`: ~2.2M rows (first source, ground truth available)
- `train_source2.tsv`: ~5.0M rows (second source)
- `train_source3.tsv`: ~5.3M rows (third source)
- `train_ground_truth.tsv`: Gold standard matches (not included in repo)

**Test data** (placed in `data/` or `dataset/test/`):
- `test_source1.tsv`: ~1.7M rows (query source, no ground truth)
- `test_source2.tsv`: ~4.9M rows (match candidates)
- `test_source3.tsv`: ~5.1M rows (match candidates)

### Normalization Pipeline (applied automatically):

Each raw field goes through `normalize_text()` which performs:
1. Lowercase all characters
2. Unicode NFKD normalization, stripping combining characters (accents → base letters)
3. Replace `&` with ` and `
4. Remove all punctuation (except alphanumeric and whitespace)
5. Collapse multiple whitespace into single space
6. Strip leading/trailing whitespace

**Raw example:** `"Primary Care Specialists Inc, 141 08 71 Road Flushing NY"`
**Normalized:** `"primary care specialists inc 141 08 71 road flushing ny"`

### Stopwords (removed for blocking key generation):

The following words are treated as stopwords when generating blocking tokens:
```
the, and, for, inc, llc, ltd, limited, company, corp, corporation, co, corporate,
group, services, service, solutions, solution, international, india, usa, us
```

### Country Blocking:

All blocking keys are scoped by country using the prefix `C`. Example key format:
- `C-us-NT-primary` → Country US, distinctive token "primary"
- `C-india-AT-road` → Country India, address token "road"

This ensures that records from different countries don't match through blocking, unless explicitly intended.

### Entity ID Format:

- **S1-**: Identifies records in the source 1 (query/primary) set
- **S2-**: Identifies records in source 2 (comparison set)
- **S3-**: Identifies records in source 3 (comparison set)

All three source sets can contain overlapping entity IDs conceptually, but in practice each source has its own entity ID namespace.

### Data Quality Expectations:

1. **No duplicate entity_ids** within a single source file (the pipeline may produce undefined behavior)
2. **Entity IDs should be unique** across all three sources (or handled by the pipeline)
3. **Normalized fields** should already have been processed through the normalization pipeline
4. **Country values** should be consistent (e.g., all "us" not mixed with "US" or "UnitedStates")
5. **No NaN/None values** in critical fields (the pipeline handles these gracefully but performance may suffer)