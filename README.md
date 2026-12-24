# PouriBench

Automated LLM leaderboard built from [Artificial Analysis](https://artificialanalysis.ai/) AA-Omniscience benchmarks.

- **Live Leaderboard:** `https://pourih.github.io/PouriBench/`
- **Edit Free Models:** `https://github.com/pourih/PouriBench/edit/main/free_models.txt`
- **Edit Recommended Models:** `https://github.com/pourih/PouriBench/edit/main/recommended_models.txt`

## How PouriBench Filters and Ranks Models

1. Fetches evaluation metrics from the Artificial Analysis Omniscience endpoint (retaining deprecated models when `include_deprecated` is `true`).
2. Computes four independent 1-decimal-place quantile thresholds from `pouribench_config.json` (defaulting to `0.5`, the median of all valid models):
   - Minimum Intelligence Index (`min_intelligence_index_quantile`)
   - Minimum Right Response % (`min_accuracy_quantile`)
   - Maximum Wrong Response % (`max_wrong_response_quantile`)
   - Maximum Eval Time per Task in seconds (`max_eval_time_quantile`)
3. Excludes models failing any threshold and ranks the remaining models by Intelligence Index (descending), Wrong Response % (ascending), Eval Time per Task (ascending), Right Response % (descending), and model name.

## Updating Lists and Running Manually

- Add or remove model identifiers (name, slug, or ID, one per line) in `free_models.txt` or `recommended_models.txt`.
- Editing files does not trigger a run automatically. Runs occur daily on schedule or manually via **Actions > Update PouriBench > Run workflow**.

## Attribution

Benchmark data is sourced from [Artificial Analysis](https://artificialanalysis.ai/).
