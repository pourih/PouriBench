# PouriBench

A filtered LLM leaderboard powered by [Artificial Analysis](https://artificialanalysis.ai/) data. Instead of running its own tests, PouriBench removes models that fall short on quality or speed and ranks the ones that pass.

**[Open the Live Leaderboard →](https://pourih.github.io/PouriBench/)**

## How It Works

1. **Collects scores:** Pulls the latest model results from Artificial Analysis (including older models, skipping any with incomplete scores).
2. **Sets four standards:** Calculates a cutoff across all models for **intelligence**, **accuracy**, **low error rate**, and **speed**.
3. **Filters and ranks:** Drops any model that misses a cutoff, then ranks the rest by intelligence from highest to lowest (breaking ties with fewer wrong answers, faster speed, and higher accuracy).

## Reading the Leaderboard

- **PouriBench (Filtered):** Shows only models that passed all four standards.
- **All Models:** Shows every evaluated model, highlighting excluded models in **red** along with the standard they missed.
- **Green rows:** Free models.
- **Amber rows:** Recommended models (also free).
- **Downloads:** [CSV](https://pourih.github.io/PouriBench/data/pouribench.csv) · [JSON](https://pourih.github.io/PouriBench/data/pouribench.json)

## Attribution

All benchmark scores and evaluations are created and provided by [Artificial Analysis](https://artificialanalysis.ai/).
