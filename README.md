# PouriBench

An automated LLM leaderboard built on [Artificial Analysis](https://artificialanalysis.ai/) evaluation data. PouriBench does not run its own tests; instead, it filters out models that miss key quality or speed standards and ranks the rest.

**[View Live Leaderboard](https://pourih.github.io/PouriBench/)**

## How It Works

1. **Collects scores:** Pulls the latest model results from Artificial Analysis (including older models, while skipping any entry with missing metrics).
2. **Sets four standards:** Computes a cutoff across all models for four metrics: overall intelligence, accuracy, low wrong-answer rate, and response speed.
3. **Filters and ranks:** Removes any model that misses any of the four cutoffs, then ranks the remaining models by overall intelligence (using fewer wrong answers, faster speed, and higher accuracy to break ties).

## Reading the Leaderboard

- **Green rows:** Free models.
- **Amber rows:** Recommended models (also free).
- **Views:** **PouriBench (Filtered)** shows only models that passed all four standards. Switch to **All Models** to see every evaluated model, with excluded entries highlighted in **red** showing which standard they missed.
- **Downloads:** Export the latest passing list as [CSV](https://pourih.github.io/PouriBench/data/pouribench.csv) or [JSON](https://pourih.github.io/PouriBench/data/pouribench.json).

## Attribution

All underlying benchmark scores and evaluations are created and provided by [Artificial Analysis](https://artificialanalysis.ai/).
