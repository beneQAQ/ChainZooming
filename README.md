# ChainZooming | Ranking verification

Download this repository or clone it. From the repository root run

    python verify.py

Python 3.8 or later with the standard library is sufficient for the ranking checks.
No separate data download, wallet, API key, GPU or network access is needed.
For the optional Figure 6 plot, use Python 3.10 and run

    python -m pip install -r requirements.txt
    python plot_figure6.py

The figure script writes Figure6.png, Figure6.svg and preview.png in the working copy.
The ranking script first verifies SHA256SUMS and prints recomputed values for comparison with the paper.

## What is included

- Table 2. data/weak.csv.gz contains one row per weak positive, method and seed.
  The test has 397 weak positives among 15,120 targets. Original_OR denotes ChainZooming.
  The field predicted counts all targets at or above the validation-selected threshold.
  It allows F1 to be checked without releasing scores or identifiers.
- Table 3 and Tables S3–S4. data/views0.csv.gz covers the main split. Prefixes or,
  joint and repr denote fixed score fusion, joint refitting and a classifier on frozen features.
  S, T and L are structure, time and paths. sss averages three structural fits.
  reprSUV uses the features of three structural fits. Files views1–3 cover the
  additional address splits (406, 423 and 432 weak positives) at seed 42.
  The main split uses seeds 42, 43 and 44. Reported deviations are sample standard deviations.
- Table S2. data/issuer.csv.gz records the 26 initial listings among 1,157,332
  candidates and 94 further listings among 1,157,306 remaining candidates.
  Case numbers are local to each period. Seed 0 denotes a deterministic control.
  Figure6_ranks.csv gives the two examples (initial case 24 and later case 36).
  The script cross-checks the plotted ranks against the full known-listing ranks.

## Calculations and scope

Ranks start at 1. The first and last fields bound each equal-score group.
Average precision averages cumulative precision at the **end** of each positive's
group. AUROC on weak labels uses midranks. Top-K counts use the stored rank,
including the original tie break. Precision divides hits by K and recall divides
hits by the number of known positives. Issuer AP is displayed multiplied by 1,000.
Unlisted candidates have unknown status. The two periods share a scoring date.

These are processed ranking outputs, without wallet addresses, raw transfers or
a mapping to identities. They support metric recomputation and case comparisons.
They cannot reconstruct the original sample, validate how scores were learned,
rerun training, check historical contract states, or reproduce graph-level
perturbation experiments and paired bootstrap intervals. The release covers
evaluation only.
