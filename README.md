# ChainZooming verification code

This repository contains the evaluation scripts only. The processed inputs and integrity manifest are distributed separately in the manuscript supplement, Verification.zip (SHA-256 d18a6f5f7ea888dfa0d6c6cbdbc2bd4064bcff37d30719b43ff04072d96c8f2a). Extract that archive into a fresh directory and run the included matching scripts there. The instructions below describe the complete supplementary archive.

# ChainZooming | Verification materials

This archive supports offline checks of reported rankings from saved outputs.
Extract to a writable folder. In a fresh Python 3.10 environment run

    python -m pip install -r requirements.txt
    python verify.py

Run without Python optimization flags. An optional command, python plot_figure6.py,
recreates Figure 6. No blockchain connection, API key or GPU is required after
dependency installation. A successful run ends with "All packaged checks passed."
The scripts write review_budgets.csv and derived tables in daily/. Subsequent
runs replace these derived files.

## Evidence guide

- checks/scores.parquet contains weak targets and test scores for 15,120 addresses.
  check_scores.py recomputes AUROC, average precision, F1 at saved thresholds,
  and precision and recall at 50, 100, 200 and 500. checks/table2.csv includes
  auxiliary rows. Use Original_OR for the reference ChainZooming row.
- reference/issuer_ranks.csv is the source for the issuer comparison. The five
  rules and rule-trained logistic control use the same 52,919 training targets as
  the reference. Seed 0 denotes a deterministic control. Case numbers are local
  to each period. Ranks start at one. AP uses the end of each tied group. Fixed
  budgets use the saved address ordering within ties. The 26 initial and 94 later
  listings belong to one cohort. Unlisted candidates are unlabeled.
- reference/check_evidence.py checks Tables S2 to S4 against the archived
  supplement. S, T and L mean structure, time and paths. U and V denote further
  structural fits. reference/check_original.py checks weak AP and paired
  intervals on four partitions. Joint fits are in checks/joint_subsets.parquet.
- checks/ contains S4 summaries of sensitivity, perturbation, runtime and
  attribution. Saved histories support checkpoint checks. Summary files alone
  cannot reproduce the original perturbations, hardware timings or training.
- daily/ contains exploratory S5 controls, including additional variants and
  paired comparisons. They do not replace the reference branches.
- Figure6_ranks.csv contains the two illustrative cases. check_cases.py compares
  their ranks with the issuer file and exports retrieval counts by seed.

## Source and scope

The authors obtained sampled Ethereum Tether transfer records through Etherscan.
Contract 0xdac17f958d2ee523a2206206994597c13d831ec7.
INPUT_SHA256.txt identifies the three source files used for reconstruction.
Storage-period names do not denote training, validation or test address splits.
Blockchain events and historical contract states concern the same issuer action.
These checks take the stored labels, predictions and ranks as inputs. They do
not reconstruct the sample, validate the original split from raw transactions,
query historical contract states or retrain the encoders. The archive omits
transaction rows, address keys, complete candidate predictions and checkpoints.
SHA256SUMS.txt checks file integrity, not the provenance of experimental data.
