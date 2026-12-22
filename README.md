# ChainZooming | Ranking verification

**[Open the self-contained verification release for the revised manuscript](https://github.com/beneQAQ/ChainZooming/tree/3b6f91243b2b7451657a15f3eb99c817969ed7d4)**

This fixed version includes the scripts and de-identified ranking outputs used for Tables 2–3, Tables S2–S4 and Figure 6. No manuscript attachment or raw transaction data is required for the ranking checks.

1. Open the release linked above and download that version, or clone the [verification branch](https://github.com/beneQAQ/ChainZooming/tree/codex/ranking-verification-v1).
2. From the root of that version, run `python verify.py` with Python 3.8 or later. The ranking checks use only the standard library.
3. To regenerate Figure 6, see the [release instructions](https://github.com/beneQAQ/ChainZooming/tree/3b6f91243b2b7451657a15f3eb99c817969ed7d4#readme).

The scripts on the default branch predate the self-contained release and expect additional local inputs. Use the linked version to reproduce the ranking summaries. Neither version includes the raw transfer sample or an end-to-end training pipeline.

## Interpretation

The weak test measures agreement with behavioral labels. Issuer retrieval uses first listings of reserved addresses. The initial and extended periods follow the same cohort, and unlisted addresses remain unlabeled. No wallet addresses or links from case numbers to real identities are provided in the release.
