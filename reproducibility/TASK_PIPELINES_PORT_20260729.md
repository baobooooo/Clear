# Task Pipeline Port Record

Date: 2026-07-29

This repository ports the reusable Task 1--4 evaluation logic from the
private CLKC experiment workspace into public, configurable command-line
entry points. The port preserves task prompts, dataset gates, scoring
semantics, checkpointing, and output schemas where those do not depend on
private infrastructure.

## Source files and checksums

The source snapshot was read from the private CLKC experiment workspace.

| Source | SHA-256 |
| --- | --- |
| `scripts/PopQA_Task1_2_3.py` | `18a5ff75aa04be2cd5f77c084e40e02d5d54bb19ca77ad2fb7ad2c7c7da71d50` |
| `scripts/StrategyQA_Task1_2_3.py` | `f1815888a7be67467a89ec6e04dcb62cbfd8a7aff863ba5b1647c225fa80d2a7` |
| `scripts/KNOT_Task1_Task3.py` | `ae7c178b7db51400e1223c9d8a36a8b1d3ff798b1af1fda675fdfac467a64c84` |
| `scripts/PopQA_Task4.py` | `de0779a2af393933b24d014925aac19d88d73f859880308221672c369bcc240b` |
| `scripts/StrategyQA_Task4.py` | `1afdfa682ee7e885364e28aeb6dac42c501fe7705dda17c00452ec2e3e31259d` |
| `scripts/judge_task4_popqa_qa.py` | `1251bb404cdabd63c33b4bee5d1a8fc7a9391e035e16af6f922d1c3d15508479` |
| `script/conflictingqa_task4_summ.py` | `ced2373db5c795f799ccf81137f33eb540edbf6970076412f23e136d0e2151a7` |

## Deliberate public-repository changes

- No API key, API-key file, private model path, private dataset path, GPU
  launcher, or recovery controller is copied.
- Dataset and output locations are required CLI arguments or documented
  configuration values.
- API credentials are read only from an explicitly named environment
  variable.
- The public runners validate row identity before forming cross-language
  pairs and report missing/invalid judged rows instead of silently treating
  them as incorrect.
- Task 4 summary generation, back-translation, NLI, overlap, pair-win, and
  report stages remain separately runnable so a failed expensive stage can be
  resumed without recreating valid upstream artifacts.

## Verification target

The port must pass unit tests for prompt construction, answer matching,
cross-language row alignment, selection gates, and CLI import/help checks.
Network or model inference is not performed by the test suite.
