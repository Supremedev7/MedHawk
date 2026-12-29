# Third-Party Licenses & Attribution — MedHawk-9B

This file tracks external models, datasets, and tools referenced by `MedHawk-9B`.

| Component | Source / Author | License | Usage & Hygiene Notes |
| --- | --- | --- | --- |
| `FreedomIntelligence/HuatuoGPT-3-9B` | FreedomIntelligence (CUHK-SZ) | Apache-2.0 (verify model card before commercial redistribution) | Locked base model (`Qwen3.5-9B` lineage via `OnePO`). |
| `Qwen/Qwen3.5-9B` | Qwen Team (Alibaba) | Apache-2.0 (verify model card) | Conditional Phase 3 Donor Grafting parent only. |
| `FreedomIntelligence/OnePO-Medical-20K` | FreedomIntelligence | Verify dataset card | 30% native replay floor + dedup exclusion source. |
| `FreedomIntelligence/HuatuoGPT-3-Grader-8B` | FreedomIntelligence | Verify model card | Single-pass clinical rubric grader (Track A / 48–80 GB VRAM). |
| `FreedomIntelligence/HuatuoGPT-3-27B` | FreedomIntelligence | Verify model card | Optional `p(x)=0` teacher seeding / OPD (Track A). |
| `document-pii-redactor` (`TextPIIRedactor`) | Eka Care (`ekacare`) | **CC-BY-4.0** (attribution required) | Plain install only (`pip install document-pii-redactor`). **NEVER install `[visual]`** (`AGPL-3.0` YOLO11m + `CC-BY-NC-SA-4.0` LayoutLMv3). |
| `ekacare/BODHI-S`, `BODHI-M` | Eka Care | **CC-BY-NC-4.0** (verified live HF card) | Offline clinical knowledge graph triples. Non-commercial only; exclude from commercial weight builds. |
| `ekacare/IndianBrandedDrug-MCQA` | Eka Care | License field null on HF card (verify before commercial use) | Pure-English Indian branded-to-generic train75/holdout25 splits. |
| `ekacare/indian_drug_mcqa`, `ekacare/Eka_NFI_MCQA` | Eka Care | **MIT** (verified live HF card) | Pure-English Indian pharmacology/NFI train/eval splits. |
| `ekacare/protocol-mcq-sample`, `ekacare/nfi-drug-mcq-sample` | Eka Care | License field null on HF card | Sample MCQ train prompts. |
| `ekacare/indian_protocols_based_clinical_QnA`, `medical_calculator_eval` | Eka Care | **MIT** (verified live HF card, ungated) | Read-only `data/eval_vault/` evaluation sets only (never trained on). |
| `ekacare/ekacare_medical_history_summarisation`, `clinical_note_generation_dataset`, `medical_records_parsing_validation_set` | Eka Care | **MIT** (**gated** on HF — verified live) | Require authenticated `HF_TOKEN` with accepted access; skipped gracefully otherwise. |
| `ekacare/NidaanKosha-100k-V1.0` | Eka Care | **CC-BY-SA-4.0** (share-alike — verified live) | **Disabled by default** (`--include-nidaankosha`). Isolate if building proprietary closed weights; include attribution and share-alike compliance if enabled. |
| `openlifescienceai/medmcqa` | OpenLifeScienceAI | **Apache-2.0** (verified live) | English clinical subset (`train` split only, deduplicated against `eval_vault/` & `OnePO-Medical-20K`). |
| `karma-medeval` | Eka Care | Verify repo license | Evaluation toolkit for `HealthBench` / clinical benchmarks. |
| `OpenMed/DDI-Corpus-Processed`, `jinyangli/DrugBankDDI`, `JM00113/SafeDrug` | Respective HF publishers | **CC-BY-NC-4.0** (verified live HF cards) | Non-commercial only; isolate/exclude for commercial deployments. |
| `OpenMed/drugprot-parquet` | OpenMed | **CC-BY-4.0** (verified live HF card) | Commercial-compatible with attribution. |
| `OpenMed/MedDialog` | OpenMed | **Apache-2.0** (verified live HF card) | Commercial-compatible. |
| `OpenMed/PubHealth-Processed` | OpenMed | License field null on HF card (verify before commercial use) | Public health verification prompts. |

## Explicitly Excluded Sources
- `ekacare/MedMCQA-Indic` (non-English Indic rows excluded from LLM weights; regional language handled externally via `AudioX` + `IndicTrans2`).
- `praiselab-picuslab/DART` (Italian clinical rows excluded from LLM weights).
- `document-pii-redactor[visual]` (`AGPL-3.0` + `CC-BY-NC-SA-4.0`).
- `uvx eka_mcp_server` (cloud egress/API credentials prohibited inside RL rollouts and live PHC inference).
