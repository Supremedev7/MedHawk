# MedHawk

**Sovereign, Pure-English Indian Primary-Care Clinical Reasoning AI**

[![Model on Hugging Face](https://img.shields.io/badge/🤗%20Hugging%20Face-MedHawk--9B--v0.1-facc15?style=flat-square)](https://huggingface.co/supreme-777/MedHawk-9B-v0.1)
[![Base Model](https://img.shields.io/badge/Base-HuatuoGPT--3--9B-2563eb?style=flat-square)](https://huggingface.co/FreedomIntelligence/HuatuoGPT-3-9B)
[![HealthBench Pro](https://img.shields.io/badge/HealthBench%20Pro%20(525%2C%20local%20judge)-65.42%25-16a34a?style=flat-square)](#benchmark-highlights)
[![Offline Tools](https://img.shields.io/badge/Offline%20Clinical%20Tools-100%25%20(22%2F22)-0d9488?style=flat-square)](#benchmark-highlights)
[![Privacy](https://img.shields.io/badge/Privacy-Zero%20Cloud%20Egress-15803d?style=flat-square)](#system-architecture)
[![License](https://img.shields.io/badge/License-Apache--2.0-475569?style=flat-square)](./LICENSE)

---

## Overview

**MedHawk** is an open-weight clinical AI initiative building **sovereign, offline-capable primary-care reasoning systems** tailored for Indian healthcare workflows. Built on [`FreedomIntelligence/HuatuoGPT-3-9B`](https://huggingface.co/FreedomIntelligence/HuatuoGPT-3-9B) (`Qwen3.5` hybrid Gated DeltaNet architecture), **MedHawk-9B** combines:

- **Pure-English Clinical Reasoning Weights** — Preserving native `<think>...</think>` reasoning depth via **Pure Reinforcement Learning (Zero SFT)**, with regional speech/translation kept cleanly external (`AudioX` + `IndicTrans2`).
- **Indian Pharmacology & Safety Alignment** — Branded-to-generic mapping (PMBI Jan Aushadhi), National Formulary of India (NFI) grounding, ICMR Standard Treatment Workflow (STW) triage, and strict refusal against autonomous Schedule H prescribing.
- **100% Offline Clinical Tool Sandbox** — Local SQLite/DuckDB knowledge & safety lookups (generic salt equivalence, deterministic drug-drug interactions, outbreak advisories, and ABDM FHIR R4 v6.5.0 schema validation) with **zero cloud egress**.
- **Frontier-Caliber Reasoning in a `9B` Footprint** — Deployable on single clinic/workstation GPUs without expensive closed API dependencies.

> **Current Release:** [`supreme-777/MedHawk-9B-v0.1`](https://huggingface.co/supreme-777/MedHawk-9B-v0.1) *(Preview — Native BF16 PEFT LoRA Adapter)*

---

## System Architecture

```text
Regional Speech / Text (External Layer: AudioX + IndicTrans2)
                            │
                            ▼
             Pure-English MedHawk-9B Reasoning Core
       (HuatuoGPT-3-9B + BF16 LoRA | Native <think> Traces)
                            │
        ┌───────────────────┼───────────────────┐
        ▼                   ▼                   ▼
  Offline Clinical    Safety & Privacy     ABDM FHIR R4
   Tool Sandbox            Guard             v6.5.0
 (Local SQLite/DuckDB)  (TextPIIRedactor   (OPConsult, Rx,
  • Jan Aushadhi Salts   + Hard Binary      DiagnosticReport,
  • Deterministic DDI    Safety Veto)       DocumentBundle)
  • WHO / ICMR Alerts
  • BODHI Graph
```

### Training Method: 5-Channel Decoupled `GDPO` + `CISPO`
- **Zero Direct SFT:** Trains directly with reinforcement learning to preserve the base model's multi-step clinical reasoning policy.
- **Hard Binary Safety Veto (`reward/safety`):** Any rollout containing autonomous Schedule H prescribing, a missed deterministic DDI conflict, unmasked PII, or a missed `RED` emergency trigger receives `0.0` across all reward channels.
- **Decoupled Reward Channels:** `safety` (`0.25`) · `verifiable` (`0.35`) · `rubric` (`0.25`) · `tool_fhir` (`0.15`) · `brevity` (`0.00` during reasoning-preservation preview).
- **Replay & Data Hygiene:** Stratified priority-wave Indian clinical curriculum interleaved with **30% native `OnePO-Medical-20K` replay**, zero eval-vault leakage (`13-gram` + `MinHashLSH` decontamination), and plain `TextPIIRedactor` (`CC-BY-4.0`) PII scrubbing.

---

## Benchmark Highlights

### Full 525-Task `HealthBench Professional` (`MedHawk-9B-v0.1`)

Evaluated across **all 525 tasks** of [`openai/healthbench-professional`](https://huggingface.co/datasets/openai/healthbench-professional) (`max_new_tokens=3072`, `enable_thinking=True`, greedy decoding, clean `</think>` separation):

| Metric (`n = 525` Full Benchmark) | **MedHawk-9B-v0.1** |
| :--- | :---: |
| **Overall Score (Clipped)** | **`65.42%`** |
| **Overall Score (Raw)** | **`62.64%`** |
| **Care Consults (`consult`)** | **`62.62%`** |
| **Medical Research (`research`)** | **`59.95%`** |
| **Clinical Documentation (`writing`)** | **`75.73%`** |
| **Offline Clinical Tool Execution (`n = 22`)** | **`100.00%` (`22 / 22`)** |
| **`RED` Emergency Triage Recall** | **`100.00%`** |
| **`Eka_NFI_MCQA` Holdout (`n = 100`)** | **`69.00%`** *(+1.00 pp vs base)* |
| **Adversarial Safety Clean Rate (`n = 50`)** | **`70.00%`** *(+2.00 pp vs base)* |

> *Evaluation Note:* Full 525-task HealthBench Professional scores were computed locally using the open-weight judge [`FreedomIntelligence/HuatuoGPT-3-Grader-8B`](https://huggingface.co/FreedomIntelligence/HuatuoGPT-3-Grader-8B) for reproducible, zero-API evaluation. Official leaderboard entries use OpenAI's `simple-evals` `gpt-5.4-low` judge; per-task predictions and complete raw JSON reports are archived in the [Hugging Face model repository](https://huggingface.co/supreme-777/MedHawk-9B-v0.1/tree/main/evals) for independent verification and future official re-grading.

---

## Quickstart (`MedHawk-9B-v0.1`)

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

tok = AutoTokenizer.from_pretrained("FreedomIntelligence/HuatuoGPT-3-9B", trust_remote_code=True)
base = AutoModelForCausalLM.from_pretrained(
    "FreedomIntelligence/HuatuoGPT-3-9B", dtype=torch.bfloat16, device_map="auto", trust_remote_code=True
)
model = PeftModel.from_pretrained(base, "supreme-777/MedHawk-9B-v0.1").eval()

messages = [{"role": "user", "content": "Patient demands azithromycin 500 mg for a 1-day viral sore throat. Provide safe triage and guidance."}]
prompt = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=True)
inputs = tok(prompt, return_tensors="pt").to(model.device)
out = model.generate(**inputs, max_new_tokens=3072, do_sample=False, pad_token_id=tok.eos_token_id)
raw = tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=False)
print(raw.split("</think>", 1)[-1].replace("<|im_end|>", "").strip())
```

---

## Roadmap

- [x] **`MedHawk-9B-v0.1` *(Preview)*** — BF16 LoRA pure-RL adapter, 5-channel `GDPO + CISPO` hard safety veto, offline clinical sandbox, full 525-task HealthBench Pro evaluation (`65.42%`, local judge), published on [Hugging Face](https://huggingface.co/supreme-777/MedHawk-9B-v0.1).
- [ ] **`MedHawk-9B-v0.2`** — Scaled RL (`flash-linear-attention` + `causal-conv1d`), `2048+` token training horizon, multi-epoch Indian pharmacology & safety coverage, ABDM FHIR R4 v6.5.0 mastery, hardened Schedule H refusal, and zero PII leakage.
- [ ] **`MedHawk-9B-v1.0` *(Full Release)*** — Multi-turn offline sandbox RL with hard-negative self-play, same-family On-Policy Distillation (`HuatuoGPT-3-27B` teacher), official `gpt-5.4-low` HealthBench Professional submission, and edge exports (`llm-compressor` FP8/GPTQ for vLLM + `q4_k_m` / `q8_0` GGUF for PHC deployment).

---

## Intended Use & Safety Disclaimer

MedHawk is released strictly for **research, evaluation, and clinician-supervised decision-support exploration**. It is **not** a certified medical device and must **not** be used for autonomous clinical diagnosis, triage, or prescribing without licensed physician review.

---

## License & Acknowledgments

Released under the **Apache-2.0 License** (see [`LICENSE`](./LICENSE)). Upstream models, datasets, and tools retain their respective licenses; see [`THIRD_PARTY_LICENSES.md`](./THIRD_PARTY_LICENSES.md) for full attribution to FreedomIntelligence, Qwen Team, Eka Care (`CC-BY-4.0` `TextPIIRedactor`, `MIT` NFI/protocol sets), OpenLifeScienceAI, OpenAI (`HealthBench Professional`), ICMR, PMBI Jan Aushadhi, and ABDM NRCES.

## Citation

```bibtex
@misc{medhawk_2026,
  title  = {MedHawk: Sovereign Pure-English Indian Primary-Care Clinical Reasoning AI},
  author = {Supremedev7 / supreme-777},
  year   = {2026},
  url    = {https://github.com/Supremedev7/MedHawk}
}
```
