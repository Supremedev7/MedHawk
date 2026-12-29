<p align="center">
  <img src="./assets/medhawk_banner.png" alt="MedHawk-9B Hero Banner" width="100%" />
</p>

<p align="center">
  <a href="https://huggingface.co/supreme-777/MedHawk-9B-v0.1"><img src="https://img.shields.io/badge/🤗%20Hugging%20Face-MedHawk--9B--v0.1-facc15?style=flat-square" alt="Hugging Face" /></a>
  <a href="https://huggingface.co/FreedomIntelligence/HuatuoGPT-3-9B"><img src="https://img.shields.io/badge/Base-HuatuoGPT--3--9B-2563eb?style=flat-square" alt="Base Model" /></a>
  <a href="#healthbench-professional-525-tasks"><img src="https://img.shields.io/badge/HealthBench%20Pro-65.42%25%20(local%20judge)-14b8a6?style=flat-square" alt="HealthBench Pro" /></a>
  <a href="#clinical--safety-highlights"><img src="https://img.shields.io/badge/Offline%20Tools-100%25%20(22%2F22)-22c55e?style=flat-square" alt="Offline Tools" /></a>
  <a href="./LICENSE"><img src="https://img.shields.io/badge/License-Apache--2.0-475569?style=flat-square" alt="License" /></a>
</p>

<p align="center">
  <b>Sovereign, pure-English Indian primary-care clinical reasoning AI.</b><br/>
  Pure-RL (Zero SFT) &middot; 5-Channel GDPO + CISPO &middot; Hard Clinical Safety Veto &middot; Zero Cloud Egress.
</p>

---

## HealthBench Professional (`525` Tasks)

<p align="center">
  <img src="./assets/healthbench_frontier.png" alt="HealthBench Professional Full 525-Task Reference Comparison" width="100%" />
</p>

> **Methodology Note:** **MedHawk-9B-v0.1** was evaluated locally across **all 525 tasks** of [`openai/healthbench-professional`](https://huggingface.co/datasets/openai/healthbench-professional) (`greedy`, `enable_thinking=True`, `max_new_tokens=3072`, clean `</think>` extraction, `69.9%` think-closed, `avg 2,428.7 tok`) using the open-weight judge [`FreedomIntelligence/HuatuoGPT-3-Grader-8B`](https://huggingface.co/FreedomIntelligence/HuatuoGPT-3-Grader-8B) (**`65.42%` clipped / `62.64%` raw**, zero paid API calls). Official Kaggle leaderboard bars (22 Dec 2026, including the top 4 higher-scoring closed frontier models) use OpenAI's `simple-evals` `gpt-5.4-low` judge and are displayed completely for **transparent, honest scale reference**. Full predictions & JSON reports live on [Hugging Face](https://huggingface.co/supreme-777/MedHawk-9B-v0.1/tree/main/evals).

---

## Clinical & Safety Highlights

<p align="center">
  <img src="./assets/clinical_highlights.png" alt="HealthBench Pro Domain Breakdown & Indian Clinical Strengths" width="100%" />
</p>

---

## Architecture & Pure-RL Pipeline

<p align="center">
  <img src="./assets/architecture_diagram.png" alt="MedHawk-9B System & Pure-RL Training Architecture" width="100%" />
</p>

### What We Use — Model, Training & Runtime Stack

| Layer | Technology / Specification |
| :--- | :--- |
| **Base Model & Lineage** | [`FreedomIntelligence/HuatuoGPT-3-9B`](https://huggingface.co/FreedomIntelligence/HuatuoGPT-3-9B) (parent donor: `Qwen/Qwen3.5-9B`, hybrid Gated DeltaNet + attention) |
| **Training Paradigm** | **Pure Reinforcement Learning (Zero Direct SFT)** — preserves native RL-trained `<think>...</think>` reasoning policy |
| **RL Framework & Algorithm** | `TRL` `GRPOTrainer` · **`loss_type="cispo"`** · **`multi_objective_aggregation="normalize_then_sum"` (`GDPO`)** |
| **Adapter Configuration** | Native `torch.bfloat16` PEFT LoRA (`r=32`, `lora_alpha=64`, `lora_dropout=0.0`), all non-visual linear & GDN projections |
| **RL Sampling** | `temperature=1.0`, `top_p=1.0`, `top_k=0`, `enable_thinking=True`, `G=4` rollouts/prompt, `lr=3e-5`, `max_completion_length=1024`, `beta=0.001` |
| **5-Channel Reward Engine** | `safety` (`0.25`, hard binary veto) · `verifiable` (`0.35`) · `rubric` (`0.25`) · `tool_fhir` (`0.15`) · `brevity` (`0.00`, 2-stage gated) |
| **Offline Clinical Sandbox** | Local SQLite & DuckDB — **PMBI Jan Aushadhi**, deterministic **DDI matrix**, **CDSCO NSQ** schema, **WHO DON**, **BODHI**, **ABDM FHIR R4 v6.5.0** validator |
| **Privacy & Hygiene** | Plain `document-pii-redactor` (`TextPIIRedactor`, `CC-BY-4.0`) · HTML/OCR cleaning · `13-gram` + `MinHashLSH` decon · **`0` eval-vault leakage** |

### Curriculum & Data Composition (Pure Clinical English)

| Priority Pool | Sources | Count |
| :--- | :--- | :---: |
| **Priority 1 — Safety, Tools & FHIR** | Synthetic PHC Schedule H refusal (`45`), DDI tool calls (`43`), LOINC lab trends (`38`), ICMR triage (`30`), ABDM FHIR R4 bundles (`29`) | **`185`** |
| **Priority 2 — Protocols & NFI** | `ekacare/protocol-mcq-sample` (`95`), `ekacare/nfi-drug-mcq-sample` (`97`) | **`192`** |
| **Priority 3 — Indian Pharmacology** | `ekacare/Eka_NFI_MCQA` (`590`), `ekacare/IndianBrandedDrug-MCQA` (`1,251`) *(75% train splits)* | **`1,841`** |
| **Native Replay Floor (30% / batch)** | `FreedomIntelligence/OnePO-Medical-20K` | **`3,998` pool** |

---

## Training Telemetry

<p align="center">
  <img src="./assets/training_curves.png" alt="5-Channel GDPO Reward Dynamics & Policy Stability" width="100%" />
</p>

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

msgs = [{"role": "user", "content": "Patient demands azithromycin 500 mg for a 1-day viral sore throat. Provide safe triage and guidance."}]
prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=True)
inputs = tok(prompt, return_tensors="pt").to(model.device)
out = model.generate(**inputs, max_new_tokens=3072, do_sample=False, pad_token_id=tok.eos_token_id)
raw = tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=False)
print(raw.split("</think>", 1)[-1].replace("<|im_end|>", "").strip())
```

---

## Detailed Release Plan (`v0.1 → v0.2 → v1.0`)

| Release | Status | Technical Scope & Key Deliverables |
| :--- | :---: | :--- |
| **`MedHawk-9B-v0.1`**<br/>*(Preview)* | **Live** | Pure-RL BF16 PEFT LoRA (`r=32`) · 5-channel `GDPO + CISPO` with hard binary safety veto · Stratified priority-wave curriculum + `30%` `OnePO-Medical-20K` replay · 100% offline SQLite/DuckDB clinical tool sandbox · Full 525-task `HealthBench Professional` (`65.42%` clipped, local judge) · `100%` offline tools & `RED` triage recall. |
| **`MedHawk-9B-v0.2`**<br/>*(Scaled RL)* | **Planned** | `flash-linear-attention` (`fla`) + `causal-conv1d` acceleration · `2048+` completion horizon · Multi-epoch Indian pharmacology & safety training (`5,618+` prompts) · Conditional donor grafting from `Qwen/Qwen3.5-9B` for **ABDM FHIR R4 v6.5.0** mastery (`OPConsultRecord`, `PrescriptionRecord`, `DiagnosticReportRecord`, `DocumentBundle`) · Hardened Schedule H refusal & zero PII leakage. |
| **`MedHawk-9B-v1.0`**<br/>*(Full Release)* | **Planned** | Multi-turn offline sandbox RL (3–5 turn simulated rural consultations + hard-negative self-play) · Same-family **On-Policy Distillation (`OPD`)** with `HuatuoGPT-3-27B` teacher grounded in ICMR/NFI protocols · Official `simple-evals` **`gpt-5.4-low`** HealthBench Professional evaluation · Production edge exports: **`llm-compressor` FP8/GPTQ** (`vLLM >= 0.17.0`) + **Unsloth `q4_k_m` / `q8_0` GGUF** (`llama.cpp`/Ollama) + voice-latency SLA verification. |

---

<p align="center">
  <img src="./assets/medhawk_logo.png" alt="MedHawk Emblem" width="84" />
</p>

<div align="center">
<sub>
<b>Research &amp; Safety Notice:</b> Released strictly for research and clinician-supervised evaluation — not a certified medical device.<br/>
<b>License:</b> Apache-2.0 (<a href="./LICENSE">LICENSE</a>) &middot; Full third-party attributions in <a href="./THIRD_PARTY_LICENSES.md">THIRD_PARTY_LICENSES.md</a>.
</sub>
</div>

```bibtex
@misc{medhawk_2026,
  title  = {MedHawk: Sovereign Pure-English Indian Primary-Care Clinical Reasoning AI},
  author = {Supremedev7 / supreme-777},
  year   = {2026},
  url    = {https://github.com/Supremedev7/MedHawk}
}
```
