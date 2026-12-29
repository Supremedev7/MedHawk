<p align="center">
  <img src="./assets/medhawk_banner.png" alt="MedHawk — India's Closed-Loop National AI Health Infrastructure" width="100%" />
</p>

<p align="center">
  <a href="https://huggingface.co/supreme-777/MedHawk-9B-v0.1"><img src="https://img.shields.io/badge/🤗%20Hugging%20Face-MedHawk--9B--v0.1-facc15?style=flat-square" alt="Hugging Face" /></a>
  <a href="https://huggingface.co/FreedomIntelligence/HuatuoGPT-3-9B"><img src="https://img.shields.io/badge/Base-HuatuoGPT--3--9B-2563eb?style=flat-square" alt="Base Model" /></a>
  <a href="#six-closed-loop-modules"><img src="https://img.shields.io/badge/Platform-6%20Modules%20%2B%20Second%20Brain-0891b2?style=flat-square" alt="Platform" /></a>
  <a href="#healthbench-professional-525-tasks"><img src="https://img.shields.io/badge/HealthBench%20Pro-65.42%25%20(local%20judge)-14b8a6?style=flat-square" alt="HealthBench Pro" /></a>
  <a href="./LICENSE"><img src="https://img.shields.io/badge/License-Apache--2.0-475569?style=flat-square" alt="License" /></a>
</p>

<p align="center">
  <b>India’s Closed-Loop National AI Health Infrastructure — powered by <code>MedHawk-9B</code>.</b><br/>
  Turning any basic 2G phone into a lifelong doctor, scheme navigator, and outbreak shield &middot; Evolved from <i>ArogyaVani</i> &middot; Zero Cloud Egress.
</p>

---

## The Problem & Our Solution

Rural India doesn't lack health schemes—it suffers from **fragmentation**: **`79.5%`** specialist shortfall at rural CHCs *(MoHFW RHS)*, **`42.7%`** out-of-pocket health spend *(NHA 2023–24)*, **`~25%`** global TB share (`14.97L` asymptomatic, *WHO*), and **`₹4.14L Cr`** public spend hard to navigate *(NHA 2023–24)*.

**MedHawk** connects **6 closed-loop modules** over one **birth-to-death Single Medical ID + Central DB**, coordinated by an always-on **Background "Second Brain"**—reachable from any **2G feature phone or web browser** in regional Indian languages.

---

## Six Closed-Loop Modules

| Module | What It Does | How It Solves India's Gap |
| :--- | :--- | :--- |
| **M1 · 2G Voice/Web & Single Medical ID** | Regional-language 2G calls (zero smartphone/internet) or Web UI mapped to an ABHA-aligned, encrypted birth-to-death EHR. | Eliminates language/device gaps and scattered paper records. |
| **M2 · Bi-Directional Outbreak Shield** | **Bottom-up:** 7d Z-score / EARS-C2 heatmaps draft IDSP S-Forms. **Top-down:** Pushes WHO/ICMR preventive voice alerts. | Stops silent viral spread with earlier community & public-health warnings. |
| **M3 · AI General Doctor & 48h Recovery Loop** | Lifetime-history triage (`GREEN`/`AMBER`/`RED`), offline DDI checks, bounded OTC (`Dolo-650`, `ORS`), hard Schedule H block, 24–48h auto-callback & 5-line **SBAR** escalation. | Bridges specialist shortages safely and curbs antibiotic misuse. |
| **M4 · National & State Schemes Engine** | Auto-matches diagnoses to `PM-JAY`, `Jan Aushadhi PMBJP` & dynamic state schemes (`Aarogyasri`, `MJPJAY`, `CMCHIS`) with spoken eligibility guidance. | Turns unclaimed public entitlements into real care and cuts out-of-pocket spend. |
| **M5 · Portal & Ministry Sync *(Sandbox-Ready)*** | Offline-first encrypted **ABDM FHIR R4 v6.5.0** Document Bundles (`SNOMED-CT`, `LOINC`, `ICD-11`, `Fidelius` ECDH/AES-GCM). | Connects silos via sandbox-ready connectors *(no live MoHFW write-access claimed)*. |
| **M6 · Quarterly 90-Day Check-Ins** | Structured 3-month verbal risk screenings + longitudinal history review to flag early TB, cancer & chronic illness signs. | Catches lethal diseases early instead of waiting for late-stage crises. |

> **Background "Second Brain" Orchestrator:** Always-on engine over the Central DB triggering 48h recovery calls, 90d check-ins, lab-drift monitoring, heatmap anomaly alerts, and offline-first portal sync.

---

## Expected National Impact *(People, Planet & Progress)*

- **Healthcare on Any 2G Phone:** Reaches underserved families without smartphones, app installs, or English fluency.
- **Lower Out-of-Pocket Burden:** Steers care to Jan Aushadhi generics and unlocks eligible `PM-JAY` & state schemes automatically.
- **Earlier Detection of Lethal Disease:** Proactive 90-day verbal checks flag silent TB/cancer risks early.
- **Safer Care & Sovereign Economics:** Hard Schedule H blocks prevent antibiotic overuse, while the entire stack runs offline on a single local **`24 GB` PHC GPU** with zero per-query cloud API cost and local **DPDP 2025** privacy.

---

## HealthBench Professional (`525` Tasks)

<p align="center">
  <img src="./assets/healthbench_frontier.png" alt="HealthBench Professional Full 525-Task Reference Comparison" width="100%" />
</p>

> **Methodology Note:** **`MedHawk-9B-v0.1`** was evaluated locally across **all 525 tasks** of [`openai/healthbench-professional`](https://huggingface.co/datasets/openai/healthbench-professional) (`greedy`, `enable_thinking=True`, `max_new_tokens=3072`, clean `</think>` extraction, `69.9%` think-closed) using open-weight [`FreedomIntelligence/HuatuoGPT-3-Grader-8B`](https://huggingface.co/FreedomIntelligence/HuatuoGPT-3-Grader-8B) (**`65.42%` clipped / `62.64%` raw**, zero paid APIs). Kaggle leaderboard bars (22 Dec 2026, `gpt-5.4-low`; `#1: Claude Sonnet 5.6 Max` `72.4%`) are shown for **contextual scale reference only**. Full JSON reports live on [Hugging Face](https://huggingface.co/supreme-777/MedHawk-9B-v0.1/tree/main/evals).

---

## Clinical & Safety Highlights

<p align="center">
  <img src="./assets/clinical_highlights.png" alt="HealthBench Pro Domain Breakdown & Indian Clinical Strengths" width="100%" />
</p>

---

## Architecture & Pure-RL Stack

<p align="center">
  <img src="./assets/architecture_diagram.png" alt="MedHawk-9B System & Pure-RL Training Architecture" width="100%" />
</p>

- **Language/Reasoning Separation:** `MedHawk-9B` stays **100% pure clinical English** internally; all regional voice/translation runs externally (`Asterisk/Pipecat` → `AudioX` → Medical Glossary Lock → `IndicTrans2` → `Indic-Speak`).
- **Zero-SFT Pure RL:** `HuatuoGPT-3-9B` (`Qwen3.5` hybrid GDN) + BF16 LoRA (`r=32`, `α=64`), 5-channel decoupled **`GDPO + CISPO`**, hard binary safety veto, `30%` `OnePO-Medical-20K` replay.
- **DPDP 2025 Zero-Egress Perimeter & Offline RAG:** `TextPIIRedactor` (`CC-BY-4.0`) + `Llama-Prompt-Guard-2-22M` + local SQLite/DuckDB (`5,610` DDI pairs, PMBI Jan Aushadhi, CDSCO NSQ, `BODHI-S/M` via `parrotlet-e`, ABDM FHIR R4 validator).
- **Data Hygiene:** `5,618` pure-EN Indian prompts, `221` 13-gram leaks stripped, **0 leakage verified**.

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

## Phased Roadmap

- [x] **Phase 1 · `MedHawk-9B-v0.1` *(Live — Dec 29, 2026)*** — Zero-leakage dataset, offline DDI/FHIR sandbox, Apache-2.0 weights on HF, full 525-task HealthBench Pro (`65.42%`, local judge).
- [ ] **Phase 2 · Prototype Demo *(Jan 9, 2027)*** — Live 2G vernacular voice demo (`AudioX` + Glossary Lock + `IndicTrans2` + `Pipecat` + `Indic-Speak`), active DPDP/Schedule H firewalls, expanded PMBI/`BODHI-S/M` RAG, scheme matcher, and 5-line **SBAR** + 1-click Rx Approval PHC doctor dashboard.
- [ ] **Phase 3 · `MedHawk-9B-Max` *(National Scale)*** — 350–500 step multi-turn OPD self-play RL, `Pass@4`/Donor Grafting, Stage-2 `<think>` voice compression, FP8/GGUF (`q4_k_m`) edge exports, official `gpt-5.4-low` eval & ABDM FHIR R4 v6.5.0 sandbox certification.

---

<p align="center">
  <img src="./assets/medhawk_logo.png" alt="MedHawk Emblem" width="84" />
</p>

<div align="center">
<sub>
<b>Research &amp; Safety Notice:</b> Research &amp; clinician-supervised evaluation only—not a medical device. ABDM/MoHFW integrations are sandbox-ready connectors only (no live government write-access claimed).<br/>
<b>License:</b> Apache-2.0 (<a href="./LICENSE">LICENSE</a>) &middot; Third-party attributions in <a href="./THIRD_PARTY_LICENSES.md">THIRD_PARTY_LICENSES.md</a>.
</sub>
</div>

```bibtex
@misc{medhawk_2026,
  title  = {MedHawk: India's Closed-Loop National AI Health Infrastructure (MedHawk-9B)},
  author = {Saketh Yalla (Supremedev7 / supreme-777)},
  year   = {2026},
  url    = {https://github.com/Supremedev7/MedHawk}
}
```
