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

> **Methodology Note:** **MedHawk-9B-v0.1** was evaluated locally across **all 525 tasks** of [`openai/healthbench-professional`](https://huggingface.co/datasets/openai/healthbench-professional) (`greedy`, `enable_thinking=True`, `max_new_tokens=3072`, clean `</think>` extraction, `69.9%` think-closed) using the open-weight judge [`FreedomIntelligence/HuatuoGPT-3-Grader-8B`](https://huggingface.co/FreedomIntelligence/HuatuoGPT-3-Grader-8B) (**`65.42%` clipped / `62.64%` raw**, zero paid API calls). Official Kaggle leaderboard bars (22 Dec 2026) use OpenAI's `simple-evals` `gpt-5.4-low` judge and are shown for **contextual scale reference only**. Full predictions & JSON reports live on [Hugging Face](https://huggingface.co/supreme-777/MedHawk-9B-v0.1/tree/main/evals).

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

## Roadmap

- [x] **`MedHawk-9B-v0.1` *(Preview)*** — Pure-RL BF16 LoRA adapter, 5-channel `GDPO + CISPO` hard safety veto, `100%` offline tools & `RED` recall, **`65.42%`** 525-task HealthBench Pro (local judge).
- [ ] **`MedHawk-9B-v0.2`** — Scaled RL (`flash-linear-attention` + `causal-conv1d`), `2048+` horizon, ABDM FHIR R4 v6.5.0 mastery, hardened Schedule H refusal, zero PII leakage.
- [ ] **`MedHawk-9B-v1.0` *(Full Release)*** — Multi-turn offline sandbox RL, `HuatuoGPT-3-27B` OPD polish, official `gpt-5.4-low` evaluation, FP8/GPTQ vLLM & GGUF edge exports.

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
