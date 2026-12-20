# Fine-tuning Llama-3.2-3B for math word problems with QLoRA + RAG

![python](https://img.shields.io/badge/python-3.10%2B-blue)
![model](https://img.shields.io/badge/base-Llama--3.2--3B--Instruct-purple)
![peft](https://img.shields.io/badge/PEFT-QLoRA%20r%3D16-orange)
![license](https://img.shields.io/badge/license-MIT-green)

Small language models often get grade-school math wrong, especially when a problem is noisy or takes several steps.
This project:
- fine-tunes **Llama-3.2-3B-Instruct** with **4-bit QLoRA** on ASDiv-A, training **9.2M parameters (0.29% of the model)** on
  a single free T4 GPU
- adds **retrieval-augmented generation** that shows the model worked examples of similar problems
- compares four systems: a rule-based solver, the base model, the fine-tuned model, and fine-tuned + RAG

*Practical AI course project, University of New Hampshire, Spring 2025 (team of 3). I built the fine-tuning, RAG and
evaluation pipeline in this repo.*

## Results

<p align="center"><img src="docs/v1_stress_test.png" width="760" alt="Problems solved out of 5 per set: rule-based 3/0/1, base 5/2/0, fine-tuned 5/3/0, fine-tuned plus RAG 5/4/3"></p>

| System | ASDiv sample | With typos | Very hard (multi-step) | **Total** |
|---|---:|---:|---:|---:|
| Rule-based solver | 3/5 | 0/5 | 1/5 | 4/15 |
| Base Llama-3.2-3B | 5/5 | 2/5 | 0/5 | 7/15 |
| QLoRA fine-tuned | 5/5 | 3/5 | 0/5 | 8/15 |
| **Fine-tuned + RAG** | 5/5 | **4/5** | **3/5** | **12/15** |

**What it shows.** Easy problems are solved by every model. The systems separate on noisy and multi-step inputs: the
base model solved none of the hand-written multi-step problems, and fine-tuned + RAG solved 3 of 5.

**Read this before quoting the numbers.** This v1 test has only 5 problems per set, so it shows a direction, not a
measurement. A re-audit of the course-project evaluation found three problems, and [v2](#v2-leak-free-evaluation-ready-to-run)
fixes all of them:
1. **Retrieval leakage.** The original RAG index held *all* of ASDiv-A with answers, so the "ASDiv sample" RAG score
   can come from retrieving the same problem. The hand-written very-hard set isn't in ASDiv, so its 0 → 3 jump isn't
   affected.
2. **Prompt mismatch.** The fine-tuned model was trained to reason step by step ("Chain of Thought: … Answer:"), but the
   evaluation asked for "only the final answer" with a 10-token limit. That undersells fine-tuning.
3. **An answer-key error.** "How many passed at least one subject?" is 95, not 70.

## How it works

```mermaid
flowchart LR
    D[(ASDiv-A<br/>1,218 problems)] -->|seed-42 split| TR[train 974]
    D --> TE[held-out test 244]
    TR -->|"QLoRA: 4-bit NF4 base,<br/>LoRA r=16 on q/k/v/o,<br/>4 epochs, lr 1e-5"| FT[fine-tuned<br/>Llama-3.2-3B]
    TR -->|BGE-small embeddings| IX[(vector index)]
    Q[new problem] --> IX
    IX -->|top-3 similar solved problems| P[prompt with<br/>worked examples]
    Q --> P
    P --> FT --> A[step-by-step answer]
```

| Training setup | |
|---|---|
| Base model | `meta-llama/Llama-3.2-3B-Instruct`, loaded in 4-bit NF4 with double quantization (bitsandbytes) |
| Adapter | LoRA rank 16, alpha 32, dropout 0.1, on `q_proj k_proj v_proj o_proj`: **9,175,040 trainable params** ([adapter/](adapter)) |
| Data | ASDiv-A (`MU-NLPC/Calc-asdiv_a`): 974 train / 244 held out, formatted as problem → chain of thought → answer |
| Schedule | 4 epochs, lr 1e-5 with cosine decay and 5% warm-up, effective batch 4, max length 512 |
| Hardware | one NVIDIA T4 (Google Colab). Training on CPU was estimated at about 30 hours |
| Retrieval | `BAAI/bge-small-en-v1.5` embeddings; top-k similar solved problems added to the prompt |

**What I tried along the way:**
- **TinyLlama:** handled GSM8K-style problems without training but plateaued after fine-tuning.
- **Mixing ASDiv and SVAMP in one run:** produced garbage, because the two datasets use different formats. Training on
  one clean dataset worked better.
- **Hyperparameter sweeps:** 4 epochs, lr 1e-5 and batch size 1 worked best.
- **Prompts:** six variants tested before RAG was added.

## v2: leak-free evaluation (ready to run)

[`eval/evaluate_v2.py`](eval/evaluate_v2.py) re-evaluates the systems properly:
- **Held-out test set:** the same seed-42 split used in training, so the 244 test problems were never seen during
  fine-tuning.
- **No leakage:** the RAG index is built from the 974 training problems only.
- **A 2×2 ablation:** {base, fine-tuned} × {no RAG, RAG}, which isolates what fine-tuning and retrieval each add.
- **Robustness sets:**
  - seeded typo perturbations of the test set
  - **SVAMP**, a challenge set designed to break shallow ASDiv heuristics
  - the hand-written multi-step problems, with the answer key fixed
- **The training-format prompt,** room to reason (256 tokens), Wilson 95% confidence intervals, and every prediction
  saved.

The pipeline was checked end to end on a laptop with a tiny model. The full run needs a GPU: open
[`notebooks/05_eval_v2_colab.ipynb`](notebooks/05_eval_v2_colab.ipynb) on a free Colab T4. It takes about 1–2 hours.

```bash
pip install -r requirements.txt
export HF_TOKEN=...                       # account must accept the Llama 3.2 license
python eval/evaluate_v2.py --out results/v2
python eval/make_charts.py results/v2/summary.json
```

## Repository layout

```
notebooks/  01 fine-tune (QLoRA) · 02 base-model eval · 03 fine-tuned eval · 04 RAG + fine-tuned · 05 v2 eval on Colab
adapter/    trained LoRA adapter (safetensors, 35 MB): load with peft on top of Llama-3.2-3B-Instruct
eval/       evaluate_v2.py (leak-free 2×2 evaluation) · make_charts.py
data/       v1 stress-test sets (ASDiv sample, typo'd copy, hand-written multi-step)
docs/       charts
```

## Use the adapter

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

base = "meta-llama/Llama-3.2-3B-Instruct"
tok = AutoTokenizer.from_pretrained(base)
model = PeftModel.from_pretrained(AutoModelForCausalLM.from_pretrained(base, device_map="auto"), "adapter")
prompt = "Solve the following problem step by step.\n\nProblem: Ellen has six more balls than Marin. Marin has nine balls. How many balls does Ellen have?\nChain of Thought:"
print(tok.decode(model.generate(**tok(prompt, return_tensors="pt").to(model.device), max_new_tokens=128)[0]))
```

## License

Code: MIT. The adapter is a derivative of Llama 3.2 and is subject to the
[Llama 3.2 Community License](https://huggingface.co/meta-llama/Llama-3.2-3B-Instruct/blob/main/LICENSE.txt).
ASDiv-A and SVAMP keep their own licenses.

Built by **Srujan Reddy Anugu** · [LinkedIn](https://linkedin.com/in/srujan-reddy-48398924a) · [GitHub](https://github.com/srujanreddy07)
