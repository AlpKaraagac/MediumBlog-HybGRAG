# STaRK Blog Experiments (Simple HybGRAG-Style)

This repo is set up for quick blog-post experiments, not full reproduction.

It compares:
- `VSS` (text-only baseline)
- `HybridRM` (graph restrict -> text rerank)
- `Router+Critic` (HybGRAG-shaped loop)
- `KitchenSink` (naive graph+text pooling)

## TL;DR
1. Install deps.
2. Edit static settings in `blog_config.py`.
3. Run:
```bash
python run_retrieval_experiments.py
```

That is the default workflow.

---

## Files
- `blog_config.py`: static settings for the whole sweep.
- `run_retrieval_experiments.py`: one-command runner (reads `blog_config.py`).
- `hybgrag_stark_repro.py`: HybGRAG-shaped scaffold.
- `kitchensink_stark_baseline.py`: naive baseline.
- `stark_compat.py`: compatibility helpers for `stark_qa` versions + Gemini fallback logic.

---

## 1) Install
Python `3.10+` recommended.

```bash
pip install -U stark-qa torch tqdm
```

Download STaRK embeddings (recommended once):

```bash
git clone https://github.com/snap-stanford/stark
cd stark
pip install -r requirements.txt
python emb_download.py --dataset mag --emb_dir emb/
```

The scripts auto-check both `emb` and `stark/emb` for:
- `candidate_emb_dict.pt`
- `query_emb_dict*.pt`

---

## 2) Configure
Open `blog_config.py` and edit values directly:
- `dataset`
- `emb_dir`
- `max_questions`
- `enable_llm`
- `llm_model`

Default is already set for a small MAG blog run.

---

## 3) Run (One Command)
No LLM:

```bash
python run_retrieval_experiments.py
```

With LLM runs:

```bash
export GEMINI_API_KEY="..."
python run_retrieval_experiments.py --with-llm
```

You can also force a fallback model:

```bash
export GEMINI_FALLBACK_MODEL="gemini-2.5-flash"
```

---

## 4) Outputs
Per-query traces are written to `runs/*.jsonl`:
- `runs/vss.jsonl`
- `runs/hybrid.jsonl`
- `runs/router_threshold.jsonl`
- `runs/kitchensink.jsonl`
- optional LLM files:
- `runs/router_llm_llm.jsonl`
- `runs/kitchensink_llm.jsonl`

The runner also prints a markdown summary table:
- `mrr`
- `hit@1`
- `hit@5`
- `recall@20`

---
