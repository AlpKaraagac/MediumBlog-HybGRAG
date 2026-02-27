#!/usr/bin/env python3
"""
kitchensink_stark_baseline.py

A simple "kitchen sink" baseline for STaRK SKBs:

1) Retrieve some nodes/paths (graph expansion from a few seed nodes).
2) Retrieve some chunks (text VSS top-K).
3) Dump both into an LLM prompt.
4) Hope the LLM ignores the junk (or at least picks the right candidate).

This script is meant to be simple so to compare:
- Pure VSS
- HybGRAG-style hybrid loop (see hybgrag_stark_repro.py)
- This naive "combine graph + text" baseline

Outputs retrieval metrics (Hit@K/MRR) using STaRK's Evaluator.

Notes:
- To avoid duplicate embedding/index code, this script imports utilities from hybgrag_stark_repro.py.
- LLM use is optional. If --use-llm=0, it returns the union of (text topK) and (graph candidate set scored by similarity).
"""

from __future__ import annotations

import argparse
import json
import os
import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Set, Tuple

import torch
from tqdm import tqdm

from stark_qa import load_qa, load_skb
from stark_qa.evaluator import Evaluator

from stark_compat import get_llm_output, get_query_embedding

# Reuse utilities from the HybGRAG scaffold (same folder)
from hybgrag_stark_repro import (
    EmbIndex,
    auto_find_emb_files,
    load_pt_dict,
    parse_json_object,
    set_seed,
    _safe_int_list,
    _compact_ws,
    build_ego_graph,
    reconstruct_path,
)


@dataclass
class Config:
    dataset: str
    split: str
    test_ratio: float
    emb_dir: str
    doc_emb_path: Optional[str]
    query_emb_path: Optional[str]
    emb_model: str
    device: str
    dtype: str

    # retrieval sizes
    text_topk: int
    graph_seed_k: int
    graph_hops: int
    graph_rel_types: List[str]
    graph_max_nodes: int

    # kitchen sink packing
    max_docs_in_prompt: int
    max_paths_in_prompt: int

    # LLM selection
    use_llm: bool
    llm_model: str
    llm_temperature: float
    llm_max_tokens: int

    max_questions: int
    save_jsonl: Optional[str]
    verbose: bool


def get_split_indices(qa_dataset, split: str, test_ratio: float) -> List[int]:
    split = split.lower()
    if split == "human_generated_eval":
        idx = qa_dataset.get_idx_split()
        if "human_generated_eval" not in idx:
            raise ValueError("human_generated_eval split not available (load_qa(..., human_generated_eval=True)).")
        return idx["human_generated_eval"].tolist()
    idx = qa_dataset.get_idx_split(test_ratio=test_ratio)
    if split not in idx:
        raise ValueError(f"Split {split!r} not found. Available: {list(idx.keys())}")
    return idx[split].tolist()


def graph_candidates(
    skb,
    seeds: List[int],
    rel_types: List[str],
    hops: int,
    max_nodes: int,
    candidate_filter: Optional[Set[int]] = None,
) -> Tuple[Set[int], List[str]]:
    """
    Expand ego-graphs from each seed and return union of nodes (restricted to candidates if provided).
    Also returns a few example paths for prompt context.
    """
    paths: List[str] = []
    union_nodes: Set[int] = set()

    for s in seeds:
        ego = build_ego_graph(skb, seed=int(s), rel_types=rel_types, num_hops=hops, max_nodes=max_nodes)
        nodes = ego.nodes
        if candidate_filter is not None:
            nodes = set(nodes).intersection(candidate_filter)
        union_nodes |= set(nodes)

        # sample a couple target nodes to create example paths
        if len(paths) < 20:
            for t in list(nodes)[:5]:
                p = reconstruct_path(ego, int(t))
                if p:
                    paths.append(" | ".join(p))

    return union_nodes, paths


def llm_choose(
    question: str,
    candidates: List[Tuple[int, str]],
    paths: List[str],
    model: str,
    temperature: float,
    max_tokens: int,
) -> List[int]:
    """
    Ask an LLM to pick / rank candidate node_ids given the question and evidence.
    Output JSON only:
      {"ranked_ids": [<node_id>, ...], "reason": "..."}
    """
    docs_blob = "\n\n".join(
        [f"[Candidate {i}] node_id={nid}\n{doc}" for i, (nid, doc) in enumerate(candidates, start=1)]
    )
    paths_blob = "\n".join(paths) if paths else "(none)"

    prompt = f"""
You are answering a question over a semi-structured knowledge base.

You are given:
- the question
- graph paths (may be noisy)
- candidate documents attached to node_ids (may be noisy)

Task:
Return a ranking of node_ids most likely to answer the question.
Output JSON only: {{"ranked_ids":[...], "reason":"short"}}

Question:
{question}

Graph paths:
{paths_blob}

Candidate documents:
{docs_blob}
""".strip()

    raw = get_llm_output(prompt, model=model, temperature=temperature, max_tokens=max_tokens, json_object=True)
    obj = parse_json_object(raw) or {"ranked_ids": []}

    ranked = obj.get("ranked_ids") or []
    out: List[int] = []
    for x in ranked:
        try:
            out.append(int(x))
        except Exception:
            continue
    # dedupe and keep only those we provided
    allow = {nid for nid, _ in candidates}
    dedup: List[int] = []
    for nid in out:
        if nid in allow and nid not in dedup:
            dedup.append(nid)
    return dedup


def main(cfg: Config) -> None:
    set_seed(42)

    # Load data
    human_eval = (cfg.split.lower() == "human_generated_eval")
    qa = load_qa(cfg.dataset, human_generated_eval=human_eval)
    skb = load_skb(cfg.dataset, download_processed=True)

    candidate_ids = list(map(int, skb.get_candidate_ids()))
    candidate_set = set(candidate_ids)
    evaluator = Evaluator(candidate_ids)

    # Locate embeddings
    doc_path = cfg.doc_emb_path
    qry_path = cfg.query_emb_path
    if doc_path is None or qry_path is None:
        emb_dirs: List[str] = []
        if cfg.emb_dir:
            emb_dirs.append(cfg.emb_dir)
        emb_dirs.append(os.path.join(os.path.dirname(__file__), "stark", "emb"))

        seen: Set[str] = set()
        for d in emb_dirs:
            ad = os.path.abspath(d)
            if ad in seen:
                continue
            seen.add(ad)
            auto_doc, auto_qry = auto_find_emb_files(ad, cfg.dataset, cfg.emb_model)
            doc_path = doc_path or auto_doc
            qry_path = qry_path or auto_qry
            if doc_path and qry_path:
                break

    if not doc_path:
        raise SystemExit("Could not find doc embeddings. Provide --doc-emb-path or --emb-dir containing candidate_emb_dict.pt.")

    doc_dict = load_pt_dict(doc_path)
    qry_dict = load_pt_dict(qry_path) if qry_path else {}

    device = cfg.device
    if device == "cuda" and not torch.cuda.is_available():
        device = "cpu"
    emb_index = EmbIndex.from_dict(doc_dict, ids=candidate_ids, dtype=cfg.dtype, device=device)

    # Split selection
    split_indices = get_split_indices(qa, cfg.split, cfg.test_ratio)
    if cfg.max_questions > 0:
        split_indices = split_indices[: cfg.max_questions]

    # Logging
    jsonl_f = open(cfg.save_jsonl, "w", encoding="utf-8") if cfg.save_jsonl else None

    metrics_acc = {"mrr": [], "hit@1": [], "hit@5": [], "recall@20": []}
    try:
        for ds_idx in tqdm(split_indices, desc=f"KitchenSink STaRK-{cfg.dataset}:{cfg.split}"):
            question, qid, answer_ids, _meta = qa[ds_idx]
            answer_ids_t = torch.LongTensor(_safe_int_list(answer_ids))

            # query embedding
            if qid in qry_dict:
                q_emb = qry_dict[qid].float().view(-1)
            else:
                q_emb = get_query_embedding(question, model=cfg.emb_model)

            # Step 2: retrieve chunks (text VSS)
            text_ids, text_scores = emb_index.topk(q_emb, k=cfg.text_topk)

            # Step 1: retrieve some nodes/paths (graph expansion from seeds)
            seeds = text_ids[: cfg.graph_seed_k]  # simplest seed choice
            graph_nodes, graph_paths = graph_candidates(
                skb=skb,
                seeds=seeds,
                rel_types=cfg.graph_rel_types,
                hops=cfg.graph_hops,
                max_nodes=cfg.graph_max_nodes,
                candidate_filter=candidate_set,
            )

            # Score graph nodes by similarity (so we have a retrieval list even without LLM)
            graph_nodes_list = list(graph_nodes)
            graph_ids, graph_scores = emb_index.topk(q_emb, k=cfg.text_topk, restrict_ids=graph_nodes_list)

            # Combine candidate pool
            pool: List[int] = []
            for nid in text_ids:
                if nid not in pool:
                    pool.append(nid)
            for nid in graph_ids:
                if nid not in pool:
                    pool.append(nid)

            # Step 3: dump everything into prompt (optional)
            prompt_candidates: List[Tuple[int, str]] = []
            for nid in pool[: cfg.max_docs_in_prompt]:
                try:
                    doc = skb.get_doc_info(int(nid), compact=True, add_rel=False)
                except TypeError:
                    doc = skb.get_doc_info(int(nid))
                prompt_candidates.append((int(nid), _compact_ws(str(doc))[:2000]))

            prompt_paths = graph_paths[: cfg.max_paths_in_prompt]

            ranked_ids: List[int] = []
            if cfg.use_llm:
                ranked_ids = llm_choose(
                    question=question,
                    candidates=prompt_candidates,
                    paths=prompt_paths,
                    model=cfg.llm_model,
                    temperature=cfg.llm_temperature,
                    max_tokens=cfg.llm_max_tokens,
                )

            # Step 4: produce a final ranking dict for Evaluator
            final_order: List[int] = []
            if ranked_ids:
                for nid in ranked_ids:
                    if nid not in final_order:
                        final_order.append(nid)
            for nid in pool:
                if nid not in final_order:
                    final_order.append(nid)

            pred: Dict[int, float] = {}
            for r, nid in enumerate(final_order[: max(20, cfg.text_topk)]):
                pred[int(nid)] = 1.0 / float(1 + r)

            metrics = evaluator(pred, answer_ids_t, metrics=list(metrics_acc.keys()))
            for k, v in metrics.items():
                metrics_acc[k].append(float(v))

            if jsonl_f:
                jsonl_f.write(json.dumps({
                    "qid": int(qid),
                    "query": question,
                    "answer_ids": _safe_int_list(answer_ids),
                    "text_topk": text_ids,
                    "graph_topk": graph_ids,
                    "pool": pool,
                    "llm_ranked": ranked_ids,
                    "final_order": final_order,
                    "paths": prompt_paths,
                    "metrics": metrics,
                }, ensure_ascii=False) + "\n")
    finally:
        if jsonl_f:
            jsonl_f.close()

    def mean(xs: List[float]) -> float:
        return float(sum(xs) / max(1, len(xs)))

    print("\n=== Aggregate metrics (KitchenSink) ===")
    for k, xs in metrics_acc.items():
        print(f"{k:>10}: {mean(xs):.4f}  (n={len(xs)})")


def parse_args() -> Config:
    p = argparse.ArgumentParser(description="Naive 'kitchen sink' graph+text baseline on STaRK.")
    p.add_argument("--dataset", default="mag", choices=["mag", "prime", "amazon"])
    p.add_argument("--split", default="test")
    p.add_argument("--test-ratio", type=float, default=0.1)
    p.add_argument("--emb-dir", default="emb")
    p.add_argument("--doc-emb-path", default=None)
    p.add_argument("--query-emb-path", default=None)
    p.add_argument("--emb-model", default="text-embedding-ada-002")

    p.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    p.add_argument("--dtype", default="float16", choices=["float32", "float16", "bfloat16"])

    p.add_argument("--text-topk", type=int, default=20, help="How many text VSS hits to take.")
    p.add_argument("--graph-seed-k", type=int, default=3, help="How many VSS hits to use as graph seeds.")
    p.add_argument("--graph-hops", type=int, default=2, help="Ego-graph hop radius.")
    p.add_argument("--graph-rel-types", nargs="*", default=["*"], help='Relation types to traverse, "*" for any.')
    p.add_argument("--graph-max-nodes", type=int, default=50_000)

    p.add_argument("--max-docs-in-prompt", type=int, default=12)
    p.add_argument("--max-paths-in-prompt", type=int, default=8)

    p.add_argument("--use-llm", type=int, default=0, help="0/1. If 1, ask LLM to rank candidates.")
    p.add_argument("--llm-model", default="gemini-3.0-flash")
    p.add_argument("--llm-temperature", type=float, default=0.2)
    p.add_argument("--llm-max-tokens", type=int, default=512)

    p.add_argument("--max-questions", type=int, default=200)
    p.add_argument("--save-jsonl", default=None)
    p.add_argument("--verbose", action="store_true")

    a = p.parse_args()
    return Config(
        dataset=a.dataset,
        split=a.split,
        test_ratio=a.test_ratio,
        emb_dir=a.emb_dir,
        doc_emb_path=a.doc_emb_path,
        query_emb_path=a.query_emb_path,
        emb_model=a.emb_model,
        device=a.device,
        dtype=a.dtype,
        text_topk=a.text_topk,
        graph_seed_k=a.graph_seed_k,
        graph_hops=a.graph_hops,
        graph_rel_types=list(a.graph_rel_types),
        graph_max_nodes=a.graph_max_nodes,
        max_docs_in_prompt=a.max_docs_in_prompt,
        max_paths_in_prompt=a.max_paths_in_prompt,
        use_llm=bool(a.use_llm),
        llm_model=a.llm_model,
        llm_temperature=a.llm_temperature,
        llm_max_tokens=a.llm_max_tokens,
        max_questions=a.max_questions,
        save_jsonl=a.save_jsonl,
        verbose=a.verbose,
    )


if __name__ == "__main__":
    cfg = parse_args()
    main(cfg)
