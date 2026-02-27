#!/usr/bin/env python3
"""
hybgrag_stark_repro.py

A single-file, reproduction scaffold for the HybGRAG retrieval loop on STaRK.

What it includes (matching HybGRAG's high-level algorithm):
- Retriever bank:
  - TextRM: Vector Similarity Search (VSS) over candidate docs.
  - HybridRM: Graph-restrict (ego-graph expansion + optional intersection) -> VSS rerank.
- Router:
  - heuristic router OR an optional LLM router (via the local stark_compat wrapper).
- Critic:
  - none / threshold / oracle / optional LLM validator (binary accept/reject)
  - heuristic feedback loop to refine the next iteration.

What it does NOT fully replicate (by design, to keep it runnable and inexpensive):
- High-quality entity/relation identification with few-shot ICL like the paper.
- A dedicated LLM "commenter" trained with curated experiences (Table 4 in HybGRAG).
- Exact implementation details and hyperparameters used in the authors' code.
"""

from __future__ import annotations

import argparse
import ast
import dataclasses
import glob
import json
import os
import random
import re
import sys
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

import torch
from tqdm import tqdm

from stark_qa import load_qa, load_skb
from stark_qa.evaluator import Evaluator

from stark_compat import get_llm_output, get_query_embedding


# ---------------------------
# Utilities
# ---------------------------

def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _norm(x: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    return x / (x.norm(p=2) + eps)


def _safe_int_list(x) -> List[int]:
    if x is None:
        return []
    if isinstance(x, (list, tuple)):
        return [int(v) for v in x]
    return [int(x)]


def _compact_ws(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()


def _extract_first_json_object(s: str) -> Optional[str]:
    start = s.find("{")
    if start < 0:
        return None

    depth = 0
    in_str = False
    quote = ""
    esc = False
    for i, ch in enumerate(s[start:], start=start):
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == quote:
                in_str = False
            continue

        if ch in ("'", '"'):
            in_str = True
            quote = ch
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return s[start : i + 1]
    return None


def parse_json_object(raw) -> Optional[dict]:
    if isinstance(raw, dict):
        return raw
    if raw is None:
        return None

    s = str(raw).strip()
    if not s:
        return None

    fence = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", s, flags=re.IGNORECASE)
    if fence:
        s = fence.group(1).strip()

    candidates: List[str] = [s]
    obj_text = _extract_first_json_object(s)
    if obj_text and obj_text not in candidates:
        candidates.append(obj_text)

    for cand in candidates:
        c = cand.strip()
        if not c:
            continue
        c2 = re.sub(r",\s*([}\]])", r"\1", c)

        for parser_input in (c, c2):
            try:
                obj = json.loads(parser_input)
                if isinstance(obj, dict):
                    return obj
            except Exception:
                pass
            try:
                obj = ast.literal_eval(parser_input)
                if isinstance(obj, dict):
                    return obj
            except Exception:
                pass

    return None


def find_first(patterns: Sequence[str]) -> Optional[str]:
    for p in patterns:
        hits = glob.glob(p, recursive=True)
        if hits:
            hits_sorted = sorted(hits, key=lambda x: (len(x), x))
            return hits_sorted[0]
    return None


def auto_find_emb_files(emb_dir: str, dataset: str, emb_model: str) -> Tuple[Optional[str], Optional[str]]:
    """
    Best-effort discovery of candidate and query embedding dicts produced by STaRK's emb_download.py.

    Because folder layouts can vary across versions, we scan for common filenames.
    """
    emb_dir = os.path.abspath(emb_dir)
    doc_patterns = [
        os.path.join(emb_dir, "**", dataset, "**", emb_model, "**", "candidate_emb_dict.pt"),
        os.path.join(emb_dir, "**", dataset, "**", "candidate_emb_dict.pt"),
        os.path.join(emb_dir, "**", emb_model, "**", "candidate_emb_dict.pt"),
        os.path.join(emb_dir, "**", "candidate_emb_dict.pt"),
    ]
    query_patterns = [
        os.path.join(emb_dir, "**", dataset, "**", emb_model, "**", "query_emb_dict.pt"),
        os.path.join(emb_dir, "**", dataset, "**", emb_model, "**", "query_emb_dict*.pt"),
        os.path.join(emb_dir, "**", dataset, "**", "query_emb_dict*.pt"),
        os.path.join(emb_dir, "**", emb_model, "**", "query_emb_dict*.pt"),
        os.path.join(emb_dir, "**", "query_emb_dict*.pt"),
    ]
    doc = find_first(doc_patterns)
    qry = find_first(query_patterns)
    return doc, qry


def load_pt_dict(path: str) -> Dict[int, torch.Tensor]:
    obj = torch.load(path, map_location="cpu")
    if isinstance(obj, dict):
        # try to coerce keys to int
        out: Dict[int, torch.Tensor] = {}
        for k, v in obj.items():
            try:
                ik = int(k)
            except Exception:
                continue
            out[ik] = v.detach().cpu() if isinstance(v, torch.Tensor) else torch.tensor(v)
        return out
    raise ValueError(f"Expected a dict in {path}, got {type(obj)}")


# ---------------------------
# Embedding index
# ---------------------------

@dataclass
class EmbIndex:
    ids: List[int]
    mat: torch.Tensor  # [N, D], normalized
    id2pos: Dict[int, int]

    @classmethod
    def from_dict(
        cls,
        emb_dict: Dict[int, torch.Tensor],
        ids: Sequence[int],
        dtype: str = "float32",
        device: str = "cpu",
    ) -> "EmbIndex":
        dtype_map = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}
        if dtype not in dtype_map:
            raise ValueError(f"Unsupported dtype {dtype}. Choose from {list(dtype_map)}.")

        rows = []
        kept_ids = []
        for i in ids:
            if i not in emb_dict:
                continue
            v = emb_dict[i].view(-1).to(dtype_map[dtype])
            rows.append(v)
            kept_ids.append(int(i))
        if not rows:
            raise RuntimeError("No embeddings found for provided ids. Check embedding files / dataset match.")

        mat = torch.stack(rows, dim=0)
        mat = mat / (mat.norm(dim=1, keepdim=True) + 1e-12)
        mat = mat.to(device)

        id2pos = {nid: p for p, nid in enumerate(kept_ids)}
        return cls(ids=kept_ids, mat=mat, id2pos=id2pos)

    @torch.no_grad()
    def topk(
        self,
        q: torch.Tensor,
        k: int,
        restrict_ids: Optional[Sequence[int]] = None,
        chunk_size: int = 50_000,
    ) -> Tuple[List[int], List[float]]:
        """
        Cosine top-k against full matrix or a restricted subset.

        For restrict_ids we compute scores only for those ids (still in chunks).
        """
        q = _norm(q.view(-1).to(self.mat.device).to(self.mat.dtype))
        k = int(k)

        if restrict_ids is None:
            scores = (self.mat @ q).float()
            vals, idx = torch.topk(scores, k=min(k, scores.numel()))
            out_ids = [self.ids[i] for i in idx.tolist()]
            out_scores = vals.tolist()
            return out_ids, out_scores

        # restricted
        pos = [self.id2pos[i] for i in restrict_ids if i in self.id2pos]
        if not pos:
            return [], []
        pos_t = torch.tensor(pos, device=self.mat.device, dtype=torch.long)

        best_vals = []
        best_ids = []

        # chunk over positions to keep memory stable
        for start in range(0, pos_t.numel(), chunk_size):
            chunk_pos = pos_t[start:start + chunk_size]
            chunk_mat = self.mat.index_select(0, chunk_pos)
            chunk_scores = (chunk_mat @ q).float()
            vals, rel_idx = torch.topk(chunk_scores, k=min(k, chunk_scores.numel()))
            cand_pos = chunk_pos.index_select(0, rel_idx)
            best_vals.append(vals)
            best_ids.append(cand_pos)

        all_vals = torch.cat(best_vals, dim=0)
        all_pos = torch.cat(best_ids, dim=0)

        vals, rel_idx = torch.topk(all_vals, k=min(k, all_vals.numel()))
        final_pos = all_pos.index_select(0, rel_idx)
        out_ids = [self.ids[int(p)] for p in final_pos.tolist()]
        out_scores = vals.tolist()
        return out_ids, out_scores


# ---------------------------
# Graph narrowing (HybridRM)
# ---------------------------

@dataclass
class EgoGraphResult:
    nodes: Set[int]
    seed: int
    parent: Dict[int, int]  # for quick path reconstruction
    parent_rel: Dict[int, str]


def build_ego_graph(
    skb,
    seed: int,
    rel_types: Sequence[str],
    num_hops: int = 2,
    max_nodes: int = 50_000,
) -> EgoGraphResult:
    """
    BFS expansion up to num_hops over specified relation types.
    rel_types may contain "*" to mean "any relation type".
    """
    rel_types = list(rel_types)
    if not rel_types or "*" in rel_types:
        rel_types = ["*"]

    visited: Set[int] = {seed}
    frontier: Set[int] = {seed}
    parent: Dict[int, int] = {}
    parent_rel: Dict[int, str] = {}

    for _ in range(num_hops):
        nxt: Set[int] = set()
        for u in frontier:
            for rt in rel_types:
                try:
                    neigh = skb.get_neighbor_nodes(u, edge_type=rt)
                except Exception:
                    neigh = []
                for v in neigh:
                    v = int(v)
                    if v in visited:
                        continue
                    visited.add(v)
                    parent[v] = u
                    parent_rel[v] = rt
                    nxt.add(v)
                    if len(visited) >= max_nodes:
                        return EgoGraphResult(nodes=visited, seed=seed, parent=parent, parent_rel=parent_rel)
        frontier = nxt
        if not frontier:
            break

    return EgoGraphResult(nodes=visited, seed=seed, parent=parent, parent_rel=parent_rel)


def reconstruct_path(ego: EgoGraphResult, target: int, max_len: int = 6) -> List[str]:
    """Return a simple verbalized path seed -> ... -> target, using stored parents."""
    target = int(target)
    if target == ego.seed:
        return [str(ego.seed)]
    if target not in ego.parent:
        return []

    nodes = [target]
    rels = []
    cur = target
    while cur != ego.seed and cur in ego.parent and len(nodes) < max_len:
        rels.append(ego.parent_rel.get(cur, "*"))
        cur = ego.parent[cur]
        nodes.append(cur)

    nodes = list(reversed(nodes))
    rels = list(reversed(rels))

    path = []
    for i in range(len(rels)):
        path.append(f"{nodes[i]} --[{rels[i]}]--> {nodes[i+1]}")
    return path


# ---------------------------
# Router / Critic (LLM optional)
# ---------------------------

REL_HINTS_MAG = {
    "author___writes___paper": [r"\bauthor\b", r"\bwrote\b", r"\bwritten by\b", r"\bpapers? by\b"],
    "paper___cites___paper": [r"\bcite[sd]?\b", r"\breference[sd]?\b"],
    "paper___has_topic___field_of_study": [r"\btopic\b", r"\bfield of study\b", r"\barea\b", r"\babout\b"],
    "author___affiliated_with___institution": [r"\baffiliat", r"\binstitution\b", r"\buniversity\b", r"\bcollege\b"],
}


def heuristic_router(dataset: str, question: str) -> Tuple[str, List[Dict[str, str]], List[str]]:
    """
    Very lightweight router:
    - If we see relational hints, choose hybrid; otherwise text.
    - For now, entities are left empty; seeds will be derived from initial VSS.
    """
    q = question.lower()
    rels: List[str] = []
    if dataset == "mag":
        for rel, pats in REL_HINTS_MAG.items():
            if any(re.search(p, q) for p in pats):
                rels.append(rel)
    selection = "hybrid" if rels else "text"
    entities: List[Dict[str, str]] = []
    return selection, entities, rels


def llm_router(
    question: str,
    entity_types: Sequence[str],
    relation_types: Sequence[str],
    feedback: str,
    model: str,
    temperature: float,
    max_tokens: int,
) -> Tuple[str, List[Dict[str, str]], List[str]]:
    """
    Ask an LLM to output JSON:
      {"selection":"text|hybrid", "entities":[{"type":"...", "name":"..."}], "relations":["..."]}
    """
    prompt = f"""
You are a routing agent for retrieval on a Semi-Structured Knowledge Base (SKB).

Task:
1) Identify topic entities mentioned in the question. Each entity must have:
   - type: one of {list(entity_types)}
   - name: the surface form as it appears in the question
2) Identify useful relation types to traverse in the SKB. Each relation must be one of:
   {list(relation_types)}
3) Decide selection:
   - "text" if the question can likely be answered from a single document without graph constraints,
   - "hybrid" if graph structure/relations are needed to narrow the search space or satisfy constraints.

Important:
- Output MUST be valid JSON with keys: selection, entities, relations.
- If you cannot find any entity, output entities=[] and usually selection="text".
- If feedback is provided, incorporate it to refine your extraction.

Feedback (may be empty): {feedback!r}

Question: {question!r}

Return JSON only.
""".strip()

    raw = get_llm_output(prompt, model=model, temperature=temperature, max_tokens=max_tokens, json_object=True)
    obj = parse_json_object(raw) or {"selection": "text", "entities": [], "relations": []}

    sel = str(obj.get("selection", "text")).lower().strip()
    if sel not in ("text", "hybrid"):
        sel = "text"
    ents = obj.get("entities") or []
    rels = obj.get("relations") or []

    # sanitize
    ents_out: List[Dict[str, str]] = []
    for e in ents:
        if not isinstance(e, dict):
            continue
        et = str(e.get("type", "")).strip()
        nm = str(e.get("name", "")).strip()
        if et and nm:
            ents_out.append({"type": et, "name": nm})

    rels_out = [str(r).strip() for r in rels if str(r).strip() in set(relation_types)]
    return sel, ents_out, rels_out


def llm_validator(
    question: str,
    top_docs: List[Tuple[int, str]],
    reasoning_paths: List[str],
    model: str,
    temperature: float,
    max_tokens: int,
) -> Tuple[bool, str]:
    """
    Binary validator: does the top retrieved reference meet the requirements of the question?
    """
    context_docs = "\n\n".join([f"[Doc {i}] node_id={nid}\n{doc}" for i, (nid, doc) in enumerate(top_docs, start=1)])
    context_paths = "\n".join(reasoning_paths) if reasoning_paths else "(none)"
    prompt = f"""
You are a strict validator for retrieval.

Given:
- A question
- The top retrieved document(s)
- Optional reasoning paths (graph constraints)

Decide whether the TOP document likely satisfies the question's constraints and would be a correct reference.
Return JSON only: {{"accept": true/false, "reason": "short"}}

Question: {question}

Reasoning paths:
{context_paths}

Top retrieved documents:
{context_docs}
""".strip()

    raw = get_llm_output(prompt, model=model, temperature=temperature, max_tokens=max_tokens, json_object=True)
    obj = parse_json_object(raw) or {"accept": False, "reason": "parse_error"}
    accept = bool(obj.get("accept", False))
    reason = str(obj.get("reason", "")).strip()
    return accept, reason


# ---------------------------
# Main HybGRAG-ish loop
# ---------------------------

@dataclass
class RunTrace:
    iterations: List[Dict]
    final_iteration: int


def resolve_entities_to_seeds(
    skb,
    entities: List[Dict[str, str]],
    fallback_seeds: List[int],
    max_seeds: int = 3,
) -> List[int]:
    """
    Best-effort mapping from (type,name) -> node_ids.
    Falls back to initial VSS seeds if nothing resolves.
    """
    seeds: List[int] = []

    try:
        node_attr = skb.node_attr_dict()
    except Exception:
        node_attr = {}

    for ent in entities:
        et = ent.get("type", "")
        name = ent.get("name", "")
        if not et or not name:
            continue
        keys = node_attr.get(et, [])
        if not keys:
            continue
        key = keys[0]
        # exact look-up
        try:
            ids = skb.get_node_ids_by_value(et, key, name)
        except Exception:
            ids = []
        for nid in ids:
            seeds.append(int(nid))
            if len(seeds) >= max_seeds:
                break
        if len(seeds) >= max_seeds:
            break

    # dedupe, keep order
    out = []
    for s in seeds:
        if s not in out:
            out.append(s)

    if not out:
        out = fallback_seeds[:max_seeds]
    return out


def hybrid_retrieve(
    skb,
    emb_index: EmbIndex,
    q_emb: torch.Tensor,
    seeds: List[int],
    rel_types: List[str],
    num_hops: int,
    use_intersection: bool,
    max_graph_nodes: int,
    rerank_k: int,
) -> Tuple[List[int], List[float], Dict]:
    """
    Graph-restrict -> VSS rerank over candidate docs in restricted set.
    """
    egos: List[EgoGraphResult] = []
    for s in seeds:
        egos.append(build_ego_graph(skb, seed=s, rel_types=rel_types, num_hops=num_hops, max_nodes=max_graph_nodes))

    if not egos:
        return [], [], {"ego_nodes": 0, "restricted": 0}

    if use_intersection and len(egos) > 1:
        node_set = set.intersection(*[e.nodes for e in egos])
        mode = "intersection"
    else:
        node_set = set.union(*[e.nodes for e in egos])
        mode = "union"

    # restrict to candidate ids (e.g., papers in MAG)
    try:
        candidate_ids = set(map(int, skb.get_candidate_ids()))
        restricted = list(node_set.intersection(candidate_ids))
    except Exception:
        restricted = list(node_set)

    # rerank with VSS within restricted
    ids, scores = emb_index.topk(q_emb, k=rerank_k, restrict_ids=restricted)

    debug = {
        "mode": mode,
        "num_seeds": len(seeds),
        "seed_ids": seeds,
        "rel_types": rel_types,
        "ego_nodes": [len(e.nodes) for e in egos],
        "restricted": len(restricted),
        "top_path_example": reconstruct_path(egos[0], ids[0]) if ids else [],
    }
    return ids, scores, debug


def vss_retrieve(
    emb_index: EmbIndex,
    q_emb: torch.Tensor,
    k: int,
) -> Tuple[List[int], List[float]]:
    ids, scores = emb_index.topk(q_emb, k=k)
    return ids, scores


def build_feedback(prev: Dict, accept_reason: str, heuristic: bool = True) -> str:
    """
    Minimal feedback string. If you plug in a dedicated commenter, this is where you'd do it.
    """
    if not heuristic:
        return accept_reason or ""
    sel = prev.get("selection", "")
    debug = prev.get("debug", {}) or {}
    restricted = debug.get("restricted", None)
    if sel == "hybrid" and restricted == 0:
        return "No intersection / empty restricted set. Try removing or changing entities/relations or using union instead of intersection."
    if sel == "hybrid" and restricted is not None and restricted < 10:
        return "Restricted set seems too small. Try relaxing relations or using union or increasing hop radius."
    if sel == "text":
        return "Text-only retrieval seems insufficient. Try hybrid retrieval with relations and entities."
    return accept_reason or "Retrieval rejected; refine entities/relations or switch module."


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

    top_k: int
    rerank_k: int
    seed_k: int

    retriever: str  # vss | hybrid | router
    router: str  # heuristic | llm
    critic: str  # none | threshold | oracle | llm
    threshold: float

    max_iters: int
    num_hops: int
    use_intersection: bool
    max_graph_nodes: int

    llm_model: str
    llm_temperature: float
    llm_max_tokens: int

    max_questions: int
    save_jsonl: Optional[str]
    verbose: bool


def get_split_indices(qa_dataset, split: str, test_ratio: float) -> List[int]:
    """
    Returns dataset indices (not query IDs) for the requested split.
    """
    split = split.lower()
    if split == "human_generated_eval":
        idx = qa_dataset.get_idx_split()
        if "human_generated_eval" not in idx:
            raise ValueError("human_generated_eval split not available (set human_generated_eval=True when loading QA).")
        return idx["human_generated_eval"].tolist()

    idx = qa_dataset.get_idx_split(test_ratio=test_ratio)
    if split not in idx:
        raise ValueError(f"Split {split!r} not found. Available: {list(idx.keys())}")
    return idx[split].tolist()


def main(cfg: Config) -> None:
    set_seed(42)

    # Load data (HF-backed)
    human_eval = (cfg.split.lower() == "human_generated_eval")
    qa = load_qa(cfg.dataset, human_generated_eval=human_eval)
    skb = load_skb(cfg.dataset, download_processed=True)

    entity_types = skb.node_type_lst()
    relation_types = skb.rel_type_lst()
    candidate_ids = list(map(int, skb.get_candidate_ids()))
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
        raise SystemExit(
            "Could not find doc embeddings. Provide --doc-emb-path or --emb-dir containing candidate_emb_dict.pt."
        )
    if not qry_path:
        if cfg.verbose:
            print("Warning: could not find query embeddings; will compute query embeddings via OpenAI if needed.")
        qry_dict = {}
    else:
        qry_dict = load_pt_dict(qry_path)

    doc_dict = load_pt_dict(doc_path)

    # Build embedding index over candidate ids (papers for MAG)
    device = cfg.device
    if device == "cuda" and not torch.cuda.is_available():
        device = "cpu"
    emb_index = EmbIndex.from_dict(doc_dict, ids=candidate_ids, dtype=cfg.dtype, device=device)

    # Choose split subset
    split_indices = get_split_indices(qa, cfg.split, cfg.test_ratio)
    if cfg.max_questions > 0:
        split_indices = split_indices[: cfg.max_questions]

    # Storage
    all_metrics = {"mrr": [], "hit@1": [], "hit@5": [], "recall@20": []}
    jsonl_f = open(cfg.save_jsonl, "w", encoding="utf-8") if cfg.save_jsonl else None

    try:
        for ds_idx in tqdm(split_indices, desc=f"STaRK-{cfg.dataset}:{cfg.split}"):
            query, qid, answer_ids, _meta = qa[ds_idx]
            answer_ids_t = torch.LongTensor(_safe_int_list(answer_ids))

            # Prepare query embedding
            if qid in qry_dict:
                q_emb = qry_dict[qid].float().view(-1)
            else:
                # compute embedding on the fly (requires provider API key for the selected emb model)
                q_emb = get_query_embedding(query, model=cfg.emb_model)

            trace = RunTrace(iterations=[], final_iteration=0)

            feedback = ""
            accepted = False
            final_ids: List[int] = []
            final_scores: List[float] = []
            final_pred_dict: Dict[int, float] = {}

            # Precompute VSS seeds for hybrid fallback
            seed_ids, seed_scores = vss_retrieve(emb_index, q_emb, k=max(cfg.seed_k, cfg.top_k))
            fallback_seeds = seed_ids[: cfg.seed_k]

            for t in range(cfg.max_iters):
                # Router
                if cfg.retriever == "vss":
                    selection, entities, rels = "text", [], []
                elif cfg.retriever == "hybrid":
                    selection, entities, rels = "hybrid", [], relation_types  # use all relations
                else:
                    if cfg.router == "llm":
                        selection, entities, rels = llm_router(
                            question=query,
                            entity_types=entity_types,
                            relation_types=relation_types,
                            feedback=feedback,
                            model=cfg.llm_model,
                            temperature=cfg.llm_temperature,
                            max_tokens=cfg.llm_max_tokens,
                        )
                    else:
                        selection, entities, rels = heuristic_router(cfg.dataset, query)

                # Retrieve
                debug = {}
                if selection == "hybrid":
                    seeds = resolve_entities_to_seeds(skb, entities, fallback_seeds=fallback_seeds, max_seeds=cfg.seed_k)
                    ids, scores, debug = hybrid_retrieve(
                        skb=skb,
                        emb_index=emb_index,
                        q_emb=q_emb,
                        seeds=seeds,
                        rel_types=rels or relation_types,
                        num_hops=cfg.num_hops,
                        use_intersection=cfg.use_intersection,
                        max_graph_nodes=cfg.max_graph_nodes,
                        rerank_k=cfg.rerank_k,
                    )
                    # if hybrid yields nothing, fall back to VSS
                    if not ids:
                        ids, scores = vss_retrieve(emb_index, q_emb, k=cfg.top_k)
                        selection = "text_fallback"
                else:
                    ids, scores = vss_retrieve(emb_index, q_emb, k=cfg.top_k)

                final_ids, final_scores = ids, scores
                final_pred_dict = {int(i): float(s) for i, s in zip(ids, scores)}

                # Critic / accept-reject
                accept_reason = ""
                if cfg.critic == "none":
                    accepted = True
                elif cfg.critic == "oracle":
                    accepted = bool(ids and int(ids[0]) in set(_safe_int_list(answer_ids)))
                    accept_reason = "oracle_accept" if accepted else "oracle_reject"
                elif cfg.critic == "threshold":
                    accepted = bool(scores and float(scores[0]) >= float(cfg.threshold))
                    accept_reason = f"score={scores[0]:.3f}" if scores else "no_scores"
                elif cfg.critic == "llm":
                    # Validate using top docs + (optional) one reasoning path
                    top_docs: List[Tuple[int, str]] = []
                    for nid in ids[: min(3, len(ids))]:
                        try:
                            doc = skb.get_doc_info(int(nid), compact=True, add_rel=False)
                        except TypeError:
                            # some SKBs have different signature
                            doc = skb.get_doc_info(int(nid))
                        top_docs.append((int(nid), _compact_ws(doc)[:3000]))

                    paths = []
                    if selection.startswith("hybrid") and debug.get("top_path_example"):
                        paths = debug["top_path_example"]

                    accepted, accept_reason = llm_validator(
                        question=query,
                        top_docs=top_docs,
                        reasoning_paths=paths,
                        model=cfg.llm_model,
                        temperature=0.0,  # keep deterministic
                        max_tokens=256,
                    )
                else:
                    accepted = True

                trace.iterations.append({
                    "t": t + 1,
                    "selection": selection,
                    "entities": entities,
                    "relations": rels,
                    "accepted": accepted,
                    "accept_reason": accept_reason,
                    "top1": ids[0] if ids else None,
                    "top1_score": scores[0] if scores else None,
                    "debug": debug,
                })

                if accepted:
                    trace.final_iteration = t + 1
                    break

                feedback = build_feedback(trace.iterations[-1], accept_reason, heuristic=True)

            # Evaluate (always using the final retrieved list)
            metrics = evaluator(final_pred_dict, answer_ids_t, metrics=list(all_metrics.keys()))
            for k, v in metrics.items():
                all_metrics[k].append(float(v))

            if jsonl_f:
                jsonl_f.write(json.dumps({
                    "qid": int(qid),
                    "query": query,
                    "answer_ids": _safe_int_list(answer_ids),
                    "pred_ids": final_ids,
                    "pred_scores": [float(x) for x in final_scores],
                    "trace": dataclasses.asdict(trace),
                    "metrics": metrics,
                }, ensure_ascii=False) + "\n")
    finally:
        if jsonl_f:
            jsonl_f.close()

    # Report aggregate
    def mean(xs: List[float]) -> float:
        return float(sum(xs) / max(1, len(xs)))

    print("\n=== Aggregate metrics ===")
    for k, xs in all_metrics.items():
        print(f"{k:>10}: {mean(xs):.4f}  (n={len(xs)})")


def parse_args() -> Config:
    p = argparse.ArgumentParser(description="HybGRAG-ish reproduction scaffold on STaRK.")
    p.add_argument("--dataset", default="mag", choices=["mag", "prime", "amazon"], help="STaRK dataset name.")
    p.add_argument("--split", default="test", help="train|val|test|human_generated_eval")
    p.add_argument("--test-ratio", type=float, default=0.1, help="If split=test, use a fraction like 0.1 for cheaper runs.")
    p.add_argument("--emb-dir", default="emb", help="Folder containing embeddings downloaded by STaRK emb_download.py.")
    p.add_argument("--doc-emb-path", default=None, help="Path to candidate_emb_dict.pt (overrides auto-find).")
    p.add_argument("--query-emb-path", default=None, help="Path to query_emb_dict*.pt (overrides auto-find).")
    p.add_argument("--emb-model", default="text-embedding-ada-002", help="Embedding model name used for query embedding fallback.")

    p.add_argument("--device", default="cpu", choices=["cpu", "cuda"], help="Where to run similarity search.")
    p.add_argument("--dtype", default="float16", choices=["float32", "float16", "bfloat16"], help="Candidate embedding dtype.")

    p.add_argument("--top-k", type=int, default=20, help="Top-K for TextRM.")
    p.add_argument("--rerank-k", type=int, default=20, help="Top-K after HybridRM rerank.")
    p.add_argument("--seed-k", type=int, default=3, help="How many seeds to use for ego-graph extraction.")

    p.add_argument("--retriever", default="router", choices=["vss", "hybrid", "router"], help="Which retriever mode to run.")
    p.add_argument("--router", default="heuristic", choices=["heuristic", "llm"], help="Router implementation.")
    p.add_argument("--critic", default="none", choices=["none", "threshold", "oracle", "llm"], help="Critic/validator implementation.")
    p.add_argument("--threshold", type=float, default=0.25, help="Acceptance threshold for --critic threshold.")

    p.add_argument("--max-iters", type=int, default=2, help="Max self-reflection iterations.")
    p.add_argument("--num-hops", type=int, default=2, help="Ego-graph hop radius for HybridRM.")
    p.add_argument("--use-intersection", action="store_true", help="Intersect ego-graphs when multiple seeds (like HybGRAG).")
    p.add_argument("--max-graph-nodes", type=int, default=50_000, help="Cap ego-graph size per seed.")

    p.add_argument("--llm-model", default="gemini-3.0-flash", help="Model string for LLM routing/validation.")
    p.add_argument("--llm-temperature", type=float, default=0.2, help="LLM temperature for router.")
    p.add_argument("--llm-max-tokens", type=int, default=512, help="LLM max tokens for router.")

    p.add_argument("--max-questions", type=int, default=200, help="Limit #questions for quick experiments. 0 = no limit.")
    p.add_argument("--save-jsonl", default=None, help="Write per-query trace + preds to JSONL.")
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
        top_k=a.top_k,
        rerank_k=a.rerank_k,
        seed_k=a.seed_k,
        retriever=a.retriever,
        router=a.router,
        critic=a.critic,
        threshold=a.threshold,
        max_iters=a.max_iters,
        num_hops=a.num_hops,
        use_intersection=a.use_intersection,
        max_graph_nodes=a.max_graph_nodes,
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
