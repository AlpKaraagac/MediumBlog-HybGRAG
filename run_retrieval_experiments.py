#!/usr/bin/env python3
"""
Retrieval experiment runner.

Default behavior:
- Read static settings from blog_config.py
- Run a small preset sweep
- Print a markdown summary table

Recommended usage:
  python run_retrieval_experiments.py
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Dict, List, Tuple

from blog_config import BlogExperimentConfig, DEFAULT_CONFIG

METRICS = ["mrr", "hit@1", "hit@5", "recall@20"]


@dataclass
class Experiment:
    name: str
    cmd: List[str]
    output_path: Path


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Run STaRK blog experiments (defaults come from blog_config.py)."
    )
    p.add_argument("--with-llm", action="store_true", help="Force-enable LLM variants.")
    p.add_argument("--no-llm", action="store_true", help="Force-disable LLM variants.")
    p.add_argument("--print-config", action="store_true", help="Print resolved config and exit.")

    # Optional overrides (kept for convenience/backward compatibility).
    p.add_argument("--dataset", choices=["mag", "prime", "amazon"], default=None)
    p.add_argument("--split", default=None)
    p.add_argument("--test-ratio", type=float, default=None)
    p.add_argument("--emb-dir", default=None)
    p.add_argument("--out-dir", default=None)
    p.add_argument("--max-questions", type=int, default=None)
    p.add_argument("--device", choices=["cpu", "cuda"], default=None)
    p.add_argument("--dtype", choices=["float32", "float16", "bfloat16"], default=None)
    p.add_argument("--enable-llm", type=int, choices=[0, 1], default=None)
    p.add_argument("--llm-model", default=None)
    p.add_argument("--llm-max-questions", type=int, default=None)
    return p.parse_args()


def resolve_config(args: argparse.Namespace) -> BlogExperimentConfig:
    if args.with_llm and args.no_llm:
        raise SystemExit("Choose only one of --with-llm or --no-llm.")

    cfg = replace(DEFAULT_CONFIG)

    maybe_override = {
        "dataset": args.dataset,
        "split": args.split,
        "test_ratio": args.test_ratio,
        "emb_dir": args.emb_dir,
        "out_dir": args.out_dir,
        "max_questions": args.max_questions,
        "device": args.device,
        "dtype": args.dtype,
        "llm_model": args.llm_model,
        "llm_max_questions": args.llm_max_questions,
    }
    for key, value in maybe_override.items():
        if value is not None:
            setattr(cfg, key, value)

    if args.enable_llm is not None:
        cfg.enable_llm = bool(args.enable_llm)
    if args.with_llm:
        cfg.enable_llm = True
    if args.no_llm:
        cfg.enable_llm = False

    return cfg


def run_cmd(cmd: List[str]) -> None:
    print("\n$ " + " ".join(cmd))
    subprocess.run(cmd, check=True)


def summarize_jsonl(path: Path) -> Dict[str, float]:
    acc: Dict[str, List[float]] = {m: [] for m in METRICS}
    n = 0
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            obj = json.loads(line)
            met = obj.get("metrics", {})
            for m in METRICS:
                if m in met:
                    acc[m].append(float(met[m]))
            n += 1
    out = {m: (sum(acc[m]) / max(1, len(acc[m]))) for m in METRICS}
    out["n"] = n
    return out


def build_experiments(
    cfg: BlogExperimentConfig,
    py_exec: str,
    hyb_script: str,
    kit_script: str,
    out_dir: Path,
) -> List[Experiment]:
    experiments: List[Experiment] = []

    def hyb_cmd(extra: List[str], out_path: Path, max_q: int) -> List[str]:
        return [
            py_exec,
            hyb_script,
            "--dataset",
            cfg.dataset,
            "--split",
            cfg.split,
            "--test-ratio",
            str(cfg.test_ratio),
            *extra,
            "--emb-dir",
            cfg.emb_dir,
            "--max-questions",
            str(max_q),
            "--device",
            cfg.device,
            "--dtype",
            cfg.dtype,
            "--save-jsonl",
            str(out_path),
        ]

    def kit_cmd(extra: List[str], out_path: Path, max_q: int) -> List[str]:
        return [
            py_exec,
            kit_script,
            "--dataset",
            cfg.dataset,
            "--split",
            cfg.split,
            "--test-ratio",
            str(cfg.test_ratio),
            *extra,
            "--emb-dir",
            cfg.emb_dir,
            "--max-questions",
            str(max_q),
            "--device",
            cfg.device,
            "--dtype",
            cfg.dtype,
            "--save-jsonl",
            str(out_path),
        ]

    vss_out = out_dir / "vss.jsonl"
    experiments.append(
        Experiment(
            name="VSS",
            cmd=hyb_cmd(["--retriever", "vss"], vss_out, cfg.max_questions),
            output_path=vss_out,
        )
    )

    hybrid_out = out_dir / "hybrid.jsonl"
    experiments.append(
        Experiment(
            name="HybridRM (graph restrict -> rerank)",
            cmd=hyb_cmd(
                ["--retriever", "hybrid", "--num-hops", "2", "--use-intersection"],
                hybrid_out,
                cfg.max_questions,
            ),
            output_path=hybrid_out,
        )
    )

    router_out = out_dir / "router_threshold.jsonl"
    experiments.append(
        Experiment(
            name="Router+Critic (threshold, 2 iters)",
            cmd=hyb_cmd(
                [
                    "--retriever",
                    "router",
                    "--router",
                    "heuristic",
                    "--critic",
                    "threshold",
                    "--threshold",
                    "0.28",
                    "--max-iters",
                    "2",
                ],
                router_out,
                cfg.max_questions,
            ),
            output_path=router_out,
        )
    )

    kit_out = out_dir / "kitchensink.jsonl"
    experiments.append(
        Experiment(
            name="KitchenSink (no LLM)",
            cmd=kit_cmd(["--use-llm", "0"], kit_out, cfg.max_questions),
            output_path=kit_out,
        )
    )

    if cfg.enable_llm:
        llm_q = min(cfg.max_questions, cfg.llm_max_questions)

        router_llm_out = out_dir / "router_llm_llm.jsonl"
        experiments.append(
            Experiment(
                name="Router+Critic (LLM router + LLM validator)",
                cmd=hyb_cmd(
                    [
                        "--retriever",
                        "router",
                        "--router",
                        "llm",
                        "--critic",
                        "llm",
                        "--llm-model",
                        cfg.llm_model,
                        "--max-iters",
                        "2",
                    ],
                    router_llm_out,
                    llm_q,
                ),
                output_path=router_llm_out,
            )
        )

        kit_llm_out = out_dir / "kitchensink_llm.jsonl"
        experiments.append(
            Experiment(
                name="KitchenSink (LLM ranker)",
                cmd=kit_cmd(
                    ["--use-llm", "1", "--llm-model", cfg.llm_model],
                    kit_llm_out,
                    llm_q,
                ),
                output_path=kit_llm_out,
            )
        )

    return experiments


def print_results_table(results: List[Tuple[str, Dict[str, float]]]) -> None:
    print("\n\n## Results (mean over queries)\n")
    print("| Experiment | n | MRR | Hit@1 | Hit@5 | Recall@20 |")
    print("|---|---:|---:|---:|---:|---:|")
    for name, s in results:
        print(
            f"| {name} | {int(s['n'])} | {s['mrr']:.4f} | {s['hit@1']:.4f} | {s['hit@5']:.4f} | {s['recall@20']:.4f} |"
        )


def main() -> None:
    args = parse_args()
    cfg = resolve_config(args)

    if args.print_config:
        print(json.dumps(asdict(cfg), indent=2))
        return

    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    py = sys.executable
    here = Path(__file__).resolve().parent
    hyb = str((here / "hybgrag_stark_repro.py").resolve())
    kit = str((here / "kitchensink_stark_baseline.py").resolve())

    experiments = build_experiments(cfg=cfg, py_exec=py, hyb_script=hyb, kit_script=kit, out_dir=out_dir)

    print("Resolved config:")
    print(json.dumps(asdict(cfg), indent=2))

    results: List[Tuple[str, Dict[str, float]]] = []
    for exp in experiments:
        run_cmd(exp.cmd)
        results.append((exp.name, summarize_jsonl(exp.output_path)))

    print_results_table(results)


if __name__ == "__main__":
    main()
