#!/usr/bin/env python3
"""Memory-bounded Integrated Gradients for the MTLE exposure extension.

The smoke mode benchmarks sequential midpoint integration without changing any
of the completed primary benchmark outputs.  Full cross-fitted attribution is
implemented in this file after the convergence gate is passed.
"""
from __future__ import annotations

# Release paths: supply external resources through BRIDGERNA_BENCHMARK_ASSETS.
import sys as _release_sys
from pathlib import Path as _ReleasePath
_RELEASE_ROOT = next(p for p in _ReleasePath(__file__).resolve().parents if (p / "bridgerna").is_dir())
_release_sys.path.insert(0, str(_RELEASE_ROOT))
_release_sys.path.insert(0, str(_RELEASE_ROOT / "benchmarks/_shared"))
from release_paths import external_asset as _external_asset, load_benchmark_json as _load_benchmark_json

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr
from sklearn.model_selection import StratifiedKFold
from torch.utils.checkpoint import checkpoint

ROOT = _RELEASE_ROOT
sys.path.insert(0, str(ROOT))
from bridgerna_benchmark_compat.model import load_expression_performer
from bridgerna_benchmark_compat.transform import apply_preprocessing


def unit(vector: np.ndarray) -> np.ndarray:
    return vector / max(float(np.linalg.norm(vector)), 1e-12)


def scalar_score(model, values: torch.Tensor, direction: torch.Tensor,
                 use_checkpoint: bool) -> torch.Tensor:
    """Reduce to the scalar target while retaining gradients only to values."""
    genes = values.shape[1]
    ids = torch.arange(genes, device=values.device)
    hidden = model.gene_embedding(ids).unsqueeze(0) + model.ree(values)
    if model.include_species_embedding:
        species = torch.zeros(values.shape[0], dtype=torch.long, device=values.device)
        hidden = hidden + model.species_embedding(species).unsqueeze(1)
    for layer in model.layers:
        hidden = checkpoint(layer, hidden, use_reentrant=False) if use_checkpoint else layer(hidden)
    return (hidden.mean(dim=1) * direction).sum()


def integrated_gradients(model, values: np.ndarray, direction: np.ndarray,
                         device: torch.device, steps: int,
                         use_checkpoint: bool = True) -> tuple[np.ndarray, dict]:
    """Midpoint IG with one interpolation point and one graph at a time."""
    observed = torch.as_tensor(np.asarray(values, dtype=np.float32), device=device).unsqueeze(0)
    baseline = torch.zeros_like(observed)
    target = torch.as_tensor(np.asarray(direction, dtype=np.float32), device=device).unsqueeze(0)
    gradient_sum = torch.zeros_like(observed, device="cpu")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    started = time.monotonic()
    for step in range(steps):
        alpha = (step + 0.5) / steps
        values_step = (baseline + alpha * (observed - baseline)).detach().requires_grad_(True)
        scalar = scalar_score(model, values_step, target, use_checkpoint)
        gradient = torch.autograd.grad(scalar, values_step, create_graph=False, retain_graph=False)[0]
        gradient_sum.add_(gradient.detach().cpu())
        del scalar, gradient, values_step
    attribution = ((observed - baseline).cpu() * gradient_sum / steps)[0].numpy()
    with torch.no_grad():
        endpoint = float(scalar_score(model, observed, target, False).item())
        origin = float(scalar_score(model, baseline, target, False).item())
    elapsed = time.monotonic() - started
    peak = (torch.cuda.max_memory_allocated(device) if device.type == "cuda" else 0)
    difference = endpoint - origin
    total = float(attribution.sum())
    qc = {
        "steps": steps,
        "score_endpoint_minus_baseline": difference,
        "attribution_sum": total,
        "completeness_delta": total - difference,
        "relative_completeness_error": abs(total - difference) / max(abs(difference), 1e-12),
        "runtime_seconds": elapsed,
        "peak_gpu_bytes": int(peak),
        "peak_gpu_gib": peak / 2**30,
        "finite": bool(np.isfinite(attribution).all()),
        "genes": int(len(attribution)),
    }
    return attribution.astype(np.float32), qc


def load_primary(benchmark: Path):
    manifest = pd.read_csv(benchmark / "results/final_primary_manifest.csv")
    human = manifest[manifest.species.eq("human")].sort_values("benchmark_sample_id")
    mouse = manifest[manifest.species.eq("mouse")].sort_values("benchmark_sample_id")
    htpm = pd.read_parquet(benchmark / "processed/human_logical_tpm_bridge_vocab.parquet").loc[human.gsm]
    mtpm = pd.read_parquet(benchmark / "processed/mouse_ensembl112_tpm_bridge_vocab.parquet").loc[mouse.gsm]
    hx = apply_preprocessing(htpm.to_numpy(np.float32), "log1p_tpm")
    mx = apply_preprocessing(mtpm.to_numpy(np.float32), "log1p_tpm")
    he = np.load(benchmark / "embeddings/human_sample_embeddings.npy")
    me = np.load(benchmark / "embeddings/mouse_sample_embeddings.npy")
    hcase = human.phenotype.eq("Mesial temporal lobe epilepsy").to_numpy()
    acute = mouse.phase.eq("Acute").to_numpy()
    mcase = mouse.loc[acute, "phenotype"].eq("Case").to_numpy()
    hdirection = unit(he[hcase].mean(0) - he[~hcase].mean(0)).astype(np.float32)
    mdirection = unit(me[acute][mcase].mean(0) - me[acute][~mcase].mean(0)).astype(np.float32)
    return hx[0], mx[np.flatnonzero(acute)[0]], hdirection, mdirection


def load_primary_all(benchmark: Path):
    manifest = pd.read_csv(benchmark / "results/final_primary_manifest.csv")
    human = manifest[manifest.species.eq("human")].sort_values("benchmark_sample_id").reset_index(drop=True)
    mouse = manifest[manifest.species.eq("mouse")].sort_values("benchmark_sample_id").reset_index(drop=True)
    htpm = pd.read_parquet(benchmark / "processed/human_logical_tpm_bridge_vocab.parquet").loc[human.gsm]
    mtpm = pd.read_parquet(benchmark / "processed/mouse_ensembl112_tpm_bridge_vocab.parquet").loc[mouse.gsm]
    return (human, mouse, htpm.columns.to_numpy(),
            apply_preprocessing(htpm.to_numpy(np.float32), "log1p_tpm"),
            apply_preprocessing(mtpm.to_numpy(np.float32), "log1p_tpm"),
            np.load(benchmark / "embeddings/human_sample_embeddings.npy"),
            np.load(benchmark / "embeddings/mouse_sample_embeddings.npy"))


def full_worker(args) -> None:
    """Cross-fitted condition-centroid IG worker for one species."""
    if len(args.species) != 1:
        raise ValueError("full-worker requires exactly one --species")
    species = args.species[0]
    output = args.benchmark_root / "results/exposure_extension"
    work = args.benchmark_root / "work/exposure_extension/ig_full"
    output.mkdir(parents=True, exist_ok=True); work.mkdir(parents=True, exist_ok=True)
    human, mouse, genes, hx, mx, he, me = load_primary_all(args.benchmark_root)
    model, device = load_expression_performer(args.checkpoint, args.config, 15165, args.device)
    model.requires_grad_(False)
    contrasts = []
    if species == "human":
        case = human.phenotype.eq("Mesial temporal lobe epilepsy").to_numpy()
        splits = StratifiedKFold(5, shuffle=True, random_state=args.seed).split(hx, case)
        contrasts.append(("Human", hx, he, case, list(splits)))
    else:
        for phase in ("Acute", "Intermediate", "Chronic"):
            take = mouse.phase.eq(phase).to_numpy()
            x, embedding = mx[take], me[take]
            case = mouse.loc[take, "phenotype"].eq("Case").to_numpy()
            splits = StratifiedKFold(6, shuffle=True, random_state=args.seed).split(x, case)
            contrasts.append((phase, x, embedding, case, list(splits)))
    effects, qc_rows, direction_rows, fold_arrays, fold_array_meta = {}, [], [], [], []
    for contrast, expression, embeddings, case, splits in contrasts:
        weighted = {False: np.zeros(len(genes)), True: np.zeros(len(genes))}
        counts = {False: 0, True: 0}
        for fold, (train, held) in enumerate(splits):
            train_case = case[train]
            direction = unit(embeddings[train][train_case].mean(0) -
                             embeddings[train][~train_case].mean(0)).astype(np.float32)
            direction_rows.append({"species": species, "contrast": contrast, "fold": fold,
                                   "train_control": int((~train_case).sum()),
                                   "train_disease": int(train_case.sum()),
                                   "direction_norm_before_unit": float(np.linalg.norm(
                                       embeddings[train][train_case].mean(0) - embeddings[train][~train_case].mean(0)))})
            for role in (False, True):
                selected = held[case[held] == role]
                profile = expression[selected].mean(0)
                attribution, qc = integrated_gradients(
                    model, profile, direction, device, args.steps,
                    use_checkpoint=not args.no_checkpoint
                )
                weighted[role] += attribution * len(selected)
                counts[role] += len(selected)
                fold_arrays.append(attribution)
                fold_array_meta.append({"species":species,"contrast":contrast,"fold":fold,
                                        "role":"disease" if role else "control",
                                        "held_out_n":len(selected)})
                qc.update({"species": species, "contrast": contrast, "fold": fold,
                           "role": "disease" if role else "control",
                           "held_out_n": len(selected), "device": str(device),
                           "activation_checkpointing": not args.no_checkpoint})
                qc_rows.append(qc)
                print(json.dumps(qc), flush=True)
        effects[contrast] = (weighted[True] / counts[True] - weighted[False] / counts[False]).astype(np.float32)
    np.savez_compressed(work / f"{species}_crossfitted_ig.npz", genes=genes, **effects)
    np.save(work / f"{species}_crossfitted_fold_attributions.npy", np.stack(fold_arrays).astype(np.float32))
    pd.DataFrame(fold_array_meta).to_csv(work / f"{species}_crossfitted_fold_attribution_order.csv",index=False)
    pd.DataFrame(qc_rows).to_csv(output / f"ig_qc_{species}.csv", index=False)
    pd.DataFrame(direction_rows).to_csv(output / f"ig_crossfit_directions_{species}.csv", index=False)
    (output / f"ig_provenance_{species}.json").write_text(json.dumps({
        "species": species, "steps": args.steps, "seed": args.seed,
        "cross_fitting": "5-fold stratified human; 6-fold stratified within each mouse phase",
        "attribution_unit": "held-out condition centroid; class-size-weighted aggregation across folds",
        "direction": "training-fold case mean embedding minus control mean embedding, normalized and detached",
        "baseline": "all-zero natural log1p(TPM)",
        "ig_rule": "sequential midpoint Riemann",
        "checkpoint": str(args.checkpoint), "weights": "frozen",
    }, indent=2) + "\n")


def smoke(args) -> None:
    output = args.benchmark_root / "results/exposure_extension"
    work = args.benchmark_root / "work/exposure_extension/ig_smoke"
    output.mkdir(parents=True, exist_ok=True)
    work.mkdir(parents=True, exist_ok=True)
    human, mouse, hdirection, mdirection = load_primary(args.benchmark_root)
    model, device = load_expression_performer(args.checkpoint, args.config, 15165, args.device)
    model.requires_grad_(False)
    rows, arrays = [], {}
    previous = {}
    inputs = {"human": (human, hdirection), "mouse": (mouse, mdirection)}
    for species in args.species:
        values, direction = inputs[species]
        for steps in args.smoke_steps:
            attribution, qc = integrated_gradients(
                model, values, direction, device, steps, use_checkpoint=not args.no_checkpoint
            )
            qc.update({"species": species, "device": str(device),
                       "activation_checkpointing": not args.no_checkpoint})
            if species in previous:
                qc["rank_spearman_vs_previous_steps"] = float(
                    spearmanr(attribution, previous[species]).statistic
                )
            else:
                qc["rank_spearman_vs_previous_steps"] = np.nan
            previous[species] = attribution
            arrays[f"{species}_{steps}"] = attribution
            rows.append(qc)
            print(json.dumps(qc), flush=True)
    suffix = "_".join(args.species)
    np.savez_compressed(work / f"smoke_attributions_{suffix}.npz", **arrays)
    pd.DataFrame(rows).to_csv(output / f"ig_smoke_qc_{suffix}.csv", index=False)
    (output / f"ig_smoke_provenance_{suffix}.json").write_text(json.dumps({
        "method": "midpoint Integrated Gradients; one interpolation point per graph",
        "baseline": "all-zero natural log1p(TPM), matching established exercise IG",
        "target": "dot(mean-pooled frozen Bridge embedding, detached unit disease direction)",
        "weights": "frozen; gradients requested only for input expression",
        "checkpoint": str(args.checkpoint),
        "steps": args.smoke_steps,
        "device": str(device),
        "activation_checkpointing": not args.no_checkpoint,
    }, indent=2) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--benchmark-root", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--smoke-steps", nargs="+", type=int, default=[4, 8, 16, 32])
    parser.add_argument("--species", nargs="+", choices=["human", "mouse"],
                        default=["human", "mouse"])
    parser.add_argument("--no-checkpoint", action="store_true")
    parser.add_argument("--mode", choices=["smoke", "full-worker"], default="smoke")
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    smoke(args) if args.mode == "smoke" else full_worker(args)


if __name__ == "__main__":
    main()
