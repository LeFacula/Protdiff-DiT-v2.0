#!/usr/bin/env python3
"""
KernelSHAP pipeline for ProtDiff conditional generation.

This script explains the mapping:
    clinical condition x (49 dims) -> generated proteins y (300 dims)

Main outputs:
- sample-level SHAP tensor for selected proteins
- global mean(|SHAP|) matrix (features x proteins)
- global signed mean(SHAP) matrix
- heatmap figure with optional protein group ordering
"""

from __future__ import annotations

import argparse
import glob
import pickle
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import matplotlib
import numpy as np
import pandas as pd
import seaborn as sns
import shap
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from protdiff.models.unified_ctime_diffusion import ConditionalProtDiff
from protdiff.modules.main_modules_dit_3 import Model, ProteinDiT_CFG
from protdiff.utils_train import ProtDiffDataset


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="KernelSHAP for ProtDiff")
    parser.add_argument("--exp-name", type=str, default="train-20251225-1838", help="Experiment name under ckpt/ (used to load config.pkl and checkpoints)")
    parser.add_argument("--ema-model", type=bool, default=True, help="Use EMA checkpoint if True")
    parser.add_argument("--gpu", type=int, default=0, help="GPU index; set -1 for CPU")
    parser.add_argument("--data-dir", type=str, default=str(REPO_ROOT / "data"), help="Directory containing clin_train/test.csv and prot_train/test.csv")
    parser.add_argument("--result-save-path", type=str, default=str(REPO_ROOT / "results"), help="Directory to save SHAP results and heatmaps")
    parser.add_argument("--seed", type=int, default=42, help="Base random seed for reproducibility")

    parser.add_argument(
        "--num-background",
        type=int,
        default=32,
        help="Background sample count from train conditions for KernelSHAP",
    )
    parser.add_argument(
        "--background-summary",
        type=str,
        default="kmeans",
        choices=["none", "sample", "kmeans"],
        help="Summarize background with shap.sample or shap.kmeans",
    )
    parser.add_argument(
        "--background-summary-k",
        type=int,
        default=10,
        help="K for background summary (sample/kmeans)",
    )
    parser.add_argument(
        "--num-explain",
        type=int,
        default=64,
        help="Explained sample count from test conditions",
    )
    parser.add_argument(
        "--max-evals",
        type=int,
        default=64,
        help="KernelSHAP nsamples argument per protein",
    )

    parser.add_argument(
        "--sample-repeats",
        type=int,
        default=1,
        help="Average this many diffusion samplings for each model call",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=64,
        help="Batch size used by predictor during SHAP model calls",
    )
    parser.add_argument(
        "--guidance-scale", type=float, default=2.0, help="CFG guidance scale"
    )
    parser.add_argument(
        "--num-timesteps",
        type=int,
        default=20,
        help="Optional override of num_timesteps for faster SHAP runs",
    )

    parser.add_argument(
        "--protein-start",
        type=int,
        default=0,
        help="Start index (inclusive) for protein loop",
    )
    parser.add_argument(
        "--protein-end",
        type=int,
        default=None,
        help="End index (exclusive) for protein loop. Default: all proteins",
    )
    parser.add_argument(
        "--protein-indices",
        type=str,
        default=None,
        help="Comma-separated protein indices, e.g. 0,5,7. Overrides start/end",
    )

    parser.add_argument(
        "--group-map-path",
        type=str,
        default=None,
        help="Optional CSV path with columns: protein,group for heatmap ordering",
    )
    parser.add_argument(
        "--feature-group-map-path",
        type=str,
        default=None,
        help="Optional CSV path with columns: feature,group for row ordering",
    )
    parser.add_argument(
        "--heatmap-cmap",
        type=str,
        default="mako",
        help="Matplotlib colormap for global heatmap",
    )
    return parser.parse_args([])


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)


def read_columns_with_order(csv_path: Path) -> List[str]:
    cols = pd.read_csv(csv_path, nrows=0).columns.tolist()
    if len(cols) < 2 or cols[0] != "eid":
        raise ValueError(f"Unexpected schema in {csv_path}; expected eid as first column")
    return cols[1:]


def pick_indices(total: int, n_pick: int, rng: np.random.Generator) -> np.ndarray:
    n_pick = min(total, n_pick)
    return rng.choice(total, size=n_pick, replace=False)


def parse_target_protein_indices(
    n_proteins: int,
    protein_start: int,
    protein_end: Optional[int],
    protein_indices: Optional[str],
) -> List[int]:
    if protein_indices:
        parsed = [int(x.strip()) for x in protein_indices.split(",") if x.strip()]
        uniq = sorted(set(parsed))
        for idx in uniq:
            if idx < 0 or idx >= n_proteins:
                raise ValueError(f"Protein index out of range: {idx}")
        return uniq

    start = max(0, protein_start)
    end = n_proteins if protein_end is None else min(protein_end, n_proteins)
    if end <= start:
        raise ValueError(f"Invalid protein range: start={start}, end={end}")
    return list(range(start, end))


def load_group_map(
    group_map_path: Optional[str],
    item_names: Sequence[str],
    item_col: str,
) -> Dict[str, str]:
    default_map = {name: "Others" for name in item_names}
    if group_map_path is None:
        return default_map

    df = pd.read_csv(group_map_path)
    required_cols = {item_col, "group"}
    if not required_cols.issubset(df.columns):
        raise ValueError(
            f"group map must contain columns {required_cols}, got {df.columns.tolist()}"
        )

    out = default_map.copy()
    for _, row in df.iterrows():
        p = str(row[item_col])
        g = str(row["group"])
        if p in out:
            out[p] = g
    return out


def reorder_columns_by_group(
    matrix: pd.DataFrame, group_map: Dict[str, str]
) -> Tuple[pd.DataFrame, List[int], List[str]]:
    cols = matrix.columns.tolist()
    ordered_cols = sorted(cols, key=lambda c: (group_map.get(c, "Others"), c))
    ordered = matrix[ordered_cols]

    boundaries: List[int] = []
    labels: List[str] = []
    prev_group: Optional[str] = None
    for i, col in enumerate(ordered_cols):
        group = group_map.get(col, "Others")
        if group != prev_group:
            if i > 0:
                boundaries.append(i)
            labels.append(group)
            prev_group = group
    return ordered, boundaries, labels


class ProtDiffPredictor:
    def __init__(
        self,
        diffusion: ConditionalProtDiff,
        device: torch.device,
        guidance_scale: float,
        sample_repeats: int,
        batch_size: int,
        base_seed: int,
    ):
        self.diffusion = diffusion
        self.device = device
        self.guidance_scale = guidance_scale
        self.sample_repeats = max(1, sample_repeats)
        self.batch_size = max(1, batch_size)
        self.base_seed = base_seed
        self.call_count = 0

    def _predict_once(self, x_cond: np.ndarray, call_seed: int) -> np.ndarray:
        set_seed(call_seed)
        outputs: List[np.ndarray] = []
        n = x_cond.shape[0]
        for start in range(0, n, self.batch_size):
            end = min(start + self.batch_size, n)
            cond_t = torch.from_numpy(x_cond[start:end]).float().to(self.device)
            with torch.no_grad():
                pred = (
                    self.diffusion.sample_cfg(
                        cond_t, guidance_scale=self.guidance_scale
                    )
                    .detach()
                    .cpu()
                    .numpy()
                )
            outputs.append(pred)
        return np.concatenate(outputs, axis=0)

    def __call__(self, x_cond: np.ndarray) -> np.ndarray:
        x_cond = np.asarray(x_cond, dtype=np.float32)
        preds = []
        for rep in range(self.sample_repeats):
            call_seed = self.base_seed + self.call_count * 1000 + rep
            preds.append(self._predict_once(x_cond, call_seed))
        self.call_count += 1
        if len(preds) == 1:
            return preds[0]
        return np.mean(np.stack(preds, axis=0), axis=0)


def ensure_shape_2d(arr: np.ndarray, n_rows: int, n_cols: int) -> np.ndarray:
    arr = np.asarray(arr)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    if arr.shape != (n_rows, n_cols):
        raise ValueError(f"Unexpected SHAP shape {arr.shape}, expected {(n_rows, n_cols)}")
    return arr


def save_heatmap(
    matrix: pd.DataFrame,
    output_path: Path,
    cmap: str,
    boundaries: Optional[List[int]] = None,
    row_boundaries: Optional[List[int]] = None,
) -> None:
    n_rows, n_cols = matrix.shape
    fig_w = max(12, n_cols * 0.08)
    fig_h = max(8, n_rows * 0.25)

    plt.figure(figsize=(fig_w, fig_h))
    ax = sns.heatmap(
        matrix,
        cmap=cmap,
        xticklabels=(n_cols <= 80),
        yticklabels=True,
        cbar_kws={"label": "mean(|SHAP|)"},
    )
    if boundaries:
        for b in boundaries:
            ax.axvline(b, color="white", linewidth=0.8)
    if row_boundaries:
        for b in row_boundaries:
            ax.axhline(b, color="white", linewidth=0.8)

    plt.title("ProtDiff Global Attribution Matrix (KernelSHAP)")
    plt.ylabel("Condition Features")
    plt.xlabel("Proteins")
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    data_dir = Path(args.data_dir).resolve()
    ckpt_dir = REPO_ROOT / "ckpt" / args.exp_name
    config_path = ckpt_dir / "config.pkl"
    ckpt_path_ema = glob.glob(str(ckpt_dir / "best_ema_model_*"))
    ckpt_path_non_ema = glob.glob(str(ckpt_dir / "best_model_*"))
    ckpt_path = ckpt_path_ema[0] if args.ema_model else ckpt_path_non_ema[0]

    with open(config_path, "rb") as f:
        config = pickle.load(f)

    output_dir = Path(args.result_save_path) / "shap"
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.gpu != -1 and torch.cuda.is_available():
        device = torch.device(f"cuda:{args.gpu}")
    else:
        device = torch.device("cpu")

    print("Loading dataset...")
    train_data = ProtDiffDataset(str(data_dir), isTrain=True)
    test_data = ProtDiffDataset(str(data_dir), isTrain=False)

    d_target = train_data.d_target
    d_cond = train_data.d_cond
    

    cond_names = read_columns_with_order(data_dir / "clin_train.csv")
    protein_names = read_columns_with_order(data_dir / "prot_train.csv")
    scaled_cond = [cond for cond in cond_names if cond != "sex"]

    if len(cond_names) != d_cond:
        raise ValueError(f"Condition name count mismatch: {len(cond_names)} vs {d_cond}")
    if len(protein_names) != d_target:
        raise ValueError(f"Protein name count mismatch: {len(protein_names)} vs {d_target}")

    selected_protein_indices = parse_target_protein_indices(
        n_proteins=d_target,
        protein_start=args.protein_start,
        protein_end=args.protein_end,
        protein_indices=args.protein_indices,
    )
    selected_protein_names = [protein_names[i] for i in selected_protein_indices]

    print("Building model and loading checkpoint...")
    config["unimodmlp_params"]["d_target"] = d_target
    config["unimodmlp_params"]["d_numerical"] = d_target
    config["unimodmlp_params"]["d_cond"] = d_cond
    if args.num_timesteps is not None:
        config["diffusion_params"]["num_timesteps"] = int(args.num_timesteps)

    backbone = ProteinDiT_CFG(**config["unimodmlp_params"])
    model = Model(backbone, **config["diffusion_params"]["edm_params"])

    diffusion = ConditionalProtDiff(
        num_prot=d_target,
        num_cond=d_cond,
        denoise_fn=model,
        **config["diffusion_params"],
        device=device,
    )

    print(f"Loading checkpoint from {ckpt_path}...")
    checkpoint = torch.load(ckpt_path, map_location=device, weights_only=True)
    diffusion._denoise_fn.load_state_dict(checkpoint["denoise_fn"])
    diffusion.schedule.load_state_dict(checkpoint["schedule"])
    diffusion.to(device)
    diffusion.eval()

    predictor = ProtDiffPredictor(
        diffusion=diffusion,
        device=device,
        guidance_scale=args.guidance_scale,
        sample_repeats=args.sample_repeats,
        batch_size=args.batch_size,
        base_seed=args.seed,
    )

    rng = np.random.default_rng(args.seed)
    bg_idx = pick_indices(len(train_data), args.num_background, rng)
    ex_idx = pick_indices(len(test_data), args.num_explain, rng)

    background = train_data.Cond[bg_idx].cpu().numpy()
    explain = test_data.Cond[ex_idx].cpu().numpy()

    cond_scaler = train_data.cond_scaler
    print(background.shape, explain.shape)
    background[:, :-1] = cond_scaler.inverse_transform(background[:, :-1])
    explain[:, :-1] = cond_scaler.inverse_transform(explain[:, :-1])
    background_raw = background
    explain_raw = explain

    if args.background_summary == "sample":
        background = shap.sample(background, args.background_summary_k, random_state=args.seed)
    elif args.background_summary == "kmeans":
        background = shap.kmeans(background, args.background_summary_k)

    # pd.DataFrame(background, columns=cond_names).to_csv(
    #     output_dir / "background_cond_standardized.csv", index=False
    # )
    pd.DataFrame(explain, columns=cond_names).to_csv(
        output_dir / "explain_cond_standardized.csv", index=False
    )
    pd.DataFrame(background_raw, columns=cond_names).to_csv(
        output_dir / "background_cond_raw.csv", index=False
    )
    pd.DataFrame(explain_raw, columns=cond_names).to_csv(
        output_dir / "explain_cond_raw.csv", index=False
    )

    n_explain = explain.shape[0]
    n_cond = explain.shape[1]
    n_sel_prot = len(selected_protein_indices)

    shap_tensor = np.zeros((n_sel_prot, n_explain, n_cond), dtype=np.float32)
    global_abs = np.zeros((n_cond, n_sel_prot), dtype=np.float32)
    global_signed = np.zeros((n_cond, n_sel_prot), dtype=np.float32)

    start_time = time.time()
    print(
        f"Running KernelSHAP for {n_sel_prot} proteins, "
        f"explain={explain.shape[0]}"
    )

    for j, protein_idx in enumerate(selected_protein_indices):
        protein_name = protein_names[protein_idx]
        print(f"Running SHAP for protein index {protein_idx} ({protein_name})...")
        t0 = time.time()

        def target_fn(x, idx=protein_idx):
            return predictor(x)[:, idx]

        explainer = shap.KernelExplainer(target_fn, background)
        shap_values = explainer.shap_values(explain, nsamples=args.max_evals)

        if isinstance(shap_values, list):
            shap_values = shap_values[0]

        shap_values = ensure_shape_2d(
            np.asarray(shap_values, dtype=np.float32), n_explain, n_cond
        )

        shap_tensor[j] = shap_values
        global_abs[:, j] = np.mean(np.abs(shap_values), axis=0)
        global_signed[:, j] = np.mean(shap_values, axis=0)

        elapsed = time.time() - t0
        print(
            f"[{j + 1}/{n_sel_prot}] protein={protein_name} "
            f"done in {elapsed:.1f}s"
        )

    runtime = time.time() - start_time

    np.save(output_dir / "shap_values_tensor.npy", shap_tensor)

    df_abs = pd.DataFrame(global_abs, index=cond_names, columns=selected_protein_names)
    df_signed = pd.DataFrame(
        global_signed, index=cond_names, columns=selected_protein_names
    )

    df_abs.to_csv(output_dir / "global_shap_mean_abs.csv")
    df_signed.to_csv(output_dir / "global_shap_mean_signed.csv")

    feature_group_map = load_group_map(
        args.feature_group_map_path,
        cond_names,
        item_col="feature",
    )
    feature_group_df = pd.DataFrame(
        {
            "feature": cond_names,
            "group": [feature_group_map[f] for f in cond_names],
        }
    )
    feature_group_df.to_csv(output_dir / "feature_groups_used.csv", index=False)

    group_map = load_group_map(
        args.group_map_path,
        selected_protein_names,
        item_col="protein",
    )
    protein_group_df = pd.DataFrame(
        {
            "protein": selected_protein_names,
            "group": [group_map[p] for p in selected_protein_names],
        }
    )
    protein_group_df.to_csv(output_dir / "protein_groups_used.csv", index=False)

    df_abs_row_grouped, row_boundaries, _ = reorder_columns_by_group(
        df_abs.T,
        feature_group_map,
    )
    df_abs_row_grouped = df_abs_row_grouped.T

    df_abs_grouped, boundaries, _ = reorder_columns_by_group(
        df_abs_row_grouped,
        group_map,
    )
    df_abs_grouped.to_csv(output_dir / "global_shap_mean_abs_grouped.csv")

    save_heatmap(
        matrix=df_abs_grouped,
        output_path=output_dir / "global_shap_heatmap.png",
        cmap=args.heatmap_cmap,
        boundaries=boundaries,
        row_boundaries=row_boundaries,
    )

    top_feature = []
    for prot in selected_protein_names:
        best_idx = df_abs[prot].values.argmax()
        top_feature.append(cond_names[int(best_idx)])

    summary_df = pd.DataFrame(
        {
            "protein": selected_protein_names,
            "group": [group_map[p] for p in selected_protein_names],
            "top_feature": top_feature,
            "top_feature_score": [float(df_abs[p].max()) for p in selected_protein_names],
            "mean_abs_total": [float(df_abs[p].mean()) for p in selected_protein_names],
        }
    )
    summary_df.to_csv(output_dir / "protein_shap_summary.csv", index=False)

    print("Done.")
    print(f"Output dir: {output_dir}")
    print(f"Runtime: {runtime:.1f}s")


if __name__ == "__main__":
    main()
