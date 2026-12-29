"""CLI entrypoint to configure, tune, and compare all Titanic ML combinations (NumPy + pandas only)."""

import argparse
from pathlib import Path

import pandas as pd

from config import (
    DEFAULT_K_CANDIDATES,
    DEFAULT_OUTPUT_DIR,
    ENCODING_METHODS,
    FF_ACTIVATIONS,
    KNN_K_METHODS,
    KNN_METRICS,
    MISSING_METHODS,
    MLP_ACTIVATIONS,
    RANDOM_STATE,
    SCALING_METHODS,
)
from data_loader import load_splits
from runner import (
    evaluate_feedforward,
    evaluate_knn,
    evaluate_mlp,
    print_single_report,
    sweep_feedforward,
    sweep_knn,
    sweep_mlp,
)

DISPLAY_COLS = [
    "model",
    "config",
    "preprocessing",
    "val_accuracy",
    "val_f1_c1",
    "val_macro_f1",
    "val_roc_auc",
    "test_accuracy",
    "test_f1_c1",
    "test_macro_f1",
    "test_roc_auc",
    "test_cm",
]


def _save_csv(df: pd.DataFrame, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)
    print(f"\nSaved {len(df)} rows -> {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Pure Python (NumPy + pandas) Titanic ML pipeline — tune any combination."
    )
    parser.add_argument(
        "--mode",
        choices=["single", "sweep-preproc", "tune-knn", "tune-ff", "tune-mlp", "compare"],
        default="compare",
        help="Which experiment mode to run.",
    )
    parser.add_argument("--model", choices=["knn", "ff", "mlp"], default="mlp", help="Model for single mode.")
    parser.add_argument("--missing", nargs="+", default=MISSING_METHODS, choices=MISSING_METHODS)
    parser.add_argument("--encoding", nargs="+", default=ENCODING_METHODS, choices=ENCODING_METHODS)
    parser.add_argument("--scaling", nargs="+", default=SCALING_METHODS, choices=SCALING_METHODS)

    # KNN controls
    parser.add_argument("--k-values", nargs="+", type=int, default=DEFAULT_K_CANDIDATES)
    parser.add_argument("--k-method", choices=KNN_K_METHODS, nargs="+", default=["val", "cv5"])
    parser.add_argument("--k", type=int, default=11, help="Manual K for single/sweep-preproc/compare mode.")
    parser.add_argument("--metric", nargs="+", choices=KNN_METRICS, default=KNN_METRICS)
    parser.add_argument("--folds", type=int, default=5)

    # Neural controls (FF & MLP)
    parser.add_argument("--ff-activation", nargs="+", default=FF_ACTIVATIONS, choices=FF_ACTIVATIONS)
    parser.add_argument("--mlp-activation", nargs="+", default=MLP_ACTIVATIONS, choices=MLP_ACTIVATIONS)
    parser.add_argument("--hidden", nargs="+", type=int, default=[3])
    parser.add_argument("--lr", nargs="+", type=float, default=[0.01, 0.1, 0.5])
    parser.add_argument("--epochs", nargs="+", type=int, default=[100, 300, 500])
    parser.add_argument("--threshold", nargs="+", type=float, default=[0.5])
    parser.add_argument("--seed", type=int, default=RANDOM_STATE)

    parser.add_argument("--top", type=int, default=10, help="How many top rows to print.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()

    train_df, val_df, test_df, meta = load_splits()
    print(f"Loaded dataset ({meta['source']}): train={meta['n_train']}, val={meta['n_val']}, test={meta['n_test']}")

    if args.mode == "single":
        m, e, s = args.missing[0], args.encoding[0], args.scaling[0]
        if args.model == "knn":
            res = evaluate_knn(
                train_df, val_df, test_df, m, e, s,
                metric=args.metric[0], k_method=args.k_method[0], k=args.k,
                k_candidates=args.k_values, n_folds=args.folds, seed=args.seed,
            )
        elif args.model == "ff":
            res = evaluate_feedforward(
                train_df, val_df, test_df, m, e, s,
                activation=args.ff_activation[0], lr=args.lr[0], epochs=args.epochs[0],
                threshold=args.threshold[0], seed=args.seed,
            )
        else:
            res = evaluate_mlp(
                train_df, val_df, test_df, m, e, s,
                n_hidden=args.hidden[0], activation=args.mlp_activation[0],
                lr=args.lr[0], epochs=args.epochs[0], threshold=args.threshold[0], seed=args.seed,
            )
        print_single_report(res)
        return

    if args.mode == "tune-knn":
        df = sweep_knn(
            train_df, val_df, test_df,
            args.missing, args.encoding, args.scaling,
            args.metric, args.k_method, args.k_values, n_folds=args.folds, seed=args.seed,
        )
        print(f"\nTop {args.top} KNN configurations (ranked by val_f1_c1):")
        print(df[DISPLAY_COLS].head(args.top).to_string(index=False))
        _save_csv(df, args.output_dir / "knn_tuning_results.csv")
        return

    if args.mode == "tune-ff":
        df = sweep_feedforward(
            train_df, val_df, test_df,
            args.missing, args.encoding, args.scaling,
            args.ff_activation, args.lr, args.epochs, args.threshold, seed=args.seed,
        )
        print(f"\nTop {args.top} Single-Layer FF configurations (ranked by val_f1_c1):")
        print(df[DISPLAY_COLS].head(args.top).to_string(index=False))
        _save_csv(df, args.output_dir / "ff_tuning_results.csv")
        return

    if args.mode == "tune-mlp":
        df = sweep_mlp(
            train_df, val_df, test_df,
            args.missing, args.encoding, args.scaling,
            args.hidden, args.mlp_activation, args.lr, args.epochs, args.threshold, seed=args.seed,
        )
        print(f"\nTop {args.top} MLP configurations (ranked by val_f1_c1):")
        print(df[DISPLAY_COLS].head(args.top).to_string(index=False))
        _save_csv(df, args.output_dir / "mlp_tuning_results.csv")
        return

    if args.mode == "sweep-preproc":
        knn_df = sweep_knn(
            train_df, val_df, test_df,
            args.missing, args.encoding, args.scaling,
            [args.metric[0]], [args.k_method[0]], [args.k] if args.k_method[0] == "manual" else args.k_values,
            n_folds=args.folds, seed=args.seed,
        )
        ff_df = sweep_feedforward(
            train_df, val_df, test_df,
            args.missing, args.encoding, args.scaling,
            [args.ff_activation[0]], [args.lr[0]], [args.epochs[0]], [args.threshold[0]], seed=args.seed,
        )
        mlp_df = sweep_mlp(
            train_df, val_df, test_df,
            args.missing, args.encoding, args.scaling,
            [args.hidden[0]], [args.mlp_activation[0]], [args.lr[0]], [args.epochs[0]], [args.threshold[0]], seed=args.seed,
        )
        all_df = pd.concat([knn_df, ff_df, mlp_df], ignore_index=True)
        all_df = all_df.sort_values(["val_f1_c1", "val_accuracy"], ascending=False).reset_index(drop=True)
        print(f"\nTop {args.top} across all preprocessing combinations:")
        print(all_df[DISPLAY_COLS].head(args.top).to_string(index=False))
        _save_csv(all_df, args.output_dir / "preproc_sweep_results.csv")
        return

    # compare mode: side-by-side summary of KNN (val & cv5), Single-Layer FF, and MLP
    results = [
        evaluate_knn(train_df, val_df, test_df, "M3", "E3", "S2", metric="manhattan", k_method="cv5", seed=args.seed),
        evaluate_knn(train_df, val_df, test_df, "M3", "E3", "S2", metric="manhattan", k_method="val", seed=args.seed),
        evaluate_feedforward(train_df, val_df, test_df, "M1", "E3", "S3", activation="Leaky ReLU", lr=0.1, epochs=100, seed=args.seed),
        evaluate_mlp(train_df, val_df, test_df, "M1", "E3", "S3", n_hidden=3, activation="relu", lr=0.5, epochs=300, seed=args.seed),
    ]
    for r in results:
        print_single_report(r)
    comp_df = pd.DataFrame([r["row"] for r in results])
    _save_csv(comp_df, args.output_dir / "model_comparison_summary.csv")


if __name__ == "__main__":
    main()
