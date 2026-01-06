
import polars as pl
import numpy as np
from typing import List, Optional

class SignalOptimizer:
    """
    [Production-Grade] Portfolio Optimizer & Feature Engineer

    1. Orthogonalization: Removes collinearity (Beta) from Alpha signals.
    2. Spectral Decomposition: Extracts multi-frequency signals (Trend vs Noise).
    3. Cost-Aware Sizing: Discretizes weights to reduce turnover (Dead-zone logic).
    """

    # ==============================================================================
    # 1. Rolling Orthogonalization (Batch Mode)
    # ==============================================================================
    @staticmethod
    def orthogonalize_batch(df: pl.LazyFrame, anchor_col: str, target_cols: List[str], window: int = 1000) -> pl.LazyFrame:
        """
        [Logic] Residualize a list of target features against a single anchor feature using rolling window.
        [Formula] Target_Resid = Target - Beta * Anchor
                  Beta = Cov(Target, Anchor) / Var(Anchor)
        [Use Case] Remove 'Market Beta' or 'Momentum Beta' from other signals to get Pure Alpha.
        """
        # 1. Calculate Anchor Rolling Variance (Reusable)
        q = df.with_columns(
            pl.col(anchor_col).rolling_var(window_size=window).alias("anchor_var")
        )

        expressions = []

        # 2. Iterate over targets to create residual expressions
        for target in target_cols:
            if target == anchor_col:
                continue

            # Rolling Beta = Cov(A, T) / Var(A)
            beta_expr = (
                pl.rolling_cov(anchor_col, target, window_size=window) /
                (pl.col("anchor_var") + 1e-9)
            )

            # Residual = Target - Beta * Anchor
            resid_expr = (pl.col(target) - beta_expr * pl.col(anchor_col))

            # Name convention: ortho_{target}
            expressions.append(resid_expr.alias(f"ortho_{target}"))

        # 3. Apply all transformations
        return q.with_columns(expressions).drop("anchor_var")

    # ==============================================================================
    # 2. Dyadic Spectral Decomposition (Log-Space)
    # ==============================================================================
    @staticmethod
    def spectral_decomposition(df: pl.LazyFrame, price_col: str = "close") -> pl.LazyFrame:
        """
        [Logic] Log-transform -> Dyadic Scales (2^n) -> Difference of Gaussians.
        [Why] Decomposes price action into High-Freq (Noise), Mid-Freq (Swing), Low-Freq (Trend).
        """
        # 1. Log Price
        # Use simple name for intermediate calc
        q = df.with_columns(pl.col(price_col).log().alias("_log_p"))

        # 2. Dyadic Rolling Means (approx. Gaussian filters)
        # Scales: 16 (Short), 128 (Medium), 1024 (Long)
        scales = [16, 128, 1024]

        ma_exprs = [
            pl.col("_log_p").rolling_mean(window_size=s).alias(f"_ma_{s}")
            for s in scales
        ]
        q = q.with_columns(ma_exprs)

        # 3. Band Extraction (Difference of Gaussians)
        # Band 1 (HF): Raw - MA_16
        # Band 2 (MF): MA_16 - MA_128
        # Band 3 (LF): MA_128 - MA_1024

        bands = [
            (pl.col("_log_p") - pl.col(f"_ma_{scales[0]}")).alias("spec_band_hf"),
            (pl.col(f"_ma_{scales[0]}") - pl.col(f"_ma_{scales[1]}")).alias("spec_band_mf"),
            (pl.col(f"_ma_{scales[1]}") - pl.col(f"_ma_{scales[2]}")).alias("spec_band_lf")
        ]

        # Return only new bands + original columns, drop intermediates
        return q.with_columns(bands).drop([f"_ma_{s}" for s in scales] + ["_log_p"])

    # ==============================================================================
    # 3. Cost-Aware Capital Allocation (Dead-Zone Logic)
    # ==============================================================================
    @staticmethod
    def cost_aware_sizing(
        df: pl.LazyFrame,
        signal_col: str,
        vol_col: str,
        regime_col: Optional[str] = None,
        step_size: float = 0.2,
        vol_target: float = 0.002
    ) -> pl.LazyFrame:
        """
        [Logic]
        1. Raw Weight = Signal (clipped -1 to 1)
        2. Regime Adjustment = Raw * (1 - Entropy) [Optional]
        3. Stepping (Dead-zone) = Round(Weight / Step) * Step
        4. Vol Scaling = Target_Vol / Realized_Vol

        [Result] Reduces turnover by ignoring small signal changes.
        """

        # 1. Base Signal
        weight = pl.col(signal_col).clip(-1.0, 1.0)

        # 2. Regime Filter (if provided)
        # Assuming regime_col is Entropy (0=Trend, 1=Noise)
        # If High Entropy (Noise), reduce size.
        if regime_col:
            # If entropy is missing, assume 0.5 neutral
            entropy = pl.col(regime_col).fill_null(0.5)
            # Confidence scalar: (1 - Entropy). e.g., Entropy 0.2 -> 0.8 Confidence
            weight = weight * (1.0 - entropy).clip(0.0, 1.0)

        # 3. Discretization (Stepping / Dead-zone)
        # E.g., step=0.25: 0.1->0, 0.3->0.25. Prevents micro-trading.
        weight_stepped = (weight / step_size).round() * step_size

        # 4. Volatility Scaling (Risk Parity)
        # Don't blow up if vol is tiny (add epsilon)
        vol_scalar = (vol_target / (pl.col(vol_col) + 1e-9)).clip(0.0, 2.0) # Cap leverage at 2x

        final_weight = (weight_stepped * vol_scalar).alias("target_position")

        return df.with_columns(final_weight)

