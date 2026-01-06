
import polars as pl
import numpy as np
from alpha.base import BaseAlpha

# ==============================================================================
# 1. Self-Exciting Process (The "True" Hawkes Proxy)
# ==============================================================================
class SelfExcitingBurst(BaseAlpha):
    """
    [Signal] Trade Arrival Burstiness (Hawkes Proxy)
    [Logic] Intensity_Fast / Intensity_Slow (using Exponential Decay)
    [Upgrade] Using EWM (Exponential Kernel) instead of SMA to mimic
              Hawkes decay kernel: lambda(t) ~ exp(-beta * t).
    """
    def calculate(self, df: pl.LazyFrame) -> pl.Expr:
        # Fast span mimics high beta (quick decay), Slow span mimics baseline
        fast_span = self.params.get("fast_span", 10)
        slow_span = self.params.get("slow_span", 100)

        count = pl.col("trade_count").fill_null(0)

        # Exponential decay kernels
        # EWM is mathematically closer to the memory kernel of a Hawkes process
        intensity_fast = count.ewm_mean(span=fast_span, adjust=False)
        intensity_slow = count.ewm_mean(span=slow_span, adjust=False)

        # Burst Ratio: > 1.0 means we are in a self-exciting cascade
        return (intensity_fast / (intensity_slow + 1e-9)).alias("alpha_self_exciting")

# ==============================================================================
# 2. Psychological Barriers (The "Real" Clustering)
# ==============================================================================
class PsychologicalBarrier(BaseAlpha):
    """
    [Signal] Distance to Psychological Round Numbers ($100 / $1000)
    [Logic] Inverse distance to nearest $100 level.
    [Upgrade] Targets $100 levels instead of $1. Captures 'Front-running' zones.
    """
    def calculate(self, df: pl.LazyFrame) -> pl.Expr:
        window = self.params.get("window", 20)
        level = self.params.get("level", 100.0) # Focus on $100 steps

        close = pl.col("close")

        # Calculate modulo
        # e.g., Price 95098. mod 100 = 98. Dist to 100 = 2.
        rem = close % level

        # Distance to nearest barrier (either 0 or 100)
        # We use min(rem, level - rem)
        dist = pl.min_horizontal(rem, level - rem)

        # Signal: Proximity Score (0 to 1).
        # 1.0 means we are EXACTLY at the barrier or front-running it closely.
        # We use an exponential decay kernel for the distance score.
        score = (-0.1 * dist).exp()

        # Rolling density of barrier interactions
        return score.rolling_mean(window).alias("alpha_psych_barrier")

# ==============================================================================
# 3. De-Biased Flow Correlation (The "Robust" Persistence)
# ==============================================================================
class DeBiasedFlowCorr(BaseAlpha):
    """
    [Signal] Order Flow Autocorrelation Decay (De-meaned)
    [Logic] Corr(Sign_t, Sign_{t-k}) ratio.
    [Upgrade] Uses Pearson Correlation (rolling_corr) to handle Mean-Shifts
              during strong trends. Solves the 'Trend Bias' issue.
    """
    def calculate(self, df: pl.LazyFrame) -> pl.Expr:
        short_lag = self.params.get("short_lag", 1)
        long_lag = self.params.get("long_lag", 5)
        window = self.params.get("window", 50)

        # 1. Trade Sign (+1 / -1)
        # Using volume weighted sign is even better, but let's stick to sign persistence
        # as a measure of 'Information Assymetry'
        sign = (pl.col("buy_vol") - pl.col("sell_vol")).sign().fill_null(0)

        # 2. Rolling Pearson Correlation
        # This automatically subtracts the mean (De-trending) inside the window
        corr_short = pl.rolling_corr(sign, sign.shift(short_lag), window_size=window).fill_null(0)
        corr_long = pl.rolling_corr(sign, sign.shift(long_lag), window_size=window).fill_null(0)

        # 3. Decay Ratio
        # High Ratio (~1.0) -> Memory is long (Iceberg / Splitting)
        # Low Ratio (->0.0) -> Memory implies noise (Efficiency)
        # We clamp denominator to avoid exploding ratios on zero correlation
        return (corr_short / (corr_long.abs() + 0.1)).alias("alpha_flow_decay")

# ==============================================================================
# 4. Trade Size Entropy (The "Smart Money" Detector)
# ==============================================================================
class TradeSizeEntropy(BaseAlpha):
    """
    [Signal] Entropy of Trade Sizes (Coefficient of Variation)
    [Logic] Std(Vol) / Mean(Vol)
    [Predicts] Low Entropy = Algo (Iceberg); High Entropy = Retail/Chaos.
    [Status] Kept as is (Logic is solid).
    """
    def calculate(self, df: pl.LazyFrame) -> pl.Expr:
        window = self.params.get("window", 50)
        vol = pl.col("volume").fill_null(0)

        roll_mean = vol.rolling_mean(window)
        roll_std = vol.rolling_std(window)

        # CV calculation
        return (roll_std / (roll_mean + 1e-9)).alias("alpha_size_entropy")

# ==============================================================================
# 5. Fractal Dimension (The "Regime" Switch)
# ==============================================================================
class FractalDimension(BaseAlpha):
    """
    [Signal] Variance Ratio (Hurst Proxy)
    [Logic] Var(2-period) / (2 * Var(1-period))
    [Predicts] Trend (>1) vs Mean Reversion (<1).
    [Status] Kept as is (Classic Lo-MacKinlay).
    """
    def calculate(self, df: pl.LazyFrame) -> pl.Expr:
        window = self.params.get("window", 50)

        r1 = pl.col("close").forward_fill().log().diff().fill_null(0)
        r2 = pl.col("close").forward_fill().log().diff(n=2).fill_null(0)

        var1 = r1.rolling_var(window)
        var2 = r2.rolling_var(window)

        vr = var2 / (2 * var1 + 1e-9)
        return vr.alias("alpha_fractal_dim")
