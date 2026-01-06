
import os
import sys
import inspect
import polars as pl
import numpy as np
from datetime import datetime, timedelta

# 0. 路径挂载
project_root = "/content/drive/MyDrive/BTC_HFT_FASANARA"
src_path = os.path.join(project_root, "src")
if src_path not in sys.path:
    sys.path.insert(0, src_path)

# 1. 导入所有 Alpha 模块
import alpha.predictive as predictive
import alpha.execution as execution
import alpha.microstructure as microstructure
import analytics.regime as regime
from alpha.base import BaseAlpha
from stability.denoise import NoiseCanceller
from stability.microstructure import MicrostructureGuard
from portfolio.optimizer import SignalOptimizer

# ==============================================================================
# HFT Factor Factory (The Zoo Keeper)
# ==============================================================================
class FactorZooBuilder:
    def __init__(self):
        self.factors = []
        self.modules = [predictive, execution, microstructure, regime]
        
    def auto_discover(self):
        print(f"🕵️‍♀️ [Auto-Discovery] Scanning modules for Alpha Factors...")
        count = 0
        for mod in self.modules:
            for name, obj in inspect.getmembers(mod):
                if inspect.isclass(obj) and issubclass(obj, BaseAlpha) and name != 'BaseAlpha':
                    self.factors.append(obj(name=name, category=mod.__name__.split('.')[-1]))
                    count += 1
                    print(f"   -> Found Factor: {name} ({mod.__name__})")
        print(f"✅ Total Factors Discovered: {count}")

    def load_real_data(self, path: str) -> pl.DataFrame:
        """
        [Advanced] Dynamic Dollar Bar Resampler
        Goal: Target approx. 1 bar every 10 seconds on average.
        """
        print(f"📂 [IO] Loading Raw Tick Data: {path}")
        df_ticks = pl.read_parquet(path).sort("dt")
        
        # 1. 计算每一笔的成交金额
        df_ticks = df_ticks.with_columns(
            (pl.col("price") * pl.col("qty")).alias("_tick_turnover")
        )

        # 2. 动态计算阈值
        # 我们目标是平均 10s 一个 Bar。
        total_turnover = df_ticks["_tick_turnover"].sum()
        total_duration_secs = (df_ticks["dt"].max() - df_ticks["dt"].min()).total_seconds()
        
        # 目标频率 (Hz): 0.1 Hz = 10s/bar
        target_frequency_secs = 10.0 
        expected_bars = total_duration_secs / target_frequency_secs
        
        # 算出最科学的阈值
        dynamic_threshold = total_turnover / expected_bars
        
        print(f"   ⚖️ [Optimization] Total Duration: {total_duration_secs/3600:.2f} hours")
        print(f"   ⚖️ [Optimization] Dynamic Dollar Threshold set to: {dynamic_threshold:,.0f} USDT")

        # 3. 产生 Dollar Bar ID
        df_bars = df_ticks.with_columns(
            (pl.col("_tick_turnover").cum_sum() // dynamic_threshold).alias("group_id")
        ).group_by("group_id").agg([
            pl.col("dt").last().alias("dt"),
            pl.col("price").first().alias("open"),
            pl.col("price").max().alias("high"),
            pl.col("price").min().alias("low"),
            pl.col("price").last().alias("close"),
            pl.col("qty").sum().alias("volume"),
            pl.col("qty").filter(pl.col("side").cast(pl.String).str.to_lowercase() == "buy").sum().fill_null(0).alias("buy_vol"),
            pl.col("qty").filter(pl.col("side").cast(pl.String).str.to_lowercase() == "sell").sum().fill_null(0).alias("sell_vol"),
            ((pl.col("price") * pl.col("qty")).sum() / pl.col("qty").sum()).alias("vwap"),
            pl.count().alias("trade_count")
        ]).sort("dt")

        df_bars = df_bars.with_columns(
            (pl.col("vwap") * pl.col("volume")).alias("turnover")
        ).drop("group_id")

        print(f"   -> Dynamic Dollar Bars Generated: {df_bars.shape}")
        return df_bars

    def run_pipeline(self, df: pl.DataFrame) -> pl.DataFrame:
        """
        [Execution] The Main Calculation Engine
        """
        print("-" * 60)
        print("🚀 [Pipeline] Starting Factor Calculation Engine...")
        
        # 1. Convert to Lazy for Optimization
        lazy_df = df.lazy()
        
        # 2. Pre-processing: Denoise
        print("   -> Applying Kalman Filter & Robust Volatility...")
        # Check if kalman_price already exists to avoid recalc
        schema = df.schema
        if "kalman_price" not in schema:
            lazy_df = NoiseCanceller.kalman_filter(lazy_df)
        if "vol_robust" not in schema:
            lazy_df = NoiseCanceller.robust_volatility(lazy_df)
        
        # 3. Factor Calculation
        factor_exprs = []
        feature_names = []
        
        for factor in self.factors:
            try:
                expr = factor.calculate(lazy_df)
                factor_exprs.append(expr)
                feature_names.append(factor.name)
            except Exception as e:
                print(f"   ❌ Error computing {factor.name}: {e}")
            
        lazy_df = lazy_df.with_columns(factor_exprs)
        
        # 4. Post-processing: Microstructure Guard
        print("   -> Checking Signal Half-Life & Feasibility...")
        lazy_df = MicrostructureGuard.calc_signal_half_life(lazy_df, signal_col="kalman_noise")
        lazy_df = MicrostructureGuard.check_execution_feasibility(lazy_df)
        
        # 5. Collect Result
        print("⚡ [Polars] Executing Computational Graph (This may take a moment)...")
        res_df = lazy_df.collect()
        
        # 6. Optimizer: Orthogonalization
        momentum_cols = [c for c in res_df.columns if "momentum" in c.lower() or "trend" in c.lower()]
        if len(momentum_cols) > 1:
            print(f"   -> Orthogonalizing {len(momentum_cols)} Momentum Factors...")
            res_df = SignalOptimizer.orthogonalize_batch(
                res_df.lazy(), 
                anchor_col=momentum_cols[0], 
                target_cols=momentum_cols[1:]
            ).collect()
            
        print("✅ Pipeline Completed Successfully.")
        return res_df

# ==============================================================================
# Main Entry Point
# ==============================================================================
if __name__ == "__main__":
    builder = FactorZooBuilder()
    
    # 1. Discover Factors
    builder.auto_discover()
    
    # 2. Load REAL Data
    input_path = "/content/drive/MyDrive/BTC_HFT_FASANARA/data/processed/btcusdt_2025_12_cleaned.parquet"
    df_raw = builder.load_real_data(input_path)
    
    # 3. Run Pipeline
    df_zoo = builder.run_pipeline(df_raw)
    
    # 4. Inspect Results
    print("-" * 60)
    print("🦁 THE FACTOR ZOO (First 5 Rows):")
    print(df_zoo.tail(5))
    
    # 5. Save
    output_dir = "/content/drive/MyDrive/BTC_HFT_FASANARA/data/feature_zoo/"
    os.makedirs(output_dir, exist_ok=True)
    
    save_filename = "btcusdt_2025_12_factors.parquet"
    save_path = os.path.join(output_dir, save_filename)
    
    df_zoo.write_parquet(save_path)
    print(f"💾 Feature Zoo Saved to: {save_path}")
