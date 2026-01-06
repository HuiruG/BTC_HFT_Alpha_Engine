
import polars as pl
import pandas as pd  # <--- 关键修复：补全 Pandas 导入
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

def plot_market_impact_curve(df: pl.DataFrame, output_dir: Path):
    """
    绘制市场冲击曲线 (The 'S-Curve' of HFT)

    Logic:
    1. 将 Trade Imbalance (TFI) 分为 20 个档位 (Deciles)。
    2. 计算每个档位下，未来 1-period 的平均收益率 (Conditional Expectation)。
    3. 观察曲线形状：通常是 S 型 (Linear -> Saturated)。
    """
    print("📊 计算 Market Impact Curve (E[r | Imbalance])...")

    # 1. 准备数据
    # 我们需要 Imbalance 和 未来收益
    q = (
        df.lazy()
        .with_columns([
            # 重算 TFI (防止之前没保存)
            ((pl.col("buy_vol") - pl.col("sell_vol")) / (pl.col("buy_vol") + pl.col("sell_vol") + 1e-9)).alias("imbalance"),
            # 未来收益 (bps)
            (pl.col("close").log().diff().shift(-1) * 10000).alias("next_ret_bps")
        ])
        .drop_nulls()
        .select(["imbalance", "next_ret_bps"])
    )

    data = q.collect()

    # 2. 分箱 (Binning)
    # 将 Imbalance 从 -1 到 1 分为 20 个组
    # 使用 pandas qcut 或 polars 的 floor/round 处理
    pdf = data.to_pandas()
    # qcut 按照样本数量均分，更能反映真实分布下的冲击
    pdf["bin"] = pd.qcut(pdf["imbalance"], q=20, labels=False, duplicates='drop')

    # 3. 聚合
    agg = pdf.groupby("bin").agg({
        "imbalance": "mean",
        "next_ret_bps": "mean"
    })

    # 4. 绘图
    plt.figure(figsize=(10, 6))

    # 散点 + 3次多项式拟合连线
    sns.regplot(
        x=agg["imbalance"],
        y=agg["next_ret_bps"],
        order=3,
        scatter_kws={'s': 100, 'color': '#2980b9'},
        line_kws={'color': '#e74c3c', 'linewidth': 2}
    )

    plt.title("Market Impact Curve: Conditional Price Move vs Order Flow", fontsize=14)
    plt.xlabel("Trade Flow Imbalance (Sell < 0 < Buy)", fontsize=12)
    plt.ylabel("Next 100ms Return (bps)", fontsize=12)
    plt.axhline(0, color='black', linestyle='--', alpha=0.5)
    plt.axvline(0, color='black', linestyle='--', alpha=0.5)
    plt.grid(True, linestyle=':', alpha=0.6)

    # 标注 Top Quant Insight
    plt.text(agg["imbalance"].min(), agg["next_ret_bps"].max(), "Liquidity Depletion Zone", color='red')

    out_path = output_dir / "market_impact_curve.png"
    plt.savefig(out_path)
    print(f"✅ Market Impact Curve 保存至: {out_path}")

def run_impact_analysis(config):
    # 1. Load 100ms Bars
    input_path = config.processed / "bars/btcusdt_2025_12_100ms.parquet"
    output_dir = config.outputs / "plots/day3"
    output_dir.mkdir(parents=True, exist_ok=True)

    if not input_path.exists():
        print("❌ 找不到 100ms Bar 数据，请先运行 Day 1 BarGenerator。")
        return

    df = pl.read_parquet(input_path)
    print(f"Loaded {len(df):,} bars.")

    # 2. Plot Impact Curve
    plot_market_impact_curve(df, output_dir)
