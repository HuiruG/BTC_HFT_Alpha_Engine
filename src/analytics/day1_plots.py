
import polars as pl
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from scipy.optimize import curve_fit

def setup_style():
    """配置学术级绘图风格"""
    sns.set_theme(style="whitegrid", context="paper", font_scale=1.2)
    plt.rcParams['figure.figsize'] = (10, 6)
    plt.rcParams['axes.titlesize'] = 16
    plt.rcParams['axes.labelsize'] = 14

def plot_volatility_signature(df: pl.DataFrame, output_dir: Path):
    """
    绘制波动率签名图 (Volatility Signature)
    逻辑：计算不同频率下的年化波动率，观察均值回归特性。
    """
    print("📊 正在计算 Volatility Signature...")

    # 定义采样周期
    intervals = ["100ms", "500ms", "1s", "5s", "10s", "30s", "1m", "5m"]
    volatilities = []

    # 预计算：转换时间并排序
    df = df.sort("dt")

    for interval in intervals:
        # 降采样 (Downsampling)
        # 使用 'last' 价格作为该 K 线的收盘价
        resampled = (
            df.group_by_dynamic("dt", every=interval)
            .agg(pl.col("price").last().alias("close"))
            .select([
                pl.col("close").log().diff().alias("log_ret") # 对数收益率
            ])
            .drop_nulls()
        )

        # 计算标准差
        std_dev = resampled["log_ret"].std()

        # 年化因子 (假设 24/7 交易)
        # sqrt(Seconds_in_Year / Interval_Seconds)
        seconds_map = {
            "100ms": 0.1, "500ms": 0.5, "1s": 1, "5s": 5, "10s": 10,
            "30s": 30, "1m": 60, "5m": 300
        }
        sec = seconds_map[interval]
        annual_factor = np.sqrt((365 * 24 * 3600) / sec)

        # 存入结果
        if std_dev is not None:
            volatilities.append(std_dev * annual_factor)
        else:
            volatilities.append(0)

    # 绘图
    plt.figure()
    plt.plot(intervals, volatilities, marker='o', linestyle='-', linewidth=2.5, color='#2c3e50')
    plt.title("Volatility Signature: Realized Vol vs Sampling Freq")
    plt.ylabel("Annualized Volatility (Log Scale)")
    plt.xlabel("Sampling Frequency")
    plt.yscale("log") # 双对数坐标是行业标准
    plt.grid(True, which="both", ls="--", alpha=0.5)

    # 标注
    plt.text(0, volatilities[0]*0.95, "Microstructure Noise Zone", fontsize=10, color='red')
    plt.text(len(intervals)-1, volatilities[-1]*1.05, "Fundamental Volatility", fontsize=10, color='green', ha='right')

    out_path = output_dir / "volatility_signature.png"
    plt.savefig(out_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"✅ Volatility Signature 保存至: {out_path}")

def plot_trade_sign_autocorr(df: pl.DataFrame, output_dir: Path):
    """
    绘制交易方向自相关图 (Trade Sign Autocorrelation)
    逻辑：检验订单流的长记忆性 (Order Splitting)。
    """
    print("📊 正在计算 Trade Sign Autocorrelation...")

    # 取前 100万笔交易计算 (样本足够大)
    # Side: Buy=1, Sell=-1
    subset = df.head(1_000_000)
    signs = subset["side"].to_numpy()

    lags = np.arange(1, 51) # 看前 50 笔 lag
    acfs = []

    # 快速计算自相关
    # 原始公式：Corr(X_t, X_{t-k})
    y = signs - signs.mean() # 中心化
    n = len(y)
    var_y = np.var(y)

    for lag in lags:
        c = np.mean(y[:-lag] * y[lag:]) / var_y
        acfs.append(c)

    # 幂律拟合 (Power Law Fit) y = A * x^(-gamma)
    def power_law(x, a, gamma):
        return a * np.power(x, -gamma)

    try:
        popt, _ = curve_fit(power_law, lags, acfs, maxfev=2000)
        fitted_y = power_law(lags, *popt)
        gamma = popt[1]
        fit_label = f"Power Law Fit ($\gamma={gamma:.2f}$)"
    except:
        fitted_y = None
        fit_label = "Fit Failed"

    # 绘图
    plt.figure()
    plt.bar(lags, acfs, color='#3498db', alpha=0.7, label='Autocorrelation', width=0.8)
    if fitted_y is not None:
        plt.plot(lags, fitted_y, 'r--', linewidth=2, label=fit_label)

    plt.title("Trade Sign Autocorrelation (Order Splitting Evidence)")
    plt.xlabel("Lag (Number of Trades)")
    plt.ylabel("Autocorrelation")
    plt.axhline(0, color='black', lw=0.8)
    plt.legend()
    plt.grid(axis='y', ls="--", alpha=0.5)

    out_path = output_dir / "trade_sign_autocorr.png"
    plt.savefig(out_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"✅ Trade Sign Autocorr 保存至: {out_path}")

    # 顶级 Quant 的 Insight 输出
    if fitted_y is not None:
        print("-" * 50)
        print(f"🔍 QUANT INSIGHT:")
        print(f"  Gamma (Decay Rate) = {gamma:.3f}")
        if gamma < 0.5:
            print("  -> 市场充满长时效的大型拆单 (Iceberg Orders). 趋势持续性极强。")
        else:
            print("  -> 订单流较为随机，或 HFT 做市商对冲极快。")
        print("-" * 50)

def run_day1_analytics(config):
    setup_style()

    input_path = config.processed / "btcusdt_2025_12_cleaned.parquet"
    output_dir = config.outputs / "plots/day1"
    output_dir.mkdir(parents=True, exist_ok=True)

    if not input_path.exists():
        print("❌ 找不到 Cleaned Data，请先运行 Data Cleaning 步骤。")
        return

    # 加载数据 (Polars)
    df = pl.read_parquet(input_path)
    print(f"Loaded {len(df):,} rows.")

    # 1. 波动率签名
    plot_volatility_signature(df, output_dir)

    # 2. 交易自相关
    plot_trade_sign_autocorr(df, output_dir)
