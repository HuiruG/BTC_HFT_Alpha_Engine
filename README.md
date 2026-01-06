# 🦁 Bitcoin HFT Alpha Engine: The "Ultimate Zoo"
> **Institutional-Grade Microstructure Signal Discovery using Polars, Kalman Filters & LightGBM**

![Status](https://img.shields.io/badge/Status-Research_Complete-success)
![Win Rate](https://img.shields.io/badge/Win_Rate-66.26%25-brightgreen)
![Alpha](https://img.shields.io/badge/Gross_Alpha-+2875_bps-blue)
![Tech](https://img.shields.io/badge/Stack-Polars_|_LightGBM_|_Kalman-orange)

## 📖 Executive Summary
This repository hosts a high-frequency trading (HFT) research pipeline designed to extract predictive short-term signals from Bitcoin Level 1 market data. Unlike traditional technical analysis, this engine employs **Signal Processing (Kalman Filters)**, **Orthogonal Feature Engineering**, and **Regime Detection** to isolate structural market inefficiencies.

**Research Verdict (Dec 2025 - Ultimate Zoo Dataset):**
The model demonstrates exceptional predictive power with a **66.26% Directional Win Rate** and **+2,875 bps Gross Alpha** in out-of-sample testing.

## 📊 Key Performance Metrics
| Metric | Result | Interpretation |
| :--- | :--- | :--- |
| **Directional Accuracy** | **66.26%** | Statistical significance far exceeding random walk. |
| **Gross Alpha** | **+2,875 bps** | Total captured signal movement. |
| **Gross Sharpe** | **> 30.0** | Extremely high risk-adjusted returns (theoretical). |
| **Turnover** | **6,570** | High-frequency regime (~1 trade every 6 minutes). |

> **Note:** The strategy is viable for **Market Making** (Maker PnL = Gross Alpha) or VIP Zero-Fee tiers, but structurally unprofitable as a Retail Taker.

## 🧠 Core Architecture
* **Stability Layer:** Kalman Filter & Robust Volatility (MAD).
* **Feature Engineering:** "Ultimate Zoo" (35+ features) + Gram-Schmidt Orthogonalization.
* **Regime Awareness:** Entropy Filter & Fisher Proxy.

## 🚀 Usage
1. `pip install -r requirements.txt`
2. `python src/strategy/train.py`

## ⚖️ Disclaimer
This project is for educational and research purposes only.
