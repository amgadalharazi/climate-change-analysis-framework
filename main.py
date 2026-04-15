"""
Author: Amgad Alharazi
Fully offline climate risk analysis for Yemen.
All outputs are saved in a 'results' folder as a PDF report + CSV files.
"""

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from scipy import stats
from scipy.stats import genextreme, linregress, bootstrap
import warnings

warnings.filterwarnings("ignore")

# ===============================
# CONFIGURATION
# ===============================
LAT, LON = 15.37, 44.19  # Sana'a, Yemen (reference only)
START_HIST = "1990-01-01"
END_HIST = "2023-12-31"
FUTURE_YEARS = [2040, 2060]
SSP_SCENARIOS = ["ssp245", "ssp585"]  # labels for future scenarios

# Create output folder
OUTPUT_DIR = "results"
os.makedirs(OUTPUT_DIR, exist_ok=True)


# ===============================
# 1. SYNTHETIC HISTORICAL DATA GENERATION
# ===============================
def generate_synthetic_historical():
    """Generate realistic daily climate data for Sana'a, Yemen (1990-2023)."""
    print("📁 Generating synthetic historical climate data (1990-2023)...")
    date_range = pd.date_range(START_HIST, END_HIST, freq="D")
    np.random.seed(42)

    days_of_year = date_range.dayofyear

    # Temperature
    temp_mean = 18 + 8 * np.sin(2 * np.pi * (days_of_year - 15) / 365)
    temp_mean += np.random.normal(0, 1.5, len(date_range))
    temp_max = temp_mean + np.random.uniform(4, 7, len(date_range))
    temp_min = temp_mean - np.random.uniform(4, 7, len(date_range))

    # Rainfall
    rainfall = np.zeros(len(date_range))
    spring = (date_range.month == 3) | (date_range.month == 4)
    rainfall[spring] = np.random.exponential(4, size=np.sum(spring))
    summer = (date_range.month == 7) | (date_range.month == 8)
    rainfall[summer] = np.random.exponential(6, size=np.sum(summer))
    heavy = np.random.random(len(date_range)) < 0.05
    rainfall[heavy] += np.random.gamma(8, 3, size=np.sum(heavy))
    rainfall = np.clip(rainfall, 0, 80)

    # Humidity
    hum_base = 45 + 25 * np.sin(2 * np.pi * (days_of_year - 80) / 365)
    humidity = hum_base + np.random.normal(0, 8, len(date_range))
    humidity = np.clip(humidity, 15, 95)

    # Wind speed
    wind = 4 + 3 * np.sin(2 * np.pi * (days_of_year - 150) / 365)
    wind += np.random.exponential(0.8, len(date_range))
    wind = np.clip(wind, 1, 15)

    # Solar radiation
    solar_rad = 12 + 10 * np.sin(2 * np.pi * (days_of_year - 80) / 365)
    solar_rad += np.random.normal(0, 2.5, len(date_range))
    solar_rad = np.clip(solar_rad, 4, 30)

    df = pd.DataFrame(
        {
            "Date": date_range,
            "Temp_Mean": temp_mean,
            "Temp_Max": temp_max,
            "Temp_Min": temp_min,
            "Rainfall": rainfall,
            "Humidity": humidity,
            "Wind": wind,
            "Solar_Rad": solar_rad,
        }
    )
    df["Year"] = df["Date"].dt.year
    df["Month"] = df["Date"].dt.month
    return df


# ===============================
# 2. FUTURE PROJECTIONS (DELTA METHOD)
# ===============================
def apply_delta_method(historical_df, temp_increase=2.0, rain_factor=1.2):
    fut_df = historical_df.copy()
    fut_df["Temp_Mean"] += temp_increase
    fut_df["Temp_Max"] += temp_increase
    fut_df["Temp_Min"] += temp_increase
    fut_df["Rainfall"] *= rain_factor
    return fut_df


# ===============================
# 3. PHYSICAL PROCESSING
# ===============================
def penman_monteith_et(T_mean, T_max, T_min, wind, solar_rad, rh, elevation=2200):
    G = 0.0
    P = 101.3 * ((293 - 0.0065 * elevation) / 293) ** 5.26
    gamma = 0.000665 * P
    es_tmax = 0.6108 * np.exp(17.27 * T_max / (T_max + 237.3))
    es_tmin = 0.6108 * np.exp(17.27 * T_min / (T_min + 237.3))
    es = (es_tmax + es_tmin) / 2
    ea = es * (rh / 100)
    delta = 4098 * es / (T_mean + 237.3) ** 2
    Rn = 0.77 * solar_rad
    u2 = wind * 0.75
    numerator = 0.408 * delta * (Rn - G) + gamma * (900 / (T_mean + 273)) * u2 * (
        es - ea
    )
    denominator = delta + gamma * (1 + 0.34 * u2)
    et = numerator / denominator
    return np.maximum(et, 0)


def dynamic_runoff(rainfall, intensity_factor=1.0):
    threshold = 20 / intensity_factor
    runoff_coef = np.where(rainfall > threshold, 0.7, 0.2)
    runoff_coef = np.where(rainfall > 50, 0.85, runoff_coef)
    return runoff_coef * rainfall


def process_enhanced(df, source="historical"):
    df = df.copy()
    df["ET"] = penman_monteith_et(
        df["Temp_Mean"],
        df["Temp_Max"],
        df["Temp_Min"],
        df["Wind"],
        df["Solar_Rad"],
        df["Humidity"],
    )
    intensity_factor = 1.0 if source == "historical" else 1.3
    df["Runoff"] = dynamic_runoff(df["Rainfall"], intensity_factor)
    df["Infiltration"] = df["Rainfall"] - df["Runoff"]
    df["Groundwater_Recharge"] = np.maximum(0, df["Infiltration"] - 0.3 * df["ET"])
    df["Water_Balance"] = df["Rainfall"] - df["ET"]
    rolling_mean = df["Rainfall"].rolling(90, min_periods=10).mean()
    rolling_std = df["Rainfall"].rolling(90, min_periods=10).std()
    df["SPI_approx"] = (df["Rainfall"] - rolling_mean) / rolling_std
    df["High_Runoff_Day"] = (df["Runoff"] > 5).astype(int)
    # Wet-bulb temperature
    df["WetBulb"] = (
        df["Temp_Mean"] * np.arctan(0.151977 * (df["Humidity"] + 8.313659) ** 0.5)
        + np.arctan(df["Temp_Mean"] + df["Humidity"])
        - np.arctan(df["Humidity"] - 1.676331)
        + 0.00391838 * (df["Humidity"]) ** 1.5 * np.arctan(0.023101 * df["Humidity"])
        - 4.686035
    )
    df["HeatStress_Danger"] = (df["WetBulb"] > 30).astype(int)
    return df


# ===============================
# 4. STATISTICAL ANALYSIS
# ===============================
def mann_kendall_test(series):
    series = series.dropna().values
    n = len(series)
    if n < 3:
        return np.nan, np.nan, np.nan
    slopes = []
    for i in range(n):
        for j in range(i + 1, n):
            slopes.append((series[j] - series[i]) / (j - i))
    slope = np.median(slopes)
    s = 0
    for i in range(n):
        for j in range(i + 1, n):
            s += np.sign(series[j] - series[i])
    var_s = n * (n - 1) * (2 * n + 5) / 18
    if s > 0:
        z = (s - 1) / np.sqrt(var_s)
    elif s < 0:
        z = (s + 1) / np.sqrt(var_s)
    else:
        z = 0
    p = 2 * (1 - stats.norm.cdf(abs(z)))
    return slope, p, z


def bootstrap_confidence(data, statistic=np.mean, n_resamples=1000):
    data = np.asarray(data).flatten()
    if len(data) < 2:
        return (np.nan, np.nan)
    try:
        res = bootstrap((data,), statistic, n_resamples=n_resamples, method="BCa")
        return res.confidence_interval
    except Exception:
        res = bootstrap(
            (data,), statistic, n_resamples=n_resamples, method="percentile"
        )
        return res.confidence_interval


def extreme_value_analysis(annual_max_rainfall):
    annual_max_rainfall = annual_max_rainfall.dropna()
    if len(annual_max_rainfall) < 10:
        return np.nan, np.nan, (np.nan, np.nan, np.nan)
    params = genextreme.fit(annual_max_rainfall)
    rp_50 = genextreme.ppf(1 - 1 / 50, *params)
    rp_100 = genextreme.ppf(1 - 1 / 100, *params)
    return rp_50, rp_100, params


# ===============================
# 5. AGGREGATION FUNCTIONS
# ===============================
def aggregate_annual(df):
    annual = (
        df.groupby("Year")
        .agg(
            {
                "Temp_Mean": "mean",
                "Rainfall": "sum",
                "ET": "sum",
                "Runoff": "sum",
                "Groundwater_Recharge": "sum",
                "High_Runoff_Day": "sum",
                "HeatStress_Danger": "sum",
                "Water_Balance": "sum",
            }
        )
        .reset_index()
    )
    return annual


def aggregate_monthly_climatology(df):
    monthly = (
        df.groupby("Month")
        .agg({"Temp_Mean": "mean", "Rainfall": "mean", "ET": "mean", "Runoff": "mean"})
        .reset_index()
    )
    return monthly


# ===============================
# 6. PDF REPORT GENERATION
# ===============================
def create_table(ax, data, title, col_labels=None, cell_text=None, bbox=[0, 0, 1, 1]):
    """Helper to draw a table on a matplotlib axis."""
    ax.axis("off")
    if col_labels is None:
        col_labels = data.columns.tolist()
    if cell_text is None:
        cell_text = data.values.tolist()
    table = ax.table(
        cellText=cell_text, colLabels=col_labels, loc="center", cellLoc="center"
    )
    table.auto_set_font_size(False)
    table.set_fontsize(8)
    table.scale(1.2, 1.5)
    ax.set_title(title, fontsize=12, weight="bold", pad=20)


def create_pdf_report(
    pdf_path,
    hist_df,
    annual_hist,
    monthly_clim,
    future_data,
    trend_results,
    extreme_results,
    future_table,
):
    """
    Generate multi-page PDF with plots and tables.
    """
    with PdfPages(pdf_path) as pdf:
        # ----- Page 1: Dashboard (3x3 subplots) -----
        fig, axes = plt.subplots(3, 3, figsize=(15, 12))
        axes = axes.flatten()

        # 1. Temperature trend
        slope, intercept, r_value, p_value, std_err = linregress(
            annual_hist["Year"], annual_hist["Temp_Mean"]
        )
        axes[0].plot(
            annual_hist["Year"],
            annual_hist["Temp_Mean"],
            "o-",
            color="red",
            label="Observed",
        )
        axes[0].plot(
            annual_hist["Year"],
            slope * annual_hist["Year"] + intercept,
            "k--",
            label=f"Trend (p={p_value:.3f})",
        )
        axes[0].set_title("Temperature Trend")
        axes[0].legend()

        # 2. Annual rainfall
        axes[1].bar(annual_hist["Year"], annual_hist["Rainfall"], color="skyblue")
        axes[1].axhline(
            annual_hist["Rainfall"].quantile(0.9),
            color="orange",
            linestyle="--",
            label="90th percentile",
        )
        axes[1].set_title("Annual Rainfall")
        axes[1].legend()

        # 3. Water balance
        axes[2].plot(annual_hist["Year"], annual_hist["Water_Balance"], "g-")
        axes[2].axhline(0, color="k", linestyle=":")
        axes[2].set_title("Annual Water Balance (Rain - ET)")

        # 4. Groundwater recharge
        axes[3].plot(
            annual_hist["Year"],
            annual_hist["Groundwater_Recharge"],
            "b-",
            label="Recharge",
        )
        axes[3].fill_between(
            annual_hist["Year"], 0, annual_hist["Groundwater_Recharge"], alpha=0.3
        )
        axes[3].set_title("Groundwater Recharge (mm/yr)")

        # 5. Flood days
        axes[4].plot(
            annual_hist["Year"],
            annual_hist["High_Runoff_Day"],
            "r-",
            label="Flood days",
        )
        axes[4].set_title("Annual Flood Days (>5mm runoff)")

        # 6. Heat stress days
        axes[5].plot(
            annual_hist["Year"],
            annual_hist["HeatStress_Danger"],
            "orange",
            label="Danger days",
        )
        axes[5].set_title("Heat Stress Days (WB>30°C)")

        # 7. Seasonal cycle
        axes[6].plot(
            monthly_clim["Month"], monthly_clim["Rainfall"], "b-", label="Rainfall"
        )
        axes[6].plot(monthly_clim["Month"], monthly_clim["ET"], "r--", label="ET")
        axes[6].set_xticks(range(1, 13))
        axes[6].set_title("Seasonal Cycle")
        axes[6].legend()

        # 8. Future temperature comparison
        future_temps = []
        future_labels = []
        for scenario in SSP_SCENARIOS:
            for year in FUTURE_YEARS:
                key = f"{scenario}_{year}"
                future_temps.append(future_data[key]["Temp_Mean"].mean())
                future_labels.append(f"{scenario[:5]}-{year}")
        axes[7].bar(
            future_labels, future_temps, color=["coral", "coral", "darkred", "darkred"]
        )
        axes[7].axhline(
            annual_hist["Temp_Mean"].mean(),
            color="blue",
            linestyle="-",
            label="Historical mean",
        )
        axes[7].set_title("Future Temperature (°C)")
        axes[7].legend()

        # 9. Extreme rainfall return levels
        if not np.isnan(extreme_results["rp50"]):
            rp = np.array([2, 5, 10, 20, 50, 100, 200])
            quantiles = genextreme.ppf(1 - 1 / rp, *extreme_results["params"])
            axes[8].plot(rp, quantiles, "o-", color="purple")
            axes[8].set_xscale("log")
            axes[8].set_xlabel("Return Period (years)")
            axes[8].set_ylabel("Rainfall (mm/day)")
            axes[8].set_title("Extreme Rainfall Return Levels")
            axes[8].grid(True, which="both", linestyle="--")
        else:
            axes[8].text(
                0.5, 0.5, "Insufficient data\nfor GEV", ha="center", va="center"
            )
            axes[8].set_title("Extreme Rainfall Return Levels (not available)")

        plt.tight_layout()
        pdf.savefig(fig)
        plt.close(fig)

        # ----- Page 2: Trend Analysis Table -----
        fig, ax = plt.subplots(figsize=(10, 4))
        ax.axis("off")
        table_data = []
        for var, (slope, p, ci_low, ci_high) in trend_results.items():
            table_data.append(
                [var, f"{slope:.3f}", f"{p:.4f}", f"[{ci_low:.1f}, {ci_high:.1f}]"]
            )
        col_labels = ["Variable", "Sen's slope (per year)", "p-value", "95% CI"]
        table = ax.table(
            cellText=table_data, colLabels=col_labels, loc="center", cellLoc="center"
        )
        table.auto_set_font_size(False)
        table.set_fontsize(10)
        table.scale(1.2, 1.5)
        ax.set_title(
            "Mann-Kendall Trend Analysis (1990-2023)",
            fontsize=14,
            weight="bold",
            pad=20,
        )
        pdf.savefig(fig)
        plt.close(fig)

        # ----- Page 3: Extreme Rainfall Results -----
        fig, ax = plt.subplots(figsize=(8, 2))
        ax.axis("off")
        ext_data = [
            [
                f"50-year return level: {extreme_results['rp50']:.1f} mm/day",
                f"100-year return level: {extreme_results['rp100']:.1f} mm/day",
            ]
        ]
        table = ax.table(cellText=ext_data, loc="center", cellLoc="center")
        table.auto_set_font_size(False)
        table.set_fontsize(12)
        table.scale(1.5, 2)
        ax.set_title(
            "Extreme Rainfall (GEV Analysis)", fontsize=14, weight="bold", pad=20
        )
        pdf.savefig(fig)
        plt.close(fig)

        # ----- Page 4: Future Projections Table -----
        fig, ax = plt.subplots(figsize=(12, 4))
        ax.axis("off")
        table_data = future_table.values.tolist()
        col_labels = future_table.columns.tolist()
        table = ax.table(
            cellText=table_data, colLabels=col_labels, loc="center", cellLoc="center"
        )
        table.auto_set_font_size(False)
        table.set_fontsize(9)
        table.scale(1.2, 1.5)
        ax.set_title(
            "Future Climate Projections (Delta Method: +2°C, +20% rain)",
            fontsize=14,
            weight="bold",
            pad=20,
        )
        pdf.savefig(fig)
        plt.close(fig)

        # ----- Page 5: Yemen Impact Summary -----
        recent_decade = annual_hist[annual_hist["Year"] >= 2014]
        past_decade = annual_hist[annual_hist["Year"] < 2000]
        if len(recent_decade) > 0 and len(past_decade) > 0:
            summary_text = (
                f"YEMEN CLIMATE IMPACT SUMMARY (based on synthetic data)\n\n"
                f"• Groundwater recharge decline: {recent_decade['Groundwater_Recharge'].mean():.1f} mm/yr vs {past_decade['Groundwater_Recharge'].mean():.1f} mm/yr\n"
                f"• Flood days increase: {recent_decade['High_Runoff_Day'].mean():.1f} days/yr vs {past_decade['High_Runoff_Day'].mean():.1f} days/yr\n"
                f"• Heat stress danger days: {recent_decade['HeatStress_Danger'].mean():.1f} days/yr (outdoor labor hazardous)\n\n"
                f"RECOMMENDATION: Immediate investment in managed aquifer recharge, flood early warning, and heat action plans."
            )
        else:
            summary_text = "Insufficient data for decadal comparison."
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.axis("off")
        ax.text(
            0.5,
            0.5,
            summary_text,
            ha="center",
            va="center",
            fontsize=12,
            wrap=True,
            transform=ax.transAxes,
            bbox=dict(boxstyle="round", facecolor="lightgray"),
        )
        ax.set_title(
            "Yemen-Specific Impact Summary", fontsize=14, weight="bold", pad=20
        )
        pdf.savefig(fig)
        plt.close(fig)

    print(f"📄 PDF report saved: {pdf_path}")


# ===============================
# 7. MAIN EXECUTION
# ===============================
def main():
    print("=" * 60)
    print("FULLY OFFLINE CLIMATE RISK ANALYSIS FOR YEMEN")
    print("(All outputs will be saved in the 'results' folder)")
    print("=" * 60)

    # ---- Historical data ----
    hist_df = generate_synthetic_historical()
    hist_df = process_enhanced(hist_df, source="historical")
    annual_hist = aggregate_annual(hist_df)
    monthly_clim = aggregate_monthly_climatology(hist_df)

    # ---- Future projections ----
    future_data = {}
    for scenario in SSP_SCENARIOS:
        for year in FUTURE_YEARS:
            key = f"{scenario}_{year}"
            fut_df = apply_delta_method(hist_df, temp_increase=2.0, rain_factor=1.2)
            fut_df = process_enhanced(fut_df, source="future")
            annual_fut = aggregate_annual(fut_df)
            future_data[key] = annual_fut

    # ---- Trend analysis ----
    trend_results = {}
    print("\n📈 TREND ANALYSIS (1990-2023)")
    for var in [
        "Temp_Mean",
        "Rainfall",
        "ET",
        "Groundwater_Recharge",
        "High_Runoff_Day",
    ]:
        slope, p, z = mann_kendall_test(annual_hist[var])
        if not np.isnan(slope):
            ci = bootstrap_confidence(annual_hist[var].values)
            ci_low, ci_high = ci.low, ci.high
            trend_results[var] = (slope, p, ci_low, ci_high)
            print(
                f"{var:25s}: slope = {slope:.3f} per year, p = {p:.4f}, 95% CI [{ci_low:.1f}, {ci_high:.1f}]"
            )
        else:
            trend_results[var] = (np.nan, np.nan, np.nan, np.nan)
            print(f"{var:25s}: insufficient data")

    # ---- Extreme rainfall ----
    annual_max_rain = hist_df.groupby("Year")["Rainfall"].max()
    rp50, rp100, gev_params = extreme_value_analysis(annual_max_rain)
    extreme_results = {"rp50": rp50, "rp100": rp100, "params": gev_params}
    if not np.isnan(rp50):
        print(
            f"\n🌧️ EXTREME RAINFALL (historical): 50-year event = {rp50:.1f} mm/day, 100-year = {rp100:.1f} mm/day"
        )
    else:
        print("\n🌧️ EXTREME RAINFALL: insufficient data for GEV fitting")

    # ---- Future table for PDF ----
    future_table_rows = []
    for scenario in SSP_SCENARIOS:
        for year in FUTURE_YEARS:
            key = f"{scenario}_{year}"
            df_fut_ann = future_data[key]
            avg_temp = df_fut_ann["Temp_Mean"].mean()
            total_rain = df_fut_ann["Rainfall"].mean()
            total_et = df_fut_ann["ET"].mean()
            total_recharge = df_fut_ann["Groundwater_Recharge"].mean()
            flood_days = df_fut_ann["High_Runoff_Day"].mean()
            future_table_rows.append(
                [
                    scenario,
                    year,
                    f"{avg_temp:.1f}",
                    f"{total_rain:.0f}",
                    f"{total_et:.0f}",
                    f"{total_recharge:.1f}",
                    f"{flood_days:.1f}",
                ]
            )
    future_table = pd.DataFrame(
        future_table_rows,
        columns=[
            "Scenario",
            "Year",
            "Temp(°C)",
            "Rain(mm)",
            "ET(mm)",
            "Recharge(mm)",
            "FloodDays",
        ],
    )

    # ---- Generate PDF report ----
    pdf_path = os.path.join(OUTPUT_DIR, "climate_report.pdf")
    create_pdf_report(
        pdf_path,
        hist_df,
        annual_hist,
        monthly_clim,
        future_data,
        trend_results,
        extreme_results,
        future_table,
    )

    # ---- Save CSV files ----
    hist_df.to_csv(
        os.path.join(OUTPUT_DIR, "yemen_historical_processed.csv"), index=False
    )
    annual_hist.to_csv(
        os.path.join(OUTPUT_DIR, "yemen_annual_summary.csv"), index=False
    )
    print(f"\n✅ Analysis complete. All files saved in '{OUTPUT_DIR}/'")
    print(f"   - PDF report: {pdf_path}")
    print("   - CSV files: yemen_historical_processed.csv, yemen_annual_summary.csv")


if __name__ == "__main__":
    main()
