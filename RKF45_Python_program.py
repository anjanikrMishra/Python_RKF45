"""
This program works. Also with side by side graph
RKF45 program with three census data points (1991, 2001, 2011).
Optimized for large datasets (300+ rows) in Python IDLE.
Saves full CSV results and draws 1 or 2 selected line diagrams side-by-side in one frame.
"""

import os
import math
import pandas as pd
import matplotlib.pyplot as plt


def load_population_data(base_filename="rkf45pro.xlsx"):
    """Reads P1991, P2001, P2011 data from rkf45pro."""
    if not os.path.exists(base_filename):
        raise FileNotFoundError(f"Could not find '{base_filename}'.")

    if base_filename.endswith((".xlsx", ".xls")):
        df = pd.read_excel(base_filename)
    else:
        df = pd.read_csv(base_filename, sep=None, engine="python")

    df.columns = [str(c).strip().upper() for c in df.columns]
    required = ["P1991", "P2001", "P2011"]
    for col in required:
        if col not in df.columns:
            raise ValueError(f"Missing required column '{col}'. Found: {list(df.columns)}")
            
    return df


def estimate_logistic_parameters(P0, P1, P2, dt=10.0):
    """Computes carrying capacity (K) and intrinsic growth rate (r)."""
    denom = (P1 ** 2) - (P0 * P2)
    if denom <= 0:
        raise ValueError("Data does not follow a bounded S-shaped logistic curve (P1^2 <= P0*P2).")

    K = ((P1 ** 2) * (P0 + P2) - 2 * P0 * P1 * P2) / denom
    if K <= max(P0, P1, P2):
        raise ValueError("Estimated carrying capacity K is not greater than observed populations.")

    ratio = (P1 * (K - P0)) / (P0 * (K - P1))
    r = math.log(ratio) / dt
    return r, K


def rkf45_integrate(f, t_span, y0, h_init=0.5, tol=1e-6, h_min=1e-6, h_max=2.0):
    """Complete Runge-Kutta-Fehlberg (RKF45) adaptive ODE solver from scratch."""
    a2, a3, a4, a5, a6 = 1/4, 3/8, 12/13, 1.0, 1/2

    b21 = 1/4
    b31, b32 = 3/32, 9/32
    b41, b42, b43 = 1932/2197, -7200/2197, 7296/2197
    b51, b52, b53, b54 = 439/216, -8.0, 3680/513, -845/4104
    b61, b62, b63, b64, b65 = -8/27, 2.0, -3544/2565, 1859/4104, -11/40

    c1, c3, c4, c5 = 25/216, 1408/2565, 2197/4104, -1/5
    e1, e3, e4, e5, e6 = 1/360, -128/4275, -2197/75240, 1/50, 2/55

    t, t_end = float(t_span[0]), float(t_span[1])
    y = float(y0)
    h = float(h_init)

    t_values = [t]
    y_values = [y]
    errors = [0.0]

    while t < t_end:
        if t + h > t_end:
            h = t_end - t

        k1 = h * f(t, y)
        k2 = h * f(t + a2 * h, y + b21 * k1)
        k3 = h * f(t + a3 * h, y + b31 * k1 + b32 * k2)
        k4 = h * f(t + a4 * h, y + b41 * k1 + b42 * k2 + b43 * k3)
        k5 = h * f(t + a5 * h, y + b51 * k1 + b52 * k2 + b53 * k3 + b54 * k4)
        k6 = h * f(t + a6 * h, y + b61 * k1 + b62 * k2 + b63 * k3 + b64 * k4 + b65 * k5)

        err = abs(e1 * k1 + e3 * k3 + e4 * k4 + e5 * k5 + e6 * k6)

        if err <= tol or h <= h_min:
            y = y + (c1 * k1 + c3 * k3 + c4 * k4 + c5 * k5)
            t = t + h
            t_values.append(t)
            y_values.append(y)
            errors.append(err)

        if err == 0:
            s = 2.0
        else:
            s = 0.84 * ((tol * h) / err) ** 0.25

        h = max(h_min, min(h_max, s * h))

    return t_values, y_values, errors


def interpolate_at_year(target_year, t_vals, y_vals):
    """Linearly interpolates population at an exact target year."""
    for i in range(len(t_vals) - 1):
        if t_vals[i] <= target_year <= t_vals[i + 1]:
            if t_vals[i + 1] == t_vals[i]:
                return y_vals[i]
            weight = (target_year - t_vals[i]) / (t_vals[i + 1] - t_vals[i])
            return y_vals[i] + weight * (y_vals[i + 1] - y_vals[i])
    return y_vals[-1]


def plot_side_by_side_diagrams(selected_records, output_dir):
    """Draws 1 panel or 2 side-by-side panels in a single figure frame."""
    plt.close("all")
    n_plots = len(selected_records)

    fig, axes = plt.subplots(1, n_plots, figsize=(6.5 * n_plots, 5.5), squeeze=False)
    obs_years = [1991, 2001, 2011]
    names_list = []

    for idx, record in enumerate(selected_records):
        ax = axes[0, idx]
        name = record["display_name"]
        names_list.append(name)
        proj_years = record["proj_years"]
        proj_pops = record["proj_pops"]
        obs_pops = record["obs_pops"]

        ax.plot(
            proj_years,
            proj_pops,
            marker="o",
            linestyle="-",
            linewidth=2,
            color="#1f77b4",
            label="Projected Population (RKF45)",
        )

        ax.plot(
            obs_years,
            obs_pops,
            marker="s",
            markersize=7,
            linestyle="--",
            linewidth=2,
            color="#d62728",
            label="Observed Census (1991–2011)",
        )

        for yr, val in zip(proj_years, proj_pops):
            ax.annotate(
                f"{val:,.0f}",
                (yr, val),
                textcoords="offset points",
                xytext=(0, 8),
                ha="center",
                fontsize=7.5,
                color="#1f77b4",
            )

        ax.set_title(name, fontsize=11, fontweight="bold")
        ax.set_xlabel("Year", fontsize=10)
        if idx == 0:
            ax.set_ylabel("Population", fontsize=10)
        ax.set_xticks(proj_years)
        ax.tick_params(axis="x", rotation=45)
        ax.grid(True, linestyle=":", alpha=0.7)
        ax.legend(fontsize=8.5, loc="upper left")

    joined_names = " and ".join(names_list)
    fig.suptitle(
        f"Fig:1: Observed and Projected Population : RKF45 algorithm, for {joined_names}",
        fontsize=12,
        fontweight="bold",
        y=0.97,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.92])

    safe_names = "_and_".join(
        "".join(c if c.isalnum() or c in (" ", "_", "-") else "_" for c in n).strip()
        for n in names_list
    )
    fig_filename = os.path.join(output_dir, f"Fig1_RKF45_{safe_names}.png")
    plt.savefig(fig_filename, dpi=300)
    print(f"\nSaved graph to: {fig_filename}")
    print("(Close the graph window in IDLE to continue...)")
    plt.show()


def main():
    input_path = r"C:\seepee\Bhopal_seminar\rkf45pro.xlsx"
    output_dir = os.path.dirname(input_path)

    print("Processing 306 rows from Excel...")
    df = load_population_data(input_path)
    projection_years = [1991, 1996, 2001, 2006, 2011, 2016, 2021, 2026, 2031, 2036, 2041]
    results = []
    plot_data_store = {}

    for idx, row in df.iterrows():
        label = str(row.get("NAME", row.get("STATE", row.get("REGION", f"Row_{idx + 1}")))).strip()
        P1991, P2001, P2011 = float(row["P1991"]), float(row["P2001"]), float(row["P2011"])

        try:
            r, K = estimate_logistic_parameters(P1991, P2001, P2011, dt=10.0)
            logistic_ode = lambda t, P: r * P * (1.0 - P / K)

            t_vals, y_vals, errs = rkf45_integrate(
                f=logistic_ode,
                t_span=(1991, 2041),
                y0=P1991,
                h_init=1.0,
                tol=1e-6,
            )

            proj_pops = [round(interpolate_at_year(yr, t_vals, y_vals), 2) for yr in projection_years]

            row_out = {
                "Unit": label,
                "Growth_Rate_r": round(r, 6),
                "Carrying_Capacity_K": round(K, 2),
                "Max_Local_Error": f"{max(errs):.2e}",
            }
            for yr, val in zip(projection_years, proj_pops):
                row_out[f"Est_P{yr}"] = val

            results.append(row_out)

            plot_data_store[label.lower()] = {
                "display_name": label,
                "obs_pops": [P1991, P2001, P2011],
                "proj_years": projection_years,
                "proj_pops": proj_pops,
            }

        except ValueError as e:
            results.append({"Unit": label, "Error": str(e)})

    out_df = pd.DataFrame(results)
    output_csv = os.path.join(output_dir, "rkf45_logistic_projections.csv")
    out_df.to_csv(output_csv, index=False)

    print(f"Done! Processed {len(df)} rows ({len(plot_data_store)} valid logistic curves).")
    print(f"Full results saved to: {output_csv}")

    # --- SIDE-BY-SIDE LINE DIAGRAM FOR IDLE ---
    if plot_data_store:
        while True:
            choice = input('\nDo you like to draw line diagram for selected "name(s)"? (Yes/No): ').strip().lower()
            if choice in ("yes", "y"):
                raw_input = input('Enter 1 or 2 "names" separated by a comma (e.g., Nagda, Dhar): ').strip()
                queries = [q.strip() for q in raw_input.split(",") if q.strip()][:2]

                if not queries:
                    print("No name entered.")
                    continue

                selected_records = []
                for q in queries:
                    key = q.lower()
                    if key in plot_data_store:
                        selected_records.append(plot_data_store[key])
                    else:
                        matches = [v["display_name"] for k, v in plot_data_store.items() if key in k]
                        if len(matches) == 1:
                            rec = plot_data_store[matches[0].lower()]
                            print(f"Matched '{q}' -> {rec['display_name']}")
                            selected_records.append(rec)
                        elif len(matches) > 1:
                            print(f"Multiple matches for '{q}' ({len(matches)}): {', '.join(matches[:10])}")
                        else:
                            print(f'No valid logistic model found for "{q}".')

                if selected_records:
                    plot_side_by_side_diagrams(selected_records, output_dir)

            elif choice in ("no", "n"):
                print("Finished.")
                break
            else:
                print("Please enter Yes or No.")


if __name__ == "__main__":
    main()
