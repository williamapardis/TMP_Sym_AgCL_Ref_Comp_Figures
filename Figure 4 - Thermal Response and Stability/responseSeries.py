import json
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

with open("all_window_pulse_metrics.json", "r", encoding="utf-8") as f:
  data = json.load(f)

# --- MANUAL CONFIGURATION ---
# 1. Window visibility toggles
SHOW_WIN_2 = False  # Set to False to hide Win 2 / 19hr
SHOW_WIN_3 = False  # Set to False to hide Win 3 / 28hr

# 2. Y-Axis limits: Set Y_LIM to a (ymin, ymax) tuple to override per-target limits, or None to use Y_LIM_PER_TARGET.
Y_LIM = None

Y_LIM_PER_TARGET = {
    1.0: (0.0, 6.0),
    5.0: (9.0, 15.0),
    10.0: (19.0, 25.0),
}

# Optional: Manual y-axis tick spacing (e.g., 1.0). Set to None for auto.
Y_TICK_STEP = None

# 3. Reference slope triangle settings
SHOW_SLOPE_TRIANGLES = True
TRIANGLE_X_RANGE = (
    26.0,
    34.0,
)  # Horizontal span (x_start, x_end) in °C for the triangle base
TRIANGLE_Y_ANCHOR = {
    1.0: 5.0,  # Top-left starting y-level (mV) so negative slope drops downward cleanly
    5.0: 14.0,
    10.0: 24.0,
}
# ----------------------------

targets = [1.0, 5.0, 10.0]
ref_slopes = {
    1.0: -0.0323,
    5.0: -0.1615,
    10.0: -0.323,
}

# Filter active windows and center x-offsets dynamically based on visibility
windows = ["1"]
if SHOW_WIN_2:
  windows.append("2")
if SHOW_WIN_3:
  windows.append("3")

offset_step = 0.25 if len(windows) >= 3 else 0.15
center_idx = (len(windows) - 1) / 2.0
offsets = {w: (i - center_idx) * offset_step for i, w in enumerate(windows)}

window_labels = {"1": "0hr", "2": "19hr", "3": "28hr"}
colors = {"1": "#1f77b4", "2": "#ff7f0e", "3": "#2ca02c"}
markers = {"1": "o", "2": "s", "3": "^"}

plt.style.use("seaborn-v0_8-whitegrid")
fig, axes = plt.subplots(
    1, 3, figsize=(13.5, 5.3), dpi=120, constrained_layout=True
)

for ax, target in zip(axes, targets):
  for w in windows:
    rows = [
        r
        for r in data[w]["condition_summaries"]
        if r["delta_temp_target_c"] == target
    ]
    rows.sort(key=lambda r: r["ambient_temp_setpoint_c"])

    x = np.array([r["ambient_temp_setpoint_c"] for r in rows])
    y = np.array([r["delta_e_mean_mv"] for r in rows])
    yerr = np.array([r["delta_e_std_mv"] for r in rows])

    slope, intercept, r_value, _, _ = stats.linregress(x, y)
    r2 = r_value**2

    sign = "+" if intercept >= 0 else "-"
    eq_label = (
        f"{window_labels[w]}: y = {slope:.4f}x {sign} {abs(intercept):.3f}"
        f" ($R^2$={r2:.3f})"
    )

    # Error bars at data points (±1 SD)
    ax.errorbar(
        x + offsets[w],
        y,
        yerr=yerr,
        fmt=markers[w],
        color=colors[w],
        markersize=6.5,
        capsize=4,
        capthick=1.2,
        elinewidth=1.2,
        alpha=0.95,
        zorder=4,
    )

    # Linear fit line + interpolated ±1 SD error band
    x_line = np.linspace(x.min(), x.max(), 100)
    y_line = slope * x_line + intercept
    sd_band = np.interp(x_line, x, yerr)

    ax.fill_between(
        x_line,
        y_line - sd_band,
        y_line + sd_band,
        color=colors[w],
        alpha=0.14,
        linewidth=0,
        zorder=1,
    )

    ax.plot(
        x_line,
        y_line,
        linestyle="--",
        linewidth=1.6,
        color=colors[w],
        label=eq_label,
        zorder=3,
    )

  # Apply manual y-axis settings before drawing triangles
  if Y_LIM is not None:
    ax.set_ylim(Y_LIM)
  elif target in Y_LIM_PER_TARGET:
    ax.set_ylim(Y_LIM_PER_TARGET[target])

  if Y_TICK_STEP is not None:
    ymin, ymax = ax.get_ylim()
    ax.set_yticks(np.arange(ymin, ymax + Y_TICK_STEP * 0.5, Y_TICK_STEP))

  # Draw reference slope triangle (top-left -> top-right -> bottom-right -> top-left)
  if SHOW_SLOPE_TRIANGLES and target in ref_slopes:
    m_ref = ref_slopes[target]
    x0, x1 = TRIANGLE_X_RANGE
    y0 = TRIANGLE_Y_ANCHOR[target]
    y1 = y0 + m_ref * (x1 - x0)

    tri_x = [x0, x1, x1, x0]
    tri_y = [y0, y0, y1, y0]

    ax.plot(
        tri_x,
        tri_y,
        color="#333333",
        linewidth=1.3,
        linestyle="-",
        zorder=5,
    )
    ax.fill(tri_x, tri_y, color="#333333", alpha=0.07, zorder=2)

    ymin, ymax = ax.get_ylim()
    label_offset = (ymax - ymin) * 0.025
    text_y = y0 + label_offset if m_ref < 0 else y0 - label_offset
    v_align = "bottom" if m_ref < 0 else "top"

    slope_str = f"{m_ref:g}"
    ax.text(
        (x0 + x1) / 2,
        text_y,
        f"Ref. slope: {slope_str} mV/$^\\circ\\mathrm{{C}}$",
        ha="center",
        va=v_align,
        fontsize=8.5,
        fontweight="bold",
        color="#333333",
        bbox=dict(
            boxstyle="round,pad=0.2",
            facecolor="white",
            edgecolor="none",
            alpha=0.75,
        ),
        zorder=6,
    )

  ax.set_title(
      f"$\\Delta T_{{target}} = {int(target)}\\ ^\\circ\\mathrm{{C}}$",
      fontsize=12,
      fontweight="bold",
      pad=8,
  )
  ax.set_xlabel(
      "Ambient Temp ($^\\circ\\mathrm{C}$)", fontsize=10, fontweight="bold"
  )
  ax.set_xticks([15, 25, 35])
  ax.set_xlim(12, 38)
  ax.tick_params(labelsize=9.5)
  ax.grid(True, linestyle=":", alpha=0.6)

  # Legend placed inside the bottom-left corner of each subplot
  ax.legend(
      loc="lower left",
      ncol=1,
      fontsize=8.0,
      frameon=True,
      facecolor="white",
      framealpha=0.9,
      edgecolor="lightgray",
  )

axes[0].set_ylabel(
    "Mean $\\Delta E$ (mV) $\\pm$ SD", fontsize=10.5, fontweight="bold"
)

fig.suptitle(
    "Mean $\\Delta E$ vs. Ambient Temperature Setpoint Across Windows (Shaded"
    " Band = $\\pm 1$ SD)",
    fontsize=13,
    fontweight="bold",
)

plt.savefig("delta_e_with_error_bands.png", dpi=300, bbox_inches="tight")
plt.show()