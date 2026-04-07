import matplotlib.pyplot as plt
import numpy as np

from B_parameters import a, w, shape
from C_functions import unpack_solution


def plot_solutions(scenarios_opti, results, excluded_label=None):
    scenarios_plot = []
    i = 0
    for _, _, label, color in scenarios_opti:
        if label != excluded_label:
            scenarios_plot.append((label, results[i], color))
        i += 1

    i_a_avg = int(np.argmin(np.abs(a[:, 0] - np.mean(a[:, 0]))))
    i_w_avg = int(np.argmin(np.abs(w[0, :] - np.mean(w[0, :])))
)
    a_avg = float(a[i_a_avg, 0])
    w_avg = float(w[0, i_w_avg])

    fig, ((ax1, ax2), (ax3, ax4), (ax5, ax6), (ax7, ax8)) = plt.subplots(4, 2, figsize=(12, 18))

    for label, result, color in scenarios_plot:
        sol = unpack_solution(result)
        c_L = sol["c1_L"]
        c_H = sol["c1_H"]
        w_vals = w[i_a_avg, :]
        ax1.plot(w_vals, c_L[i_a_avg, :], marker="v", linestyle="-", linewidth=0.8, color=color, label=f"{label} $C_L$")
        ax1.plot(w_vals, c_H[i_a_avg, :], marker="^", linestyle="-", linewidth=0.8, color=color, label=f"{label} $C_H$")

    ax1.set_ylabel(r"consumption at $t=1$ $C_L$ and $C_H$")
    ax1.set_title(f"Fixed asset $a = {a_avg:.3g}$")
    ax1.legend(fontsize=7, ncol=2, loc="best")

    for label, result, color in scenarios_plot:
        sol = unpack_solution(result)
        c_L = sol["c1_L"]
        c_H = sol["c1_H"]
        a_vals = a[:, i_w_avg]
        ax2.plot(a_vals, c_L[:, i_w_avg], marker="v", linestyle="-", linewidth=0.8, color=color, label=f"{label} $C_L$")
        ax2.plot(a_vals, c_H[:, i_w_avg], marker="^", linestyle="-", linewidth=0.8, color=color, label=f"{label} $C_H$")

    ax2.set_ylabel(r"consumption at $t=1$ $C_L$ and $C_H$")
    ax2.set_title(f"Fixed skill $w = {w_avg:.3g}$")
    ax2.legend(fontsize=7, ncol=2, loc="best")

    for label, result, color in scenarios_plot:
        sol = unpack_solution(result)
        y_L = sol["y_L"]
        y_H = sol["y_H"]
        w_vals = w[i_a_avg, :]
        ax3.plot(w_vals, y_L[i_a_avg, :], marker="v", linestyle="-", linewidth=0.8, color=color, label=f"{label} $Y_L$")
        ax3.plot(w_vals, y_H[i_a_avg, :], marker="^", linestyle="-", linewidth=0.8, color=color, label=f"{label} $Y_H$")

    ax3.set_ylabel(r"output at $t=1$ $y_L$ and $y_H$")
    ax3.legend(fontsize=7, ncol=2, loc="best")

    for label, result, color in scenarios_plot:
        sol = unpack_solution(result)
        y_L = sol["y_L"]
        y_H = sol["y_H"]
        a_vals = a[:, i_w_avg]
        ax4.plot(a_vals, y_L[:, i_w_avg], marker="v", linestyle="-", linewidth=0.8, color=color, label=f"{label} $Y_L$")
        ax4.plot(a_vals, y_H[:, i_w_avg], marker="^", linestyle="-", linewidth=0.8, color=color, label=f"{label} $Y_H$")

    ax4.set_ylabel(r"output at $t=1$ $y_L$ and $y_H$")
    ax4.legend(fontsize=7, ncol=2, loc="best")

    for label, result, color in scenarios_plot:
        x_indiv = (result.x[2:]).reshape(shape)
        tax = x_indiv[0, :, :]
        w_vals = w[i_a_avg, :]
        ax5.plot(w_vals, tax[i_a_avg, :], marker="x", linestyle="-", linewidth=0.8, color=color, label=f"{label} tax")

    ax5.set_ylabel(r"tax at $t=0$")
    ax5.legend(fontsize=7, ncol=1, loc="best")

    for label, result, color in scenarios_plot:
        x_indiv = (result.x[2:]).reshape(shape)
        tax = x_indiv[0, :, :]
        a_vals = a[:, i_w_avg]
        ax6.plot(a_vals, tax[:, i_w_avg], marker="x", linestyle="-", linewidth=0.8, color=color, label=f"{label} tax")

    ax6.set_ylabel(r"tax at $t=0$")
    ax6.legend(fontsize=7, ncol=1, loc="best")

    for label, result, color in scenarios_plot:
        x_indiv = (result.x[2:]).reshape(shape)
        y_0 = x_indiv[1, :, :]
        w_vals = w[i_a_avg, :]
        ax7.plot(w_vals, y_0[i_a_avg, :], marker="x", linestyle="-", linewidth=0.8, color=color, label=f"{label} $y_0$")

    ax7.set_xlabel(r"skill $w$")
    ax7.set_ylabel(r"output at $t=0$ $y_0$")
    ax7.legend(fontsize=7, ncol=1, loc="best")

    for label, result, color in scenarios_plot:
        x_indiv = (result.x[2:]).reshape(shape)
        y_0 = x_indiv[1, :, :]
        a_vals = a[:, i_w_avg]
        ax8.plot(a_vals, y_0[:, i_w_avg], marker="x", linestyle="-", linewidth=0.8, color=color, label=f"{label} $y_0$")

    ax8.set_xlabel(r"asset $a$")
    ax8.set_ylabel(r"output at $t=0$ $y_0$")
    ax8.legend(fontsize=7, ncol=1, loc="best")

    plt.tight_layout()
    return fig