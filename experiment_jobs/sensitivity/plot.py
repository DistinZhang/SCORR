"""Figure E.1: six cost/budget groups, one seed, 24 networks per point."""
from pathlib import Path
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scorr import SENS, analysis_args, figure_font, new_output, write
from scorr.report import sensitivity_points, sensitivity_records


def style():
    family = figure_font()
    plt.rcParams.update({
        "font.family": "serif", "font.serif": [family], "font.size": 8,
        "mathtext.fontset": "custom", "mathtext.rm": family, "mathtext.it": family+":italic",
        "mathtext.bf": family+":bold", "mathtext.cal": family+":italic",
        "axes.titlesize": 8, "axes.labelsize": 8, "legend.fontsize": 8,
        "xtick.labelsize": 8, "ytick.labelsize": 8, "axes.linewidth": .5,
        "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42,
    })


def draw():
    args = analysis_args(__doc__)
    points = sensitivity_points(sensitivity_records(args.input))
    out = new_output(SENS, "figures", args.output)
    write(out/"plot_data.csv", points)
    style()
    fig, axes = plt.subplots(1,3,figsize=(190/25.4,84/25.4), sharey=True)
    fig.subplots_adjust(left=.072, right=.992, bottom=.16, top=.83, wspace=.08)
    lo, hi = 5.7, 15.3
    if args.input:
        lo = min(lo, min(p["Q"] for p in points)-.3)
        hi = max(hi, max(p["Q"] for p in points)+.3)
    for ax,letter,axis,label in zip(axes,"abc",("beta","gamma","alpha_max"),
                             (r"$\beta$",r"$\gamma$",r"$\alpha_{\max}$")):
        for i,group in enumerate(("U05","U10","R05","R10","D05","D10")):
            xy = sorted((p["parameter_value"],p["Q"]) for p in points
                        if p["axis"] == axis and p["group"] == group)
            x,y = zip(*xy)
            color = ("#0F4D92","#C4822D","#548A59")[i//2]
            model = ("Unit cost","Random cost","Degree-prop. cost")[i//2]
            assert all(lo < value < hi for value in y)
            ax.plot(x,y,"s--" if i%2 else "o-",color=color,
                    label=f"{model}, {int(group[1:])}%",ms=4,lw=1,mew=.7,
                    mfc="white" if i%2 else color)
        ax.set_title(rf"$\mathbf{{({letter})}}$",pad=3)
        margin = .09*(x[-1]-x[0])
        ax.set_xlim(x[0]-margin,x[-1]+margin)
        ax.set_xticks(x,[f"{v:.0%}" if axis=="alpha_max" else f"{v:g}" for v in x])
        ax.set_xlabel(label)
        ax.set_ylim(lo,hi)
        ax.set_yticks([v for v in range(0, 25, 2) if lo <= v <= hi])
        ax.grid(axis="y", color="#D8DCE0", linewidth=.45, linestyle=":")
        ax.set_axisbelow(True)
        ax.tick_params(direction="out", length=2.4, width=.5)
    axes[0].set_ylabel(r"$\hat f$",labelpad=3)
    fig.legend(*axes[0].get_legend_handles_labels(),loc="upper center",ncol=6,
               bbox_to_anchor=(.5,.995),frameon=False,handlelength=1.8,
               columnspacing=.75,handletextpad=.4,borderaxespad=0.)
    fig.savefig(out/"figure_16.pdf",metadata={"CreationDate":None})
    print(out)


if __name__ == "__main__":
    draw()
