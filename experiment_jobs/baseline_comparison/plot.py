"""Figures 3-5 and C.1-C.3: five-seed mean and min-max range at exact event times."""
from collections import defaultdict
from pathlib import Path
import sys

import matplotlib as mpl
mpl.use("Agg")
from matplotlib import pyplot as plt, ticker
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import data
from scorr import MAIN, analysis_args, figure_font, key, new_output, rows, run_folder, write
from scorr.report import baseline_points, CASES

COLORS = {"SCORR": "#0F4D92", "AT-ILS": "#CA3039"}
GREEN = "#DCEFD7"
STYLES = {
    "DC": ("#42949E", "s", "full", 3.1), "DCR": ("#42949E", "s", "none", 4.3),
    "BC": ("#9A4D8E", "o", "full", 3.1), "BCR": ("#9A4D8E", "o", "none", 4.3),
    "EI_s1": ("#CC79A7", "X", "full", 3.6), "Domirank": ("#A58A28", "H", "full", 3.8),
    "CollectiveInfluenceL1": ("#C4822D", "^", "full", 3.3),
    "CollectiveInfluenceL2": ("#C4822D", "^", "none", 4.4),
    "CollectiveInfluenceL3": ("#C4822D", "^", "left", 5.2),
    "CoreHD": ("#355D46", "h", "full", 3.7),
    "MS": ("#767676", ">", "full", 3.4), "MSR": ("#767676", ">", "none", 4.5),
    "GND": ("#A64D22", "v", "full", 3.3), "GNDR": ("#A64D22", "v", "none", 4.5),
    "EGND": ("#A64D22", "*", "full", 5.0), "FINDER": ("#272727", "P", "full", 3.8),
    "CritRL_MIX": ("#5D65A5", "d", "full", 4.0),
    "GDM": ("#548A59", "D", "full", 3.1), "GDMR": ("#548A59", "D", "none", 4.3),
    "CoreGDM": ("#548A59", "p", "none", 4.6),
}
LABEL = {"EI_s1": r"EI $\sigma_1$", "Domirank": "DomiRank", "CritRL_MIX": "CritRL-MIX",
         **{f"CollectiveInfluenceL{i}": rf"CI $\ell={i}$" for i in (1, 2, 3)}}


def style():
    family = figure_font()
    mpl.rcParams.update({
        "font.family": family, "font.size": 7, "mathtext.fontset": "custom",
        "mathtext.rm": family, "mathtext.it": family+":italic", "mathtext.bf": family+":bold",
        "mathtext.cal": family+":italic", "axes.linewidth": .5, "axes.spines.top": False,
        "axes.spines.right": False, "xtick.major.size": 2, "ytick.major.size": 2,
        "xtick.major.width": .45, "ytick.major.width": .45, "legend.frameon": False,
        "pdf.fonttype": 42, "path.simplify": False, "axes.unicode_minus": False,
    })


def trajectories(source=None):
    folder = run_folder(MAIN, source)
    meta = rows(folder/"results.csv")
    expected = {(k, m, seed) for k in CASES for m in COLORS for seed in range(5)}
    if (len(meta) != len(expected) or {(key(r), r["method"], int(r["seed"])) for r in meta} != expected
            or any(float(r["seconds"]) != 600 for r in meta)):
        raise ValueError("Figures 3-5 and C.1-C.3 require all 144 cases, both methods, seeds 0-4 and 600 s")
    events = defaultdict(list)
    for r in rows(folder/"curves.csv.gz"):
        assert float(r["seconds"]) == 600
        events[key(r), r["method"], int(r["seed"])].append((float(r["time_s"]), int(r["LCC"])))
    assert len(events) == len(meta) == 1440
    for r in meta:
        trace = events[key(r), r["method"], int(r["seed"])]
        assert trace[-1] == (float(r["time_to_best_s"]), int(r["LCC"]))
        assert 0 <= trace[0][0] <= trace[-1][0] <= 600 and float(r["seconds"]) == 600
        assert all(x <= t and y > z for (x,y),(t,z) in zip(trace, trace[1:]))
    return events


def aligned(events, k, method):
    traces = [np.asarray(events[k, method, s]).T for s in range(5)]
    # Before all five first solutions exist, a five-seed mean is undefined.
    t0 = max(t[0] for t, _ in traces)
    grid = np.unique(np.concatenate([t[t >= t0] for t, _ in traces] + [[600.]]))
    values = np.stack([v[np.searchsorted(t, grid, side="right")-1] for t, v in traces]).astype(np.int64)
    assert values.shape == (5, len(grid)) and np.all(np.diff(values) <= 0)
    # The first hit of the 600 s mean is exact in integer LCC sums.
    totals = values.sum(axis=0)
    first = np.flatnonzero(totals == totals[-1])[0]
    assert grid[first] == max(t[-1] for t, _ in traces)
    return grid, values, grid[first]


def axes_style(ax, times, values):
    positive = [t for t in times if t > 0]
    upper = max(positive) * 1.35
    threshold = 10.**np.clip(np.floor(np.log10(min(positive))), -4, 0)
    ax.set_xscale("symlog", linthresh=threshold, linscale=.6)
    ax.set_xlim(0, upper)
    scale = ax.xaxis.get_transform()
    ticks = [0., 600.]
    for power in range(4, -5, -1):
        x = 10.**power
        if threshold <= x <= upper/1.1:
            distances = abs(scale.transform(np.array(ticks))-scale.transform([x])[0])
            if min(distances) >= .19 * scale.transform([upper])[0]:
                ticks.append(x)
    ax.set_xticks(sorted(ticks))
    ax.xaxis.set_major_formatter(ticker.FuncFormatter(
        lambda x, _: f"{x:g}" if x in (0,600) or .1 <= x <= 100 else rf"$10^{{{int(round(np.log10(x)))}}}$"))
    ax.xaxis.set_minor_locator(ticker.NullLocator())
    low, high = min(values), max(values)
    if low > 0 and high/low > 18:
        margin = 10**max(.06, .07*np.log10(high/low))
        ax.set_yscale("log")
        ax.set_ylim(low/margin, high*margin)
        ax.yaxis.set_major_locator(ticker.LogLocator(base=10, numticks=4))
        ax.yaxis.set_minor_locator(ticker.NullLocator())
    else:
        margin = max(.09*(high-low), .012*high, .000001)
        ax.set_ylim(max(0, low-margin), high+margin)
        ax.yaxis.set_major_locator(ticker.MaxNLocator(nbins=3, min_n_ticks=2))
        ax.yaxis.set_major_formatter(ticker.FormatStrFormatter("%.3g"))
    if upper > 600*1.35:
        ax.axvline(600, color=".55", ls=(0,(2,2)), lw=.45, zorder=.8)
    ax.tick_params(pad=2)


def marker(m, scale):
    color, symbol, fill, size = STYLES[m]
    return Line2D([], [], ls="none", marker=symbol, ms=scale*size, color=color,
                  mew=.52, fillstyle=fill, markerfacecoloralt="white", label=LABEL.get(m,m))


def draw():
    args = analysis_args(__doc__)
    style()
    events, points, summary = trajectories(args.input), defaultdict(list), []
    out = new_output(MAIN, "figures", args.output)
    for r in baseline_points(args.input):
        if r["status"] == "plotted":
            points[key(r)].append((r["method"], float(r["time_s"]), int(r["LCC"])))
    for ratio, first in (("0.10",3), ("0.05",11)):
        for i,cost in enumerate(data.COSTS):
            fig, axes = plt.subplots(6, 4, figsize=(190/25.4,235/25.4))
            fig.subplots_adjust(left=.093, right=.984, bottom=.065, top=.935, wspace=.292, hspace=.635)
            names = {m for net in data.NETWORKS for m,_,_ in points[cost,ratio,net]}
            assert names <= STYLES.keys()
            handles = [(Patch(fc=color, alpha=.19), Line2D([],[],lw=1.05,color=color)) for color in COLORS.values()]
            handles.extend(marker(m,1) for m in STYLES if m in names)
            handles.append(Patch(fc=GREEN,ec="#79AE7B",lw=.35,alpha=.75))
            labels = [*COLORS, *(LABEL.get(m,m) for m in STYLES if m in names), "Faster & better"]
            fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(.52,.997 if i==0 else .983),
                       ncol=8 if i==0 else 7, fontsize=7.9, borderaxespad=0, borderpad=0,
                       handlelength=1.9, handletextpad=.38, columnspacing=1.0, labelspacing=.26)
            for j,(net,ax) in enumerate(zip(data.NETWORKS,axes.flat,strict=True)):
                k = cost, ratio, net
                n = int(data.INDEX[net,cost]["N"])
                xs, ys = [600.], []
                record = dict(network=net,cost=cost,budget_ratio=ratio)
                for m,color in COLORS.items():
                    x,values,tbest = aligned(events,k,m)
                    y = values.mean(axis=0)/n
                    lower, upper = values.min(axis=0)/n, values.max(axis=0)/n
                    xs.append(x[0])
                    ys.extend([lower.min(), upper.max()])
                    ax.fill_between(x,lower,upper,step="post",color=color,alpha=.21,lw=0,zorder=1)
                    ax.step(x,y,where="post",lw=1.05,color=color,zorder=2.2 if m=="SCORR" else 2)
                    record[m+"_10s"] = y[x.searchsorted(10, side="right")-1] if x[0] <= 10 else ""
                    record[m+"_600s"], record[m+"_sd"], record[m+"_tbest"] = y[-1], values[:,-1].std(ddof=1)/n, tbest
                    record[m+"_600s_min"], record[m+"_600s_max"] = lower[-1], upper[-1]
                t, f = record["SCORR_tbest"], record["SCORR_600s"]
                xs.extend(dt for _,dt,_ in points[k])
                ys.extend(val/n for _,_,val in points[k])
                axes_style(ax,xs,ys)
                y0 = ax.get_ylim()[0]
                ax.add_patch(Rectangle((0,y0),t,f-y0,fc=GREEN,ec="#6A9F6B",lw=.45,
                                       ls=(0,(2,1)),alpha=.67,zorder=.55))
                ax.plot(t,f,"o",ms=2.7,mew=.4,color=COLORS["SCORR"],zorder=4)
                best_sum = sum(events[k,"SCORR",s][-1][1] for s in range(5))
                winners = []
                for m,dt,val in sorted(points[k],key=lambda z:-STYLES[z[0]][3]):
                    symbol = marker(m,.77)
                    symbol.set_data([dt],[val/n])
                    symbol.set_zorder(3)
                    ax.add_line(symbol)
                    if dt < t and 5*val < best_sum:
                        winners.append(m)
                record["faster_and_better"] = " ".join(winners)
                summary.append(record)
                title = net.replace("transport_multiplex", "transport_\nmultiplex")
                ax.set_title(f"({chr(97+j)}) {title}",loc="left",fontsize=7,pad=5,linespacing=.97)
            fig.text(.044,.485,"$f$",rotation=90,ha="center",va="center",fontsize=9)
            fig.text(.53,.025,"Time (s)",ha="center",va="bottom",fontsize=9)
            fig.savefig(out/f"figure_{first+i}.pdf",metadata={"CreationDate":None})
            plt.close(fig)
    write(out/"time_summary.csv",summary)
    print(out)


if __name__ == "__main__":
    draw()
