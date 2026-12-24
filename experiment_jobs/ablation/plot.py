"""Figure 6. Plot the five-seed mean and min-max range at shared iterations."""
from collections import defaultdict
from pathlib import Path
import sys

import matplotlib as mpl
mpl.use("Agg")
from matplotlib import pyplot as plt, ticker
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import data
from scorr import MAIN, ABL, analysis_args, figure_font, new_output, rows, run_folder, write

NETS = ("dblp-cite", "linux", "wordnet-words", "loc-gowalla")
METHODS = ("SCORR", "I", "A")
NAMES = ("SCORR", "w/o GI", "w/o MR")
COLORS = ("#104E96", "#CC3A37", "#00816F")
MARKERS = ("o", "^", "s")
WIDTHS = (1.22, 1.0, 1.02)


def load(run=None):
    it = defaultdict(list)
    ends = {}
    for source in (MAIN, ABL):
        folder = run_folder(source, run)
        if not (folder/"iterations.csv.gz").is_file():
            raise ValueError(f"Figure 6 needs iteration traces from {folder}")
        for r in rows(folder/"iterations.csv.gz"):
            k = r["network"], r["cost"], r["method"], int(r["seed"])
            assert float(r["seconds"]) == 600 and r["budget_ratio"] == "0.10"
            assert len(it[k]) == int(r["iteration"])
            it[k].append(int(r["LCC"]))
        for r in rows(folder/"results.csv"):
            k = r["network"], r["cost"], r["method"], int(r["seed"])
            if k in it and r["budget_ratio"] == "0.10":
                assert k not in ends and float(r["seconds"]) == 600
                assert len(it[k]) == int(r["completed_ticks"])+1
                assert it[k][0] == int(r["initial_best_LCC"])
                # Deadline improvements can precede completion of the current iteration.
                assert np.all(np.diff(it[k]) <= 0) and it[k][-1] >= int(r["LCC"])
                ends[k] = int(r["LCC"])
    if len(it) != 180 or len(ends) != 180:
        raise ValueError("Figure 6 requires all 180 traces from SCORR, I and A at the 10% budget")
    return it, ends


def panel(ax, letter, i):
    decades = 4 if letter in "abeij" else 3
    ax.set_xscale("symlog", base=10, linthresh=1, linscale=.67)
    major = [0]+[10**d for d in range(decades+1)]
    ax.set_xticks(major, labels=list(map(str,major)))
    minor = [m*10**d for d in range(decades) for m in range(2,10)]
    ax.xaxis.set_minor_locator(ticker.FixedLocator(minor))
    ax.xaxis.set_minor_formatter(ticker.NullFormatter())
    ax.set_xlim(0,10**decades)
    ax.set_yticks([.45,.60,.75,.90] if i==2 else [0,.25,.50,.75])
    ax.set_ylim((.44,.91) if i==2 else (0,.96))
    ax.yaxis.set_major_formatter(ticker.FormatStrFormatter("%g"))
    ax.tick_params(which="major", pad=2.1)
    ax.set_title(f"({letter})",loc="left",fontsize=8.1,pad=3.7)


def draw():
    args = analysis_args(__doc__)
    it, ends = load(args.input)
    out = new_output(ABL,"figures",args.output)
    family = figure_font()
    mpl.rcParams.update({
        "font.family":family,
        "font.size":8, "mathtext.fontset":"stix", "pdf.fonttype":42, "path.simplify":False,
        "axes.spines.top":False, "axes.spines.right":False, "axes.linewidth":.50,
        "axes.edgecolor":"#222222", "xtick.color":"#222222", "ytick.color":"#222222",
        "xtick.labelsize":7.05, "ytick.labelsize":7.05, "xtick.major.size":2.6,
        "xtick.minor.size":1.45, "xtick.minor.width":.33, "xtick.major.width":.46,
        "ytick.major.size":2.35, "ytick.major.width":.46,
    })
    fig, axes = plt.subplots(3,4,figsize=(183/25.4,119/25.4),dpi=150)
    fig.subplots_adjust(top=.889,bottom=.089,left=.094,right=.978,wspace=.345,hspace=.525)
    handles = [(Patch(fc=c,alpha=.19),Line2D([],[],lw=WIDTHS[k],color=c,marker=MARKERS[k],
                ms=3.5,mew=.75,mfc="white" if k else c)) for k,c in enumerate(COLORS)]
    fig.legend(handles,NAMES,ncol=3,frameon=False,loc="center",bbox_to_anchor=(.534,.973),
               handlelength=3.15,handletextpad=.55,columnspacing=3.2,fontsize=8.8)
    fig.text(.535,.022,"Iterations",fontsize=9.1,ha="center",va="center")
    summary = []
    for j,net in enumerate(NETS):
        p = axes[0,j].get_position()
        fig.text((p.x0+p.x1)/2,.939,net,fontsize=8.6,ha="center",va="center")
    for i,cost in enumerate(data.COSTS):
        pos = axes[i,0].get_position()
        center = (pos.y0+pos.y1)/2
        caption = ("Unit cost","Random cost","Degree-proportional cost")[i]
        fig.text(.014,center,caption,fontsize=8.2,rotation=90,ha="center",va="center")
        fig.text(.043,center,"$f$",fontsize=10.3,rotation=90,ha="center",va="center")
        for j,net in enumerate(NETS):
            ax = axes[i,j]
            panel(ax,chr(97+4*i+j),i)
            n = int(data.INDEX[net,cost]["N"])
            if args.input:
                series = [(net, cost, m, s) for m in METHODS for s in range(5)]
                lo, hi = ax.get_ylim()
                ax.set_ylim(min(lo, min(ends[q] for q in series)/n),
                            max(hi, max(it[q][0] for q in series)/n))
                ax.set_xlim(0, max(ax.get_xlim()[1], max(len(it[q])-1 for q in series)))
            for k,m in enumerate(METHODS):
                keys = [(net,cost,m,s) for s in range(5)]
                length = min(len(it[q]) for q in keys)
                values = np.array([it[q][:length] for q in keys])
                mean = values.mean(axis=0)/n
                lower, upper = values.min(axis=0)/n, values.max(axis=0)/n
                assert ax.get_ylim()[0] <= lower.min() <= upper.max() <= ax.get_ylim()[1]
                changes = np.any(np.diff(values,axis=1) != 0,axis=0)
                steps = np.unique(np.r_[0,1+np.flatnonzero(changes),length-1])
                color = COLORS[k]
                ax.fill_between(steps,lower[steps],upper[steps],
                                step="post",color=color,lw=0,alpha=.20,zorder=1)
                ax.step(steps,mean[steps],where="post",lw=WIDTHS[k],color=color,zorder=3,
                        alpha=.88 if k else 1)
                x = np.mean([len(it[q])-1 for q in keys])
                y = np.mean([ends[q] for q in keys])/n
                assert x <= ax.get_xlim()[1] and ax.get_ylim()[0] <= y <= mean[0] <= ax.get_ylim()[1]
                ax.plot(x,y,ls="none",marker=MARKERS[k],ms=(2.4,4.95,3.55)[k],
                        mew=(.5,.84,.86)[k],mfc="white" if k else color,mec=color,
                        clip_on=False,zorder=5 if k else 6)
                summary.append(dict(network=net,cost=cost,method=NAMES[k],common_iterations=length-1,
                                    mean_iterations=x,initial=mean[0],after_9=mean[9] if length>9 else "",
                                    after_10=mean[10] if length>10 else "",f_600s=y,
                                    sd_600s=np.std([ends[q] for q in keys],ddof=1)/n))
    fig.savefig(out/"figure_6.pdf",metadata={"CreationDate":None})
    plt.close(fig)
    write(out/"iteration_summary.csv",summary)
    print(out)


if __name__ == "__main__":
    draw()
