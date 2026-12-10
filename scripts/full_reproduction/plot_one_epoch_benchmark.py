"""Plot the early full-library stability benchmark against paper S25 targets."""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
paper=json.loads((ROOT/"results/paper_targets_hardanger.json").read_text())["S25"]
runs={
 "Released lr=0.001\n(1 epoch)":ROOT/"results/full_reproduction/full_library_released_1epoch_benchmark_py310/metrics.json",
 "Paper lr=0.01 + clip=1\n(1 epoch diagnostic)":ROOT/"results/full_reproduction/full_library_paper_lr_clip1_1epoch_py310/metrics.json",
}
metrics=[("MAE_g","MAE (g)",paper["MAE_g_mean"]),("RMSE_g","RMSE (g)",paper["RMSE_g_mean"]),("RE_ratio","RE ratio",paper["RE_mean"])]
fig,axes=plt.subplots(1,3,figsize=(14,4.5)); names=["Paper\n200 ep", "Released\n1 ep", "Paper + clip\n1 ep"]
for axis,(key,label,target) in zip(axes,metrics):
 values=[target]+[json.loads(path.read_text())["model_global"][key] for path in runs.values()]
 bars=axis.bar(np.arange(3),values,color=["tab:green","tab:blue","tab:orange"])
 axis.set(xticks=np.arange(3),xticklabels=names,ylabel=label,yscale="log",title=f"Full-library S25 {label}")
 axis.grid(axis="y",alpha=.25)
 for bar,value in zip(bars,values): axis.text(bar.get_x()+bar.get_width()/2,value*1.08,f"{value:.3g}",ha="center",fontsize=9)
fig.suptitle("One-epoch sanity benchmark — not a substitute for the 200-epoch five-seed table")
fig.tight_layout();out=ROOT/"reports/full_reproduction/full_library_S25_one_epoch_vs_paper.png";fig.savefig(out,dpi=200);plt.close(fig)
print(out)
