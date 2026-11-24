"""


Usage:
    python3 cost_model_error.py --out cases/se/figures/Re100_sig0.0144/cost_model_error.png [--pair Re100_sig0.0144]
"""
import re
import se
import shutil
import tempfile
import argparse
import numpy as np


from manim import *
from classic_isma import *


# def C(S, Np):
#     return (130734432 + 140027544*S + 10148418*S**2 + 1035264*S**3
#             + (10 + 42/np.pi)*Np + 49*S*Np + 17*S**2*Np + 4*S**3*Np)


def C(S, Np):
    return (130734432 + 131713080*S + 10148418*S**2 + 1035264*S**3
            + (10 + 42/np.pi)*Np + 49*S*Np + 17*S**2*Np + 4*S**3*Np)


def times_100(run):
    """Average time for advancing 100 steps of a run, in seconds: the "CPU Time" of the "Steps:" lines of its run.log."""
    return np.array([float(m) for m in re.findall(r"^Steps:.*CPU Time:\s*([0-9.eE+-]+)s", (run / "run.log").read_text(), re.M)])


def predict_t(S, Np):
    return (1 + S) * a * tf + tf * C(S, Np)


ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--pair", default="Re100_sig0.0144")
ap.add_argument("--out", required=True)
args = ap.parse_args()
pair = se.pair_dir(args.pair)

# every DO run with a log: (S, Np)
log = {}
S, Np, t_log = [], [], []
for run in sorted(pair.glob("do_*")):
    if (run / "run.log").exists():
        p, T = se.params(run), times_100(run)
        log[(p["S"], p["Np"])] = (T.mean(), np.percentile(T, 5), np.percentile(T, 95))
        S.append(p["S"]); Np.append(p["Np"]); t_log.append(np.mean(T))
triads = np.vstack([np.array(S), np.array(Np), np.array(t_log)])

# mean, 5th, and 95th percentile of the 100-step times for every run
runs = sorted(log)
S_run = np.array([S for S, Np in runs])
Np_run = np.array([Np for S, Np in runs])
t_log = np.array([log[r][0] for r in runs])
low = 100 * (t_log - np.array([log[r][1] for r in runs])) / t_log
high = 100 * (np.array([log[r][2] for r in runs]) - t_log) / t_log

# fit a, t_FLOP by least-squares via QR
A = np.vstack([np.ones(triads.shape[1]), C(triads[0, :], triads[1, :]) / (1 + triads[0, :])]).T
Q, R = np.linalg.qr(A)
b = triads[2, :] / (1 + triads[0, :])
x = np.linalg.inv(R) @ Q.T @ b
tf = x[1]
a = x[0] / x[1]

t_preds = predict_t(triads[0, :], triads[1, :])
y_pred = t_preds / (1 + triads[0, :])
y_log = triads[2, :] / (1 + triads[0, :])
x_vals = C(triads[0, :], triads[1, :]) / (1 + triads[0, :])


class CostModelError(Scene):
    def construct(self):
        self.add(grid())
        X = x_vals / 1e8
        both = np.concatenate([y_log, y_pred])
        x_low, x_top = np.floor(X.min()), np.ceil(X.max()) + 0.5
        y_low, y_top = np.floor(2 * both.min()) / 2, np.ceil(2 * both.max()) / 2 + 0.25
        ax = MyAxes([x_low, x_top], [y_low, y_top], [-5, 4.5], [-4.5, 4.5])
        labels = names(ax, x=r"$\dfrac{C(S,N_p)}{1 + S}$", where="middle", size=28, buff=0.5)
        labels.add(formula(r"\dfrac{t_{100}}{1 + S}", size=28).next_to(ax.y_axis.get_end(), UP, buff=0.15, aligned_edge=LEFT))
        labels.add(numbers(ax, "x", np.arange(x_low, x_top), size=24), numbers(ax, "y", np.arange(y_low, y_top, 0.5), size=24))
        factorx = label(r"$(\times10^8)$", size=LABEL_SIZE).next_to(ax.x_axis.get_end(), DOWN, buff=0.45, aligned_edge=RIGHT)
        order = np.argsort(X)
        # measured: the colour of a dot is the S of its run, the shape is the Np
        S_all, Np_all = triads[0, :].astype(int), triads[1, :].astype(int)
        S_vals, Np_vals = sorted(set(S_all)), sorted(set(Np_all))
        shape = dict(zip(Np_vals, MARKERS))
        ramp = cmap([CORAL, MOSTAZA, SALVIA, MALVA])
        colour = {v: ramp.hex(k / (len(S_vals) - 1)) for k, v in enumerate(S_vals)}
        measured = scatter(ax, X, y_log, radius=0.07, colour=[colour[v] for v in S_all], marker=[shape[n] for n in Np_all])
        predicted = line(ax, X[order], y_pred[order], width=30, colour=CORAL)
        # the keys: one dot per S in its colour, one marker per Np in ink; not drawn
        key_S = {f"${v}$": scatter(ax, X[:1], y_log[:1], radius=0.07, colour=colour[v]) for v in S_vals}
        key_Np = {f"${n}$": scatter(ax, X[:1], y_log[:1], radius=0.07, colour=INK, marker=shape[n]) for n in Np_vals}
        legend_S = legend(ax, key_S, where=UR, outside=True, title="$S$")
        legend_Np = legend(ax, key_Np, where=DR, outside=True, title="$N_p$")
        head = label("measured", LEGEND_SIZE).next_to(legend_S, UP, buff=0.3, aligned_edge=LEFT)
        self.add(ax, labels, predicted, measured, legend(ax, {"predicted": predicted}, where=UL, outside=False),
                 legend_S, legend_Np, head, factorx)


with tempfile.TemporaryDirectory() as media, tempconfig({"media_dir": media,
                                                         "save_last_frame": True,
                                                         "pixel_width": 2100, "pixel_height": 1950,
                                                         "frame_width": 14, "frame_height": 13}):
    scene = CostModelError()
    scene.render()
    shutil.move(scene.renderer.file_writer.image_file_path, args.out)
