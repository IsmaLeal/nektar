"""
Histogram of the residence times of A as episodes.py defines them: a residence
is a stretch of one series of A between two consecutive changes of sign, the
first and the last stretch of each series left out, its time the number of
samples times the output step. One curve per DO run given, every particle
pooled, and the DNS of the pair pooled (every seed, as episodes.py) in ink:
the density histogram (density=True, as draw_hist.py) with bins of width 1
time unit centred on the integers (edges k + 0.5) for the DO, of width 4
centred on the multiples of 4 for the DNS (sampled every 4), drawn as the line
through the bin centres on a log time axis from 1 to 10^3.5.

Usage:
    python3 residence_times.py S1_Np1000_seed45 S2_Np1000_seed45 ../cerrado/do_Re100_sig0.0144_S8_Np1000_seed45_eps1e-4 --out cases/se/figures/Re100_sig0.0144/asymmetrymax_vs_residencetimes/hist_np1000.png
    [--pair Re100_sig0.0144]      runs named as in panel.py, in the order of the legend
"""
import shutil
import tempfile
import argparse
import numpy as np

import se

from manim import *
from classic_isma import *

EDGES = np.arange(0.5, 10 ** 3.5 + 1, 1.0)                   # DO bin edges k + 0.5: one bin per integer time
EDGES_DNS = np.arange(2, 10 ** 3.5 + 4, 4.0)                # DNS bin edges 4k + 2: one bin per multiple of 4


def residence_times(run):
    """The residence times of A of one run, every particle pooled (episodes.py's definition)."""
    t, A = se.series(run, "A")
    dt = t[1] - t[0]
    out = []
    for a in A.T:
        s = np.sign(a); s[s == 0] = 1
        cut = np.flatnonzero(s[1:] != s[:-1]) + 1                   # first index of each new residence
        edges = np.concatenate(([0], cut, [len(a)]))
        if len(edges) < 4:                                           # fewer than two whole residences
            continue
        out.append(np.diff(edges)[1:-1] * dt)
    return np.concatenate(out)


ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("do", nargs="+")
ap.add_argument("--pair", default="Re100_sig0.0144")
ap.add_argument("--out", required=True)
args = ap.parse_args()
pair = se.pair_dir(args.pair)
runs = [se.find(pair, r)[0][0] for r in args.do]
dns = se.runs("dns", [pair])

centres = (EDGES[:-1] + EDGES[1:]) / 2
centres_dns = (EDGES_DNS[:-1] + EDGES_DNS[1:]) / 2
curves = [np.histogram(residence_times(run), bins=EDGES, density=True)[0] for run in runs]
dns_curve = np.histogram(np.concatenate([residence_times(r) for r in dns]), bins=EDGES_DNS, density=True)[0]
m = 1.1 * max(c.max() for c in curves + [dns_curve])
tick = 10 ** np.floor(np.log10(m / 4))                      # a tick every power of ten, 2 or 5 of them: 4 to 10 ticks
tick *= 5 if m / tick > 10 else 2 if m / tick > 6 else 1
top = np.ceil(m / tick) * tick
p = se.params(runs[0])
header = f'DO $Re = {p["Re"]}$, $\\sigma = {p["sig"]}$, $N_p = {p["Np"]}$ (seed {p["seed"]})'
colours = color_gradient([CORAL, MOSTAZA, SALVIA, MALVA], len(runs)) if len(runs) > 1 else [CORAL]


class ClassicIsmaScene(Scene):
    def construct(self):
        self.add(grid())
        ax = MyAxes([1, 10 ** 3.5], [0, top], origin=[-4.5, -2.8, 0], x_length=9, y_length=5, log='x')
        self.add(ax, decades(ax, 'x', size=24, minor=True))
        for v in np.arange(tick, top + tick / 2, tick):
            self.add(ax.y_axis.get_tick(v), formula(f'{v:g}', size=24).next_to(ax.c2p(1, v), LEFT, buff=0.12))
        for dens, c in zip(curves, colours):
            self.add(line(ax, centres, dens, colour=c, width=CURVE_WIDTH / 2))
        self.add(line(ax, centres_dns, dns_curve, colour=INK, width=CURVE_WIDTH / 2))
        self.add(label('residence time', size=28).next_to(ax.x_axis, DOWN, buff=0.7),
                 label('density', size=28).rotate(PI / 2).next_to(ax.y_axis, LEFT, buff=1.0),
                 label(header, size=24).move_to(ax.c2p(1.3, 1.15 * top), aligned_edge=UL))
        for i, (run, c) in enumerate(zip(runs, colours)):
            self.add(formula(f'S = {se.params(run)["S"]}', size=22, colour=c)
                     .move_to(ax.c2p(10 ** 2.6, top * (0.97 - 0.075 * i)), aligned_edge=UL))
        self.add(label('DNS', size=22, colour=INK).move_to(ax.c2p(10 ** 2.6, top * (0.97 - 0.075 * len(runs))), aligned_edge=UL))


with tempfile.TemporaryDirectory() as media, tempconfig({'media_dir': media,
                                                         'save_last_frame': True,
                                                         'pixel_width': 1800, 'pixel_height': 1200,
                                                         'frame_width': 12, 'frame_height': 8}):
    scene = ClassicIsmaScene()
    scene.render()
    shutil.move(scene.renderer.file_writer.image_file_path, args.out)
