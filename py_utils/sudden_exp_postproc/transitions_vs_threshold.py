"""
The transitions of A against the threshold h: at every h, the transitions
counted with the hysteresis criterion (se.crossings: the state is the last of
+h, -h passed, a transition the first sample beyond the other one), as the rate
lambda = N_tr / (N_p T), transitions per particle and per simulated time unit,
h from 0 to 2 A_fp. The DNS of the pair pooled, in
green, and every particle of one DO run pooled, in coral, on the same axes.
The dashed line is h = 0.6 A_fp, the threshold of the histograms.

Usage:
    python3 transitions_vs_threshold.py S6_Np1000_seed45 --out cases/se/figures/Re100_sig0.0144/transitions_vs_threshold/s6_np1000.png
    [--pair Re100_sig0.0144] [--dns 'seed??']      runs named as in panel.py; --dns: the DNS pooled, default every DNS of the pair
"""
import shutil
import tempfile
import argparse
import numpy as np

import se

from manim import *
from classic_isma import *

H = np.linspace(0, 2, 81)                                   # the thresholds, in units of A_fp


def rate(runs):
    """
    lambda = N_tr / (N_p T) at every h of H, every run and particle pooled,
    and the pooled trajectory time N_p T.
    """
    afp = se.a_fp(se.params(runs[0])["Re"])
    n, T = np.zeros(len(H)), 0.0
    for run in runs:
        t, A = se.series(run, "A")
        T += (t[-1] - t[0]) * A.shape[1]
        for i, h in enumerate(H):
            n[i] += sum(len(c) for c in se.crossings(t, A, h * afp))
    return n / T, T


ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("do")
ap.add_argument("--pair", default="Re100_sig0.0144")
ap.add_argument("--dns")
ap.add_argument("--out", required=True)
args = ap.parse_args()
pair = se.pair_dir(args.pair)
(do,), _ = se.find(pair, args.do)
dns = se.find(pair, args.dns)[0] if args.dns else se.runs("dns", [pair])

r_dns, T_dns = rate(dns)
r_do, T_do = rate([do])
m = 1.1 * max(r_dns.max(), r_do.max())
step = 10 ** np.floor(np.log10(m / 4))                      # a tick every power of ten, 2 or 5 of them: 4 to 10 ticks
step *= 5 if m / step > 10 else 2 if m / step > 6 else 1
top = np.ceil(m / step) * step


def time_units(T):
    e = int(np.floor(np.log10(T)))
    return f'${T / 10 ** e:.1f} \\cdot 10^{{{e}}}$ time units'


class ClassicIsmaScene(Scene):
    def construct(self):
        self.add(grid())
        ax = MyAxes([0, 2], [0, top], origin=[-4.5, -2.8, 0], x_length=9, y_length=5)
        self.add(ax)
        for v in (0.5, 1, 1.5, 2):
            self.add(ax.x_axis.get_tick(v), formula(f'{v:g}', size=24).next_to(ax.c2p(v, 0), DOWN, buff=0.12))
        for v in np.arange(step, top + step / 2, step):
            self.add(ax.y_axis.get_tick(v), formula(f'{v:g}', size=24).next_to(ax.c2p(0, v), LEFT, buff=0.12))
        self.add(DashedLine(ax.c2p(0.6, 0), ax.c2p(0.6, top), color=PIZARRA, stroke_width=1.5))
        self.add(line(ax, H, r_do, colour=CORAL), line(ax, H, r_dns, colour=SALVIA))
        self.add(formula(r'h / A_{fp}', size=28).next_to(ax.x_axis, DOWN, buff=0.7),
                 formula(r'\lambda = N_{tr} / (N_p T)', size=28).rotate(PI / 2).next_to(ax.y_axis, LEFT, buff=1.0),
                 label(f'{se.label(dns[0], seed=False)}, {len(dns)} runs, {time_units(T_dns)}', size=24, colour=SALVIA).move_to(ax.c2p(0.08, 1.11 * top), aligned_edge=UL),
                 label(f'{se.label(do)}, {time_units(T_do)}', size=24, colour=CORAL).move_to(ax.c2p(0.08, 1.2 * top), aligned_edge=UL))


with tempfile.TemporaryDirectory() as media, tempconfig({'media_dir': media,
                                                         'save_last_frame': True,
                                                         'pixel_width': 1800, 'pixel_height': 1200,
                                                         'frame_width': 12, 'frame_height': 8}):
    scene = ClassicIsmaScene()
    scene.render()
    shutil.move(scene.renderer.file_writer.image_file_path, args.out)
