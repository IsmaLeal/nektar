import shutil
import tempfile
import numpy as np
from classic_isma import *

# cache = "../../cases/se/runs/Re100_sig0.0144/histogram_cache_escape_A.npz"
cache = "../../cases/se/runs/Re100_sig0.0144/histogram_cache.npz"
# run hist_distance.py if cache file not present
saved = np.load(cache)
distances = {(int(S), int(Np)): float(D) for S, Np, D in zip(saved["S"], saved["Np"], saved["D"])}
E_DK = float(saved["E_DK"])


class HistogramDistances(Scene):
    def construct(self):
        self.add(grid())
        values = list(distances.values()) + [E_DK]
        y_bottom = 0.68 * min(values)
        y_upper = 1.05 * max(values)
        S_all = sorted({S for S, Np in distances})
        S_end = S_all[-1] + 2
        ax = MyAxes([-2, S_end], [y_bottom, y_upper], origin=[-5, -3, 0], x_length=11, y_length=6.5, log="y")
        labels = names(ax, x="$S$", y="$D_K$")
        for v in S_all:
            labels.add(ax.x_axis.get_tick(v), formula(f"{v:g}", size=30).next_to(ax.c2p(v, y_bottom), DOWN, buff=0.4))
        labels.add(formula(r"D_0", size=30).next_to(ax.c2p(S_end, E_DK), RIGHT, buff=0.25))
        labels.add(decades(ax, "y", size=30, minor=True))
        self.add(ax, labels)

        colours = [CORAL, MOSTAZA, SALVIA, MALVA, ACERO, INK]
        series = {}
        # the Np that share one S stand side by side in order of Np, centred on the tick, `shift` apart in units of S
        shift = 0.25
        present = {S: sorted(Np for s, Np in distances if s == S) for S in {S for S, Np in distances}}
        for Np, colour in zip(sorted({Np for S, Np in distances}), colours):
            S_vals = sorted(S for S, np in distances if np == Np)
            x = [S + shift * (present[S].index(Np) - (len(present[S]) - 1) / 2) for S in S_vals]
            series[f"$N_p = {Np}$"] = scatter(ax, x, [distances[(S, Np)] for S in S_vals], radius=0.05, colour=colour)
        self.add(*series.values(), legend(ax, series, where=UR))
        self.add(pencil(Line(ax.c2p(0, E_DK), ax.c2p(S_end, E_DK))))


with tempfile.TemporaryDirectory() as media, tempconfig({"media_dir": media,
                                                         "save_last_frame": True}):
    scene = HistogramDistances()
    scene.render()
    outname = "A_hist_distance.png" if "escape_A" not in cache else "escape_A_hist_distance.png"
    shutil.move(scene.renderer.file_writer.image_file_path, "../../cases/se/figures/Re100_sig0.0144/"+outname)

a = 1