import se
import shutil
import tempfile
import numpy as np
from classic_isma import *


class CoefficientCorrelationHeatmap(Scene):
    def prepare(self):
        run = se.RUNS / "Re100_sig0.0144/do_Re100_sig0.0144_S16_Np5000_seed45"
        d = se.load(se.h5(run))

        # find particle with maximum crossings
        self.t, A_all = se.series(run, "A")
        max_count = 0
        max_particle = -np.inf
        self.threshold = 0.6 * se.a_fp(100)
        for p in range(A_all.shape[1]):
            t_crossings = se.crossings(self.t, A_all[:, p], 0.6 * se.a_fp(100))
            if len(t_crossings) > max_count:
                max_count = np.max([max_count, len(t_crossings)])
                max_particle = p
        # store its asymmetry time-series
        self.A_max = A_all[:, max_particle]

        # load its coefficients as np.ndarray
        self.Yis = np.array(d["Y_p"])

        # discard init time
        start_idx = np.where(self.t>1000)[0][0]
        # build correlations per time-windows
        nframes_window = 20
        end_idx = len(self.t) - nframes_window
        self.t_heatmap = self.t[start_idx:end_idx]
        self.corrs = np.zeros([d["n_modes"], d["n_modes"], end_idx-start_idx])
        for idx, frame in enumerate(range(start_idx, end_idx)):
            self.corrs[..., idx] = np.corrcoef(self.Yis[frame-nframes_window:frame+nframes_window, max_particle].T)

        self.video = True

    def construct(self):
        self.prepare()
        self.play(grid_in(grid())) if self.video else self.add(grid())
        ax = MyAxes([-350, 4200], [-1.1, 1.1], origin=[-6, -2.3, 0], x_length=13, y_length=3)
        labels = names(ax, x="$t$", y="$A(t)$")
        labels.add(*[ax.x_axis.get_tick(v) for v in np.arange(0, 4001, 1000)])
        self.play(Create(ax), TextIn(labels)) if self.video else self.add(ax, labels, ticks)

        A_max = line(ax, self.t, self.A_max, width=3)
        lines = VGroup(
            pencil(Line(ax.c2p(0, self.threshold), ax.c2p(4000, self.threshold))),
            pencil(Line(ax.c2p(0, -self.threshold), ax.c2p(4000, -self.threshold)))
        )
        self.play(CurveIn(A_max), PencilIn(lines), run_time=1.4) if self.video else self.add(A_max, lines)

        corrs = np.moveaxis(self.corrs, -1, 0)

        h = heatmap(corrs,
                    t=self.t_heatmap,
                    at=[0, -0.5, 0],
                    size=4.35)
        bar = colour_bar(h, at=[4.5, 1.3, 0], name="R_{ij}")
        self.play(Create(h), Create(bar)) if self.video else self.add(h, bar)

        # advance in time
        t = ValueTracker(self.t_heatmap[0])
        h.follow(t)
        self.add(cursor(ax, t, A_max))
        self.play(t.animate.set_value(self.t_heatmap[-1]), run_time=20, rate_func=linear)
