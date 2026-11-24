import numpy as np
import se, draw_hist

pair, q = "Re100_sig0.0144", "A"    # q: "A" (histogram of A) or "escape_A" (histogram of the escape times of A)
h = draw_hist.threshold(q, int(pair.split("_")[0][2:]))    # crossing threshold of the escape times, None for "A"

dns = [r for r in se.runs("dns", [pair]) if not se.params(r)["twin"]]
x_seeds = [draw_hist.samples(*se.series(r, q.replace("escape_", "")), q, h) for r in dns]

data = {"dns": np.concatenate(x_seeds)}
for r in se.runs("do", [pair]):
    S = int(r.name.split("_S")[1].split("_")[0])
    Np = int(r.name.split("_Np")[1].split("_")[0])
    data[(S, Np)] = draw_hist.samples(*se.series(r, q.replace("escape_", "")), q, h)

# prepare histogram
nbins = 60
min_val = min(x.min() for x in data.values())
max_val = max(x.max() for x in data.values())
edges = np.linspace(min_val, max_val, nbins + 1)
dx = edges[1] - edges[0]

# histogram densities
densities = {name: np.histogram(x, bins=edges, density=True)[0] for name, x in data.items()}
# histogram distances
distances = {}
for name, density in densities.items():
    sum = 0
    if name == "dns":
        continue
    else:
        for bin in range(nbins):
            sum += np.abs(densities["dns"][bin] - density[bin])
        distances[name] = sum * dx

# compute the expected distance of the pooled DNS histogram to the exact histogram
# for which we need the per-bin variance between the 18 histograms, `var_dns` here
var_dns = np.var([np.histogram(x, bins=edges, density=True)[0] for x in x_seeds], axis=0, ddof=1) / len(x_seeds)
E_DK = np.sqrt(2 / np.pi) * np.sum(np.sqrt(var_dns)) * dx

# save data
cache = "../../cases/se/runs/Re100_sig0.0144/" + {"A": "histogram_cache.npz", "escape_A": "histogram_cache_escape_A.npz"}[q]
np.savez(cache, S=[S for S, Np in distances], Np=[Np for S, Np in distances], D=list(distances.values()), E_DK=E_DK)