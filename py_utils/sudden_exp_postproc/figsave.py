"""Save a figure under cases/se/figures/:

    from figsave import save
    save(fig, out)                  # one file, format from the suffix
    save(fig, out, also_png=True)   # out (pdf) and out.with_suffix('.png')
"""
from pathlib import Path


def save(fig, out, dpi=200, also_png=False):
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=dpi)
    if also_png and out.suffix != ".png":
        fig.savefig(out.with_suffix(".png"), dpi=dpi)
    return out
