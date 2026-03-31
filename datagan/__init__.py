"""datagan — Synthetic financial panel data simulation.

v1: Gaussian copula approach (marginal empirical CDFs + multivariate normal).
v2: GAN-based approach (planned, see docs/v2_gan_design.md).

Typical usage::

    import datagan as dg

    spec = dg.fit(df)
    synthetic = dg.simulate(spec, n_dates=120, n_stocks=500)

    # Inflate momentum dispersion by 50%
    synthetic = dg.simulate(spec, n_dates=120, n_stocks=500,
                            dispersion_scale={"momentum": 1.5})

    # Save / load model
    dg.to_json(spec, "model.json")
    spec2 = dg.from_json("model.json")
"""

from datagan.spec import ModelSpec, to_json, from_json, to_dict, from_dict
from datagan.fit import fit
from datagan.simulate import simulate

__version__ = "0.1.0"

__all__ = [
    "ModelSpec",
    "fit",
    "simulate",
    "to_json",
    "from_json",
    "to_dict",
    "from_dict",
    "__version__",
]
