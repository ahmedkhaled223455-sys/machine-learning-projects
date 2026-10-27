"""Nodal analysis for a gas-lifted oil well.

The well produces where the reservoir's inflow (IPR) meets the tubing's
outflow (VLP):

* IPR -- Vogel's relation for solution-gas-drive wells:
      q / q_max = 1 - 0.2 (pwf/pr) - 0.8 (pwf/pr)^2
* VLP -- bottomhole pressure needed to lift liquid rate q to the surface:
      the tubing is marched from the wellhead down in segments; each
      segment adds hydrostatic head (rho_mix * g * dz) and Darcy--Weisbach
      friction (Haaland friction factor). Lift gas is mixed in with a
      homogeneous no-slip model: gas volume at local pressure and
      temperature (ideal gas), mixture density and velocity from the
      in-situ liquid and gas rates.

Gas lift lowers the mixture density (less hydrostatic head) but raises
velocity (more friction), so oil rate rises and then falls with injection
rate -- `optimize_gas_lift` finds the best injection rate.

This is a deliberately simple, documented model (no slip, no flow-pattern
maps, no formation gas), suitable for a platform demo, not field design.
Inputs are in oilfield units; calculations are in SI.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

PSI = 6894.757            # Pa
FT = 0.3048               # m
INCH = 0.0254             # m
BBL = 0.158987            # m3
MSCF = 28.3168            # m3 (1000 standard cubic feet)
DAY = 86400.0             # s
G = 9.81
R = 8.314
P_SC = 101325.0           # Pa
T_SC = 288.7              # K (60 F)
M_GAS = 0.0193            # kg/mol (gas specific gravity ~0.67)


def f_to_k(f: float) -> float:
    return (f - 32.0) * 5.0 / 9.0 + 273.15


@dataclass
class Well:
    reservoir_pressure_psi: float = 3500.0
    qmax_stbd: float = 2500.0              # Vogel absolute open flow
    wellhead_pressure_psi: float = 150.0
    depth_ft: float = 8000.0
    tubing_id_in: float = 2.441
    liquid_density_kgm3: float = 850.0
    liquid_viscosity_cp: float = 2.0
    roughness_in: float = 0.0006
    surface_temp_f: float = 80.0
    bottom_temp_f: float = 200.0


# ---------------------------------------------------------------- IPR

def vogel_rate(well: Well, pwf_psi: float) -> float:
    x = min(max(pwf_psi / well.reservoir_pressure_psi, 0.0), 1.0)
    return well.qmax_stbd * (1.0 - 0.2 * x - 0.8 * x * x)


def vogel_pwf(well: Well, q_stbd: float) -> float:
    """Inverse of Vogel: flowing bottomhole pressure (psi) for a liquid rate."""
    r = min(max(q_stbd / well.qmax_stbd, 0.0), 1.0)
    # 0.8 x^2 + 0.2 x - (1 - r) = 0  ->  positive root
    x = (-0.2 + math.sqrt(0.04 + 3.2 * (1.0 - r))) / 1.6
    return x * well.reservoir_pressure_psi


# ---------------------------------------------------------------- friction

def friction_factor(re: float, rel_roughness: float) -> float:
    """Darcy friction factor: laminar 64/Re, turbulent Haaland."""
    if re <= 0:
        return 0.0
    if re < 2300.0:
        return 64.0 / re
    inv_sqrt = -1.8 * math.log10((rel_roughness / 3.7) ** 1.11 + 6.9 / re)
    return 1.0 / inv_sqrt ** 2


# ---------------------------------------------------------------- VLP

def vlp_pwf(well: Well, q_stbd: float, gas_injection_mscfd: float = 0.0, segments: int = 60) -> float:
    """Bottomhole pressure (psi) needed to produce q_stbd with lift gas injected at the bottom."""
    d = well.tubing_id_in * INCH
    area = math.pi * d * d / 4.0
    eps = well.roughness_in * INCH / d
    mu = well.liquid_viscosity_cp * 1e-3
    q_l = q_stbd * BBL / DAY                     # m3/s
    q_g_sc = gas_injection_mscfd * MSCF / DAY    # m3/s at standard conditions
    depth = well.depth_ft * FT
    dz = depth / segments
    t_top, t_bot = f_to_k(well.surface_temp_f), f_to_k(well.bottom_temp_f)
    p = well.wellhead_pressure_psi * PSI
    for i in range(segments):
        z_mid = (i + 0.5) * dz
        temp = t_top + (t_bot - t_top) * z_mid / depth
        p_est = p
        for _ in range(3):                       # fixed point on the segment-average pressure
            q_g = q_g_sc * (P_SC / max(p_est, P_SC)) * (temp / T_SC)
            q_m = q_l + q_g
            lam = q_l / q_m if q_m > 0 else 1.0  # no-slip liquid holdup
            rho_g = max(p_est, P_SC) * M_GAS / (R * temp)
            rho_m = lam * well.liquid_density_kgm3 + (1 - lam) * rho_g
            v = q_m / area
            re = rho_m * v * d / mu
            f = friction_factor(re, eps)
            grad = rho_m * G + f * rho_m * v * v / (2.0 * d)
            p_est = p + 0.5 * grad * dz
        p = p + grad * dz
    return p / PSI


# ---------------------------------------------------------------- operating point

def operating_point(well: Well, gas_injection_mscfd: float = 0.0, n_scan: int = 120) -> dict:
    """Stable intersection of IPR and VLP (the highest-rate crossing).

    Returns rate 0 if the well cannot flow (VLP above IPR everywhere).
    """
    qmax = well.qmax_stbd

    def gap(q):
        return vlp_pwf(well, q, gas_injection_mscfd) - vogel_pwf(well, q)

    qs = [qmax * k / n_scan for k in range(n_scan + 1)]
    gaps = [gap(q) for q in qs]
    bracket = None
    for k in range(n_scan, 0, -1):               # highest-rate crossing: gap goes - -> +
        if gaps[k - 1] < 0 <= gaps[k]:
            bracket = (qs[k - 1], qs[k])
            break
    if bracket is None:
        return {"rate_stbd": 0.0, "pwf_psi": well.reservoir_pressure_psi, "flowing": False}
    lo, hi = bracket
    for _ in range(50):
        mid = 0.5 * (lo + hi)
        if gap(mid) < 0:
            lo = mid
        else:
            hi = mid
    q = 0.5 * (lo + hi)
    return {"rate_stbd": q, "pwf_psi": vogel_pwf(well, q), "flowing": True}


def optimize_gas_lift(well_params: dict, injection_rates_mscfd: list[float]) -> dict:
    """Scan injection rates and return the curve and the best rate.

    Top-level and dict-in/dict-out so it can run in a separate process.
    """
    well = Well(**well_params)
    curve = []
    for qgi in injection_rates_mscfd:
        op = operating_point(well, qgi)
        curve.append({"injection_mscfd": float(qgi), "oil_rate_stbd": op["rate_stbd"]})
    best = max(curve, key=lambda c: c["oil_rate_stbd"])
    return {"well": asdict(well), "curve": curve, "best_injection_mscfd": best["injection_mscfd"],
            "best_oil_rate_stbd": best["oil_rate_stbd"]}
