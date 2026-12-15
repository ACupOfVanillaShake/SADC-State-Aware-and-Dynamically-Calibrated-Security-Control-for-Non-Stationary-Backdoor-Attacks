"""Fixed-horizon, per-identity Rényi accounting for the upload relation."""
import math
from decimal import Context, Decimal, ROUND_CEILING, ROUND_FLOOR, localcontext
from fractions import Fraction

import numpy as np

UNIT = Decimal("1e-9")
ETA = Decimal(".01")
DELTA = Decimal("1e-5")
HORIZON = 100
MAX_ELEMENTS = 63232


def bounded(value, low, high, name):
    if type(value) not in (int, float) or not low <= value <= high:
        raise ValueError(f"{name} must be in [{low}, {high}]")
    return float(value)


def cap_units(epsilon):
    if type(epsilon) is not int or epsilon not in (1, 9, 90):
        raise ValueError("Session allowance must be 1, 9 or 90")
    with localcontext(Context(prec=80)):
        log_delta = (1 / DELTA).ln()
        limit = ((log_delta + Decimal(epsilon)).sqrt() - log_delta.sqrt()) ** 2
        return int(((limit - Decimal("1e-50")) / UNIT).to_integral_value(rounding=ROUND_FLOOR))


def native_charge(eps, m):
    eps = bounded(eps, 1, 9, "Noise control")
    if type(m) is not int or not 1 <= m <= MAX_ELEMENTS:
        raise ValueError("Encoded dimension outside the registered range")
    with localcontext(Context(prec=80)):
        e = Decimal.from_float(eps)
        rho = ETA**2 * (e + Decimal("1e-7"))**2 * m / (4 * Decimal(125000).ln())
        guarded = (rho * (1 + Decimal("1e-12")) + Decimal("1e-50")) / UNIT
        return int(guarded.to_integral_value(rounding=ROUND_CEILING))


def allocation(epsilon, eps, m):
    native = native_charge(eps, m)
    slot = cap_units(epsilon) // HORIZON
    charge = min(native, slot)
    if charge <= 0:
        raise ValueError("No positive allowance")
    multiplier = 1.0
    if native > slot:
        multiplier = math.nextafter(math.sqrt(native / charge) * (1 + 1e-12), math.inf)
    return dict(native_upper_units=native, charge_units=charge,
                noise_multiplier=multiplier, slot_ceiling_units=slot)


def radius_squared(clip_norm, clipped_norm, cr):
    """Exact comparison for the supplied binary scalars, without rounding sqrt(CR)."""
    b2 = min(Fraction(clip_norm)**2,
             max(Fraction(1, 10**24), Fraction(clipped_norm)**2 * Fraction(cr)))
    return b2 / 10000


def check_charge(clip_norm, clipped_norm, cr, sigma, units):
    if not math.isfinite(sigma) or sigma <= 0 or type(units) is not int or units <= 0:
        raise ValueError("Invalid Gaussian scale or charge")
    radius2 = radius_squared(clip_norm, clipped_norm, cr)
    if radius2 > 2 * Fraction(sigma)**2 * Fraction(units, 10**9):
        raise ValueError("Gaussian charge exceeds the reservation")


def calibrate(epsilon, eps, elements, clip_norm, clipped_norm, cr):
    """Use only the common controls, layout and exposed norm statistic."""
    clip_norm = bounded(clip_norm, .25, 7, "Clipping threshold")
    cr = bounded(cr, .05, 1, "Compression ratio")
    clipped_norm = bounded(clipped_norm, 0, clip_norm, "Clipped norm")
    alloc = allocation(epsilon, eps, elements)
    b = min(clip_norm, max(1e-12, clipped_norm * cr**.5))
    native = float(np.sqrt(2.0 * np.log(1.25 / 1e-5)) * b / (eps + 1e-7) / np.sqrt(float(elements)))
    sigma = native * alloc["noise_multiplier"]
    check_charge(clip_norm, clipped_norm, cr, sigma, alloc["charge_units"])
    return dict(**alloc, envelope=b, sensitivity=.01 * b, native_sigma=native, sigma=sigma)


def eps_diagnostic(units):
    """Display conversion of the recorded spend. The session theorem uses the cap."""
    r = units * 1e-9
    return r + 2 * math.sqrt(r * math.log(1e5))
