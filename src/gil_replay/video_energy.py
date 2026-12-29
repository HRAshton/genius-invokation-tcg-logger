"""Read visible energy pips at explicitly calibrated video HUD coordinates."""
import numpy as np


def read_energy(rgb, pip_centers):
    """Return charged pips, or abstain if the supplied geometry/color is unclear.

    The caller supplies the visible pip centers in charge order, including
    empty pips. Character capacity and active-card geometry are external.
    """
    if (not isinstance(rgb, np.ndarray) or rgb.shape != (360, 772, 3)
            or rgb.dtype != np.uint8 or not 1 <= len(pip_centers) <= 3):
        return dict(energy=None, reason="layout_unknown")
    flags = []
    for x, y in pip_centers:
        if not (3 <= x < 769 and 3 <= y < 357):
            return dict(energy=None, reason="center_out_of_bounds")
        r, g, b = rgb[y-2:y+3, x-2:x+3].mean((0, 1))
        if r > 205 and g > 175 and r - b > 45:
            flags.append(1)
        elif r < 195 and g < 173:
            flags.append(0)
        else:
            return dict(energy=None, reason="pip_ambiguous")
    if flags != sorted(flags, reverse=True):
        return dict(energy=None, reason="pip_order_ambiguous")
    return dict(energy=sum(flags), reason="calibrated_pip_colors")
