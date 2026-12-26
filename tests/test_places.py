"""The places of the spots against a file in the form of CHARIS and CRISPY."""

import math

import jax.numpy as jnp
import numpy as np
import pytest

from coronachrome.places import SpotPlaces, lattice, read_lamsol

pytestmark = pytest.mark.float64_only(reason="places are kept in 64 bits")
NM = np.array([605.0, 630.0, 655.0, 680.0, 705.0, 725.0])
ANGLE = math.atan2(5.9, 12.1)


def distorted(m, k, axis, nm):
    """Coefficient of ``i**m * j**k`` of an array that is bent like that of PISCES."""
    u = math.log(nm / 660)
    terms = {
        (0, 0): ((520 + 100 * u - 40 * u**2 + 60 * u**3), 519 + 2 * u),
        (1, 0): (12.1 + 0.3 * u, 5.9),
        (0, 1): (-5.9, 12.1 - 0.2 * u**2),
        (2, 0): (-7e-3, 1e-3),
        (0, 2): (2e-3, -5e-3 * (1 + u)),
        (3, 0): (1e-4, 4e-5),
        (1, 2): (1.1e-4, -3e-5),
    }
    return terms.get((m, k), (0.0, 0.0))[axis]


def test_a_wavelength_solution_from_its_file(tmp_path):
    """A bent array, written as a file and read back, to 1e-9 pixels.

    The due places come from the definition of the file, term by term, for a few
    lenslets off the middle. Fails if x and y, the two numbers of a lenslet or the
    lenslet from which they count are exchanged, or if lenslets beside the detector,
    which no flat field shows, pull on the fit.
    """
    powers = [(m, k) for m in range(4) for k in range(4 - m)]
    rows = [
        [nm, *(distorted(m, k, a, nm) for a in (0, 1) for m, k in powers)] for nm in NM
    ]
    np.savetxt(tmp_path / "lamsol.dat", rows, fmt="%.18e")
    n, middle = 20, (511.5, 499.5)
    nm, x_px, y_px = read_lamsol(tmp_path / "lamsol.dat", n, middle)
    beside = np.hypot(*lattice(n, 0.0, xp=np)) > 11
    x_px[:, beside], y_px[:, beside] = 1e3, np.nan
    places = SpotPlaces.from_centroids(nm, x_px, y_px, angle_rad=ANGLE)
    x, y = lattice(n, ANGLE)
    for at_nm, i, j in ((605.0, 4, -7), (680.0, -9, 2), (725.0, 0, 0)):
        due = [
            sum(distorted(m, k, a, at_nm) * i**m * j**k for m, k in powers) - middle[a]
            for a in (0, 1)
        ]
        entry = j + n // 2, i + n // 2
        found = places.at(x[entry], y[entry], at_nm)
        np.testing.assert_allclose(found, due, atol=1e-9)
    # The slope that the nodes of a wavelength rule follow from.
    step = 1e-4
    ends = [np.stack(places.at(x, y, 660 * math.exp(s))) for s in (step, -step)]
    speed = np.stack(places.speed(x, y, 660.0))
    np.testing.assert_allclose(speed, (ends[0] - ends[1]) / (2 * step), atol=1e-5)
    with pytest.raises(ValueError, match="coefficients open"):
        SpotPlaces.from_centroids(nm[:3], x_px[:3], y_px[:3], angle_rad=ANGLE)
    # In micrometers the fit is as good, and every wavelength is then read far away.
    with pytest.raises(ValueError, match="not in micrometers"):
        SpotPlaces.from_centroids(nm / 1000, x_px, y_px, angle_rad=ANGLE)


def test_a_night_moves_all_spots_as_a_rigid_body():
    """Fails if the turn goes the other way, or if the shift is turned with it."""
    x, y = lattice(3, 0.3)
    still = SpotPlaces.straight(12.0, (5.0, 100.0), 660.0)
    moved = SpotPlaces.straight(
        12.0, (5.0, 100.0), 660.0, shift_px=(2.0, -1.0), turn_rad=math.pi / 2
    )
    was, now = still.at(x, y, 700.0), moved.at(x, y, 700.0)
    np.testing.assert_allclose(now[0], 2.0 - was[1], atol=1e-12)
    np.testing.assert_allclose(now[1], -1.0 + was[0], atol=1e-12)
    # At the middle of the array, where all powers of the place are zero.
    np.testing.assert_allclose(
        still.at(jnp.zeros(()), jnp.zeros(()), 700.0),
        (5.0 + 100 * math.log(700 / 660), 0.0),
        atol=1e-12,
    )
