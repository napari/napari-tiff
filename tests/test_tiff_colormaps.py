import numpy as np
import pytest

from napari_tiff.napari_tiff_colormaps import (
    alpha_colormap,
    int_to_rgba,
    qpi_color_to_rgba,
)


def test_alpha_colormap_default():
    cmap = alpha_colormap()
    assert cmap["name"] == "alpha"
    colors = cmap["colors"]
    assert colors.shape == (256, 4)
    assert colors.dtype == np.float32
    # RGB channels are all zero; alpha ramps from 1 down to 0
    assert np.all(colors[:, :3] == 0)
    assert colors[0, 3] == 1.0
    assert colors[-1, 3] == 0.0
    assert np.all(np.diff(colors[:, 3]) < 0)


def test_alpha_colormap_bitspersample():
    colors = alpha_colormap(bitspersample=2)["colors"]
    assert colors.shape == (4, 4)
    np.testing.assert_allclose(colors[:, 3], [1.0, 2 / 3, 1 / 3, 0.0], rtol=1e-6)


@pytest.mark.parametrize(
    "value, expected",
    [
        (0xFF0000FF, (1.0, 0.0, 0.0, 1.0)),
        (0x00FF0080, (0.0, 1.0, 0.0, 128 / 255)),
        (0, (0.0, 0.0, 0.0, 1.0)),  # zero alpha is treated as opaque
        (-1, (1.0, 1.0, 1.0, 1.0)),  # signed values (e.g. ImageJ)
        (-16777216, (1.0, 0.0, 0.0, 1.0)),
    ],
)
def test_int_to_rgba(value, expected):
    assert int_to_rgba(value) == pytest.approx(expected)


@pytest.mark.parametrize(
    "color, expected",
    [
        ((255, 128, 0), (1.0, 128 / 255, 0.0, 1.0)),
        ((0, 0, 0), (0.0, 0.0, 0.0, 1.0)),
        ((255, 255, 255), (1.0, 1.0, 1.0, 1.0)),
    ],
)
def test_qpi_color_to_rgba(color, expected):
    assert qpi_color_to_rgba(color) == pytest.approx(expected)
