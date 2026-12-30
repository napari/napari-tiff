from pathlib import Path

import numpy as np
import pytest
import dask.array as da
import tifffile
import yaml
from tifffile import TIFF

import pint
from napari.layers import Image
from napari.components import ViewerModel
from napari.types import LayerDataTuple
from numpy.testing import assert_array_equal
from pint.testing import assert_allclose

from napari_tiff import napari_get_reader
from base_data import (
    example_data_filepath,
    example_data_imagej,
    example_data_multiresolution,
    example_data_ometiff,
    example_data_shaped_singleton,
    example_data_tiff,
    example_data_zipped_filepath,
)
from napari_tiff.napari_tiff_reader import (
    imagecodecs_reader,
    tifffile_reader,
    zip_reader,
    reader_function,
)


def assert_units_allclose(first, second, msg: str | None = None) -> None:
    for f, s in zip(first, second):
        pint.testing.assert_allclose(f, s, msg=msg)

def add_images_to_viewer(viewer: ViewerModel, layer_data_list: list[LayerDataTuple]) -> None:
    for layer_data in layer_data_list:
        viewer.add_image(layer_data[0], **layer_data[1])

def test_get_reader_pass():
    """Test None is returned if file format is not recognized."""
    reader = napari_get_reader("fake.file")
    assert reader is None

# Extensions already covered by the other reader tests in this file.
ALREADY_COVERED_EXTENSIONS = {"tif", "tiff", "ome.tif"}


@pytest.mark.parametrize(
    "extension",
    sorted(set(TIFF.FILE_EXTENSIONS) - ALREADY_COVERED_EXTENSIONS),
)
def test_reader_recognized_extensions(tmp_path, extension):
    """Test every other tifffile-recognized extension is read back.

    A plain TIFF payload is written under each extension (several of
    these formats, e.g. SVS and NDPI, cannot be written by tifffile),
    which exercises the extension dispatch in ``napari_get_reader``
    and the read-back of the data for each recognized format.
    """
    original_data = np.arange(100, dtype=np.uint8).reshape(10, 10)
    filepath = str(tmp_path / f"example_data.{extension}")
    tifffile.imwrite(filepath, original_data)

    reader = napari_get_reader(filepath)
    assert reader is reader_function

    layer_data_list = reader(filepath)
    assert isinstance(layer_data_list, list) and len(layer_data_list) > 0
    assert_array_equal(layer_data_list[0][0], original_data)


def test_manifest_covers_recognized_extensions():
    """Test the plugin manifest lists every tifffile-recognized extension."""
    manifest_path = (
        Path(__file__).parent.parent / "src" / "napari_tiff" / "napari.yaml"
    )
    manifest = yaml.safe_load(manifest_path.read_text())
    patterns = manifest["contributions"]["readers"][0]["filename_patterns"]
    manifest_extensions = {pattern.removeprefix("*.") for pattern in patterns}

    assert set(TIFF.FILE_EXTENSIONS) <= manifest_extensions


@pytest.mark.parametrize(
    "data_fixture, original_data",
    [
        (example_data_filepath, np.random.random((20, 20))),
        (example_data_zipped_filepath, np.random.random((20, 20))),
    ],
)
def test_reader(tmp_path, data_fixture, original_data):
    """Test tiff reader with example data filepaths."""

    my_test_file = data_fixture(tmp_path, original_data)

    # try to read it back in
    reader = napari_get_reader(my_test_file)
    assert callable(reader)

    # make sure we're delivering the right format
    layer_data_list = reader(my_test_file)
    assert isinstance(layer_data_list, list) and len(layer_data_list) > 0
    layer_data_tuple = layer_data_list[0]
    assert isinstance(layer_data_tuple, tuple) and len(layer_data_tuple) > 0

    # make sure it's the same as it started
    if data_fixture == example_data_zipped_filepath:  # zipfile has unsqueezed dimension
        np.testing.assert_allclose(original_data, layer_data_tuple[0][0])
    else:
        np.testing.assert_allclose(original_data, layer_data_tuple[0])


@pytest.mark.parametrize(
    "reader, data_fixture, original_data",
    [
        (imagecodecs_reader, example_data_filepath, np.random.random((20, 20))),
        (
            tifffile_reader,
            example_data_imagej,
            np.random.randint(0, 255, size=(20, 20)).astype(np.uint8),
        ),
        (
            tifffile_reader,
            example_data_tiff,
            np.random.randint(0, 255, size=(20, 20)).astype(np.uint8),
        ),
        (
            tifffile_reader,
            example_data_ometiff,
            np.random.randint(0, 255, size=(20, 20)).astype(np.uint8),
        ),
        (zip_reader, example_data_zipped_filepath, np.random.random((20, 20))),
    ],
)
def test_all_readers(reader, data_fixture, original_data, tmp_path):
    """Test each individual reader."""
    assert callable(reader)

    test_data = data_fixture(tmp_path, original_data)

    # make sure we're delivering the right format
    layer_data_list = reader(test_data)
    assert isinstance(layer_data_list, list) and len(layer_data_list) > 0
    layer_data_tuple = layer_data_list[0]
    assert isinstance(layer_data_tuple, tuple) and len(layer_data_tuple) > 0

    # make sure it's the same as it started
    if data_fixture == example_data_zipped_filepath:  # zipfile has unsqueezed dimension
        np.testing.assert_allclose(original_data, layer_data_tuple[0][0])
    else:
        np.testing.assert_allclose(original_data, layer_data_tuple[0])


def test_multiresolution_image(example_data_multiresolution):
    """Test opening a multi-resolution image."""
    assert example_data_multiresolution.series[0].is_pyramidal
    layer_data_list = tifffile_reader(example_data_multiresolution)
    layer_data_tuple = layer_data_list[0]
    layer_data = layer_data_tuple[0]
    assert len(layer_data) == 3
    assert layer_data[0].shape == (16, 512, 512, 3)
    assert layer_data[1].shape == (16, 256, 256, 3)
    assert layer_data[2].shape == (16, 128, 128, 3)
    assert all([isinstance(level, da.core.Array) for level in layer_data])


def test_shaped_singleton_image(example_data_shaped_singleton):
    """Test a plain, 'shaped' tiff with a leading singleton dimension.

    Regression test for the recorded 5D shape ``[1, 2, 14, 32, 32]``. Data and
    metadata must both come from ``series[0]`` so their dimensionality agrees,
    otherwise adding the layer to a viewer raises
    ``ValueError: units=... must have length ndim=...``.

    The assertions are deliberately version-agnostic: tifffile >=2026.5.2
    squeezes the leading singleton in the series view (data is 4D), while older
    versions keep it (data is 5D). Either way, data and metadata must match.
    """
    tif = example_data_shaped_singleton

    layer_data_list = tifffile_reader(tif)
    data, kwargs, _ = layer_data_list[0]

    # data always comes from series[0]
    assert data.shape == tif.series[0].shape

    # scale and units must match the data dimensionality
    assert len(kwargs["scale"]) == data.ndim
    assert len(kwargs["units"]) == data.ndim

    # the actual failure mode was on layer creation
    viewer = ViewerModel()
    add_images_to_viewer(viewer, layer_data_list)
    assert len(viewer.layers) == 1
    assert viewer.layers[0].ndim == data.ndim


@pytest.mark.parametrize("file_name", ['test_imagej.tiff', 'test_ome.tiff', 'test_imagej_with_time.tiff', 'test_imagej_greyscale.tiff', 'test_ome_with_time.tiff'])
def test_read_tiff_metadata_colormap(data_dir, file_name):
    """Test opening an ImageJ tiff."""
    viewer = ViewerModel()
    layer_data_list = reader_function(data_dir / file_name)
    add_images_to_viewer(viewer, layer_data_list)
    assert len(viewer.layers) == 2
    assert isinstance(viewer.layers[0], Image)
    if file_name == 'test_imagej_greyscale.tiff':
        # from issue #66 https://github.com/napari/napari-tiff/issues/66
        assert_array_equal(viewer.layers[0].colormap.colors[-1], (1, 1, 1, 1))
        assert_array_equal(viewer.layers[1].colormap.colors[-1], (1, 1, 1, 1))
    else:
        assert_array_equal(viewer.layers[0].colormap.colors[-1], (1, 0, 0, 1))
        assert_array_equal(viewer.layers[1].colormap.colors[-1], (0, 0, 1, 1))

@pytest.mark.parametrize("file_name", ['test_imagej.tiff', 'test_ome.tiff'])
def test_read_tiff_metadata_units(data_dir, file_name):
    viewer = ViewerModel()
    layer_data_list = reader_function(data_dir / file_name)
    add_images_to_viewer(viewer, layer_data_list)
    nm = pint.get_application_registry()['nm']
    layer_scale = [x*y for x, y in zip(viewer.layers[0].scale, viewer.layers[0].units)]
    assert_units_allclose(layer_scale, [210 * nm, 77.5224855 * nm, 77.5224855 * nm])


@pytest.mark.parametrize("file_name", ['test_imagej_with_time.tiff', 'test_ome_with_time.tiff'])
def test_read_tiff_metadata_units_with_time(data_dir, file_name):
    viewer = ViewerModel()
    layer_data_list = reader_function(data_dir / file_name)
    add_images_to_viewer(viewer, layer_data_list)
    nm = pint.get_application_registry()['nm']
    s = pint.get_application_registry()['s']
    layer_scale = [x*y for x, y in zip(viewer.layers[0].scale[1:], viewer.layers[0].units[1:])]
    pint.testing.assert_equal(viewer.layers[0].scale[0] * viewer.layers[0].units[0], 5 * s)
    assert_units_allclose(layer_scale, [77.5224855 * nm, 77.5224855 * nm])
