from __future__ import annotations

import numpy as np

from things_fmri1_benchmark import (
    EXPECTED_VOLUME_X_SIZES,
    EXPECTED_VOXEL_ROWS,
    hemisphere_from_voxel_x,
    polar_to_xy,
)


def test_official_voxel_row_counts_cover_all_subjects() -> None:
    assert EXPECTED_VOXEL_ROWS == {
        "sub-01": 211339,
        "sub-02": 226950,
        "sub-03": 189164,
    }
    assert EXPECTED_VOLUME_X_SIZES == {"sub-01": 72, "sub-02": 72, "sub-03": 71}


def test_official_polar_angle_convention_maps_cardinal_directions() -> None:
    eccentricity = np.ones(4)
    x, y = polar_to_xy(eccentricity, np.asarray([0.0, 90.0, 180.0, -90.0]))
    np.testing.assert_allclose(x, [1.0, 0.0, -1.0, 0.0], atol=1e-6)
    np.testing.assert_allclose(y, [0.0, 1.0, 0.0, -1.0], atol=1e-6)


def test_sub01_anatomical_midline_assignment() -> None:
    hemisphere = hemisphere_from_voxel_x(np.asarray([0, 35, 36, 71]))
    np.testing.assert_array_equal(hemisphere, [0, 0, 1, 1])


def test_dynamic_anatomical_midline_assignment() -> None:
    hemisphere = hemisphere_from_voxel_x(
        np.asarray([0, 39, 40, 79]), volume_x_size=80
    )
    np.testing.assert_array_equal(hemisphere, [0, 0, 1, 1])


def test_odd_width_anatomical_midline_assignment() -> None:
    hemisphere = hemisphere_from_voxel_x(
        np.asarray([0, 35, 36, 70]), volume_x_size=71
    )
    np.testing.assert_array_equal(hemisphere, [0, 0, 1, 1])


def test_sub01_anatomical_coordinate_bounds_are_checked() -> None:
    for invalid in (-1, 72):
        try:
            hemisphere_from_voxel_x(np.asarray([invalid]))
        except ValueError:
            pass
        else:
            raise AssertionError("Expected out-of-volume voxel_x to fail")
