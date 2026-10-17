import numpy as np

from run_benchmark_v2_caffenet_joint_prf import (
    build_joint_prf_multiscale_banks,
)


def synthetic_prf():
    return {
        "x_degrees": np.array([-2.2, -2.0, -1.8, 1.8, 2.0, 2.2]),
        "y_degrees": np.array([1.1, 1.0, 0.9, -0.9, -1.0, -1.1]),
        "size": np.array([0.6, 0.8, 1.0, 0.7, 0.9, 1.1]),
        "r2": np.ones(6),
    }


def test_joint_prf_bank_has_cluster_major_multiscale_candidates():
    prf = synthetic_prf()
    reliable = np.ones(6, dtype=bool)
    banks, assignments, templates, clusters, scales, parameters = (
        build_joint_prf_multiscale_banks(
            prf,
            reliable,
            template_count=2,
            scale_multipliers=(0.5, 1.0, 2.0),
            spatial_sizes=(13,),
            cluster_grid=7,
        )
    )

    assert set(banks) == {13}
    assert banks[13].shape == (6, 13, 13)
    assert assignments.shape == (6,)
    assert templates.shape == (2, 49)
    assert parameters.shape == (2, 3)
    np.testing.assert_array_equal(clusters, [0, 0, 0, 1, 1, 1])
    np.testing.assert_allclose(scales, [0.5, 1.0, 2.0, 0.5, 1.0, 2.0])
    np.testing.assert_allclose(banks[13].sum(axis=(1, 2)), 1.0, atol=2e-7)
    assert not np.allclose(banks[13][0], banks[13][2])


def test_joint_prf_bank_is_deterministic():
    prf = synthetic_prf()
    reliable = np.ones(6, dtype=bool)
    first = build_joint_prf_multiscale_banks(
        prf,
        reliable,
        template_count=2,
        scale_multipliers=(1.0,),
        spatial_sizes=(7,),
        cluster_grid=7,
        cluster_seed=13,
    )
    second = build_joint_prf_multiscale_banks(
        prf,
        reliable,
        template_count=2,
        scale_multipliers=(1.0,),
        spatial_sizes=(7,),
        cluster_grid=7,
        cluster_seed=13,
    )
    for left, right in zip(first[1:], second[1:]):
        np.testing.assert_allclose(left, right)
    np.testing.assert_allclose(first[0][7], second[0][7])


def test_joint_prf_bank_rejects_nonpositive_scales():
    try:
        build_joint_prf_multiscale_banks(
            synthetic_prf(),
            np.ones(6, dtype=bool),
            template_count=2,
            scale_multipliers=(0.0, 1.0),
            spatial_sizes=(7,),
        )
    except ValueError as error:
        assert "positive" in str(error)
    else:
        raise AssertionError("A zero scale multiplier was accepted")
