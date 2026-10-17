from pathlib import Path

import numpy as np

from reproduce_benchmark_v2_controls import routing_for_control
from reproduce_benchmark_v2_prf import (
    adaptive_selection_split,
    fit_fixed_subject,
    save_npz_atomic,
)
from reproduce_learned_spatial_assignment import generic_grid_template_weights


def test_adaptive_selection_stays_within_outer_training():
    outer = np.arange(8500, dtype=np.int64) * 2
    heldout = np.arange(1, 3000, 2, dtype=np.int64)
    inner_fit, inner_validation = adaptive_selection_split(outer)

    assert inner_fit.size == 7225
    assert inner_validation.size == 1275
    assert np.intersect1d(inner_fit, inner_validation).size == 0
    assert np.intersect1d(inner_fit, heldout).size == 0
    assert np.intersect1d(inner_validation, heldout).size == 0
    np.testing.assert_array_equal(
        np.sort(np.concatenate([inner_fit, inner_validation])), np.sort(outer)
    )


def test_control_routing_preserves_intended_capacity():
    assignments = np.repeat(np.arange(16, dtype=np.int16), np.arange(1, 17))
    template_weights = generic_grid_template_weights(0.75)

    uniform_assignments, uniform_weights = routing_for_control(
        "uniform", assignments, template_weights, "lh"
    )
    assert uniform_weights.shape == (1, 49)
    assert np.allclose(uniform_weights, 1 / 49)
    assert np.all(uniform_assignments == 0)

    shuffled, shuffled_weights = routing_for_control(
        "shuffled", assignments, template_weights, "lh"
    )
    np.testing.assert_array_equal(shuffled_weights, template_weights)
    np.testing.assert_array_equal(
        np.bincount(shuffled, minlength=16),
        np.bincount(assignments, minlength=16),
    )
    assert not np.array_equal(shuffled, assignments)


def test_atomic_checkpoint_replaces_complete_archive(tmp_path: Path):
    destination = tmp_path / "progress.npz"
    save_npz_atomic(destination, completed=np.array([True, False]))
    save_npz_atomic(destination, completed=np.array([True, True]))

    with np.load(destination) as checkpoint:
        np.testing.assert_array_equal(checkpoint["completed"], [True, True])
    assert not destination.with_suffix(".tmp.npz").exists()


def test_fixed_runner_does_not_depend_on_candidate_bank():
    assert "candidate_bank" not in fit_fixed_subject.__code__.co_names
