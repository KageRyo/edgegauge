import numpy as np
import pytest

from edgegauge import inputs
from edgegauge.errors import EdgeGaugeError
from edgegauge.schemas import TensorSpec

IMAGE = [TensorSpec(name="image", dtype="float32", shape=["N", 3, 8, 8])]
TEXT = [
    TensorSpec(name="ids", dtype="int64", shape=["batch", "sequence"]),
    TensorSpec(name="mask", dtype="bool", shape=["batch", "sequence"]),
]
FIXED = [TensorSpec(name="x", dtype="uint8", shape=[2, 5])]


def code(call, *args, **kwargs):
    with pytest.raises(EdgeGaugeError) as caught:
        call(*args, **kwargs)
    return caught.value.code


def batches(specs, seed, dims=None, batch=2, ranges=None):
    shapes = inputs.resolve_shapes(specs, dims or {}, batch)
    return [
        inputs.make_batch(specs, shapes, seed=seed, index=i, ranges=ranges or {}) for i in range(3)
    ]


def test_batch_size_fills_the_first_axis_everywhere():
    assert inputs.resolve_shapes(TEXT, {"sequence": 7}, 3) == [(3, 7), (3, 7)]


def test_other_dynamic_dimensions_must_be_chosen():
    with pytest.raises(EdgeGaugeError) as caught:
        inputs.resolve_shapes(TEXT, {}, 1)
    assert caught.value.code == "dimension_required"
    assert caught.value.details == {"dims": ["sequence"]}


def test_wrong_dimension_settings_are_refused():
    assert code(inputs.resolve_shapes, IMAGE, {"width": 3}, 1) == "unknown_dimension"
    assert code(inputs.resolve_shapes, IMAGE, {"N": 3}, 1) == "batch_dimension"
    assert code(inputs.resolve_shapes, FIXED, {}, 4) == "fixed_batch"


def test_a_fixed_input_keeps_its_shape_whatever_counts_as_an_item():
    assert inputs.resolve_shapes(FIXED, {}, 1) == inputs.resolve_shapes(FIXED, {}, 2) == [(2, 5)]


def test_same_seed_gives_the_same_bytes_and_another_seed_does_not():
    first, again, other = (inputs.digest(batches(IMAGE, seed)) for seed in (1, 1, 2))
    assert first == again != other


def test_batches_in_a_pool_differ():
    a, b, _ = batches(IMAGE, 1)
    assert not np.array_equal(a["image"], b["image"])


def test_digest_ignores_names_but_not_shapes():
    renamed = [TensorSpec(name="pixels", dtype="float32", shape=["N", 3, 8, 8])]
    reshaped = [TensorSpec(name="image", dtype="float32", shape=["N", 8, 3, 8])]
    assert inputs.digest(batches(IMAGE, 1)) == inputs.digest(batches(renamed, 1))
    assert inputs.digest(batches(IMAGE, 1)) != inputs.digest(batches(reshaped, 1))


@pytest.mark.parametrize("dtype", sorted(inputs.SUPPORTED_DTYPES))
def test_every_supported_type_can_be_generated(dtype):
    specs = [
        TensorSpec(name="x", dtype=dtype, shape=["N", 3]),
        TensorSpec(name="s", dtype=dtype, shape=[]),
    ]
    made = batches(specs, 1)[0]
    assert made["x"].dtype == made["s"].dtype == np.dtype(dtype)
    assert (made["x"].shape, made["s"].shape) == ((2, 3), ())


def test_wide_integers_stay_valid_as_ids_unless_a_range_is_given():
    assert batches(TEXT, 1, {"sequence": 200})[0]["ids"].max() == 1
    wide = batches(TEXT, 1, {"sequence": 200}, ranges={"ids": (0, 30_000)})[0]["ids"]
    assert 1000 < wide.max() < 30_000


def test_ranges_are_checked_against_the_input():
    assert code(inputs.check_ranges, TEXT, {"other": (0, 1)}) == "unknown_input"
    assert code(inputs.check_ranges, FIXED, {"x": (0, 300)}) == "invalid_range"
    assert code(inputs.check_ranges, FIXED, {"x": (0.5, 3)}) == "invalid_range"
    assert code(inputs.check_ranges, FIXED, {"x": (5, 1)}) == "invalid_range"
    assert code(inputs.check_ranges, IMAGE, {"image": (0, 1e300)}) == "invalid_range"
    inputs.check_ranges(FIXED, {"x": (0, 256)})
