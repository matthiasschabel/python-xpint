"""Standalone proposed regression tests for xpint at 24cfecc. Expect failures there."""

import pickle

import numpy as np
import pytest

import xpint


@pytest.fixture
def reg() -> xpint.SemanticRegistry:
    return xpint.SemanticRegistry()


def test_failed_fill_preserves_units(reg: xpint.SemanticRegistry) -> None:
    q = reg.Quantity(np.array([1, 2], dtype=np.int64), "J", kind="Energy")
    q.magnitude.setflags(write=False)
    with pytest.raises(ValueError, match="read-only"):
        q.fill(reg.Quantity(3, "kJ", kind="Energy"))
    assert q.units == reg.J
    np.testing.assert_array_equal(q.to("J").magnitude, [1, 2])


def test_fill_checks_ownership(reg: xpint.SemanticRegistry) -> None:
    other = xpint.SemanticRegistry()
    reg.define("spanlength = 2 * meter")
    other.define("spanlength = 3 * meter")
    q = reg.Quantity(np.array([1, 2], dtype=np.int64), "m")
    with pytest.raises(ValueError, match="registr"):
        q.fill(other.Quantity(1, "spanlength"))
    assert q.units == reg.m
    np.testing.assert_array_equal(q.magnitude, [1, 2])


def test_affine_result_factors_follow_output_scale(reg: xpint.SemanticRegistry) -> None:
    delta = reg.Quantity(9, "delta_degF[bath]")
    point = reg.Quantity(300, "K[bath]", kind="Temperature")
    result = delta + point
    # One linear scale conversion. Allow for roundoff in Fahrenheit's scale.
    assert result.m_as("K[bath]") == pytest.approx(305, abs=1e-12, rel=0)
    assert str(result.units) == str((point + delta).units)
    assert reg.Unit(str(result.units)) == result.units


def test_affine_subtraction_can_be_labeled(reg: xpint.SemanticRegistry) -> None:
    delta = reg.Quantity(20, "degC") - reg.Quantity(10, "degC")
    assert str(delta.with_designation("bath").units) == str(reg.delta_degC["bath"])


def test_masked_affine_assignment(reg: xpint.SemanticRegistry) -> None:
    x = reg.Quantity(np.ma.array([10, 20], mask=[False, False], dtype=np.float64), "degC")
    y = reg.Quantity(np.ma.array([1, 2], mask=[False, True], dtype=np.float64), "delta_degC")
    expected = x + y
    x += y
    np.testing.assert_array_equal(x.magnitude.mask, expected.magnitude.mask)


def test_context_extraction_needs_explicit_designation(reg: xpint.SemanticRegistry) -> None:
    q = reg.Quantity(500, "nm[light]")
    with reg.context("sp"):
        assert q.to("Hz").has_designation
        with pytest.raises(TypeError, match="designation"):
            q.m_as("Hz")


@pytest.mark.parametrize("unit_only", [False, True])
def test_pickle_preserves_physical_power(unit_only: bool) -> None:
    reg = xpint.get_application_registry()
    q = reg.Quantity(27, "m[x]") ** (1 / 3)
    value = q.units if unit_only else q
    restored = pickle.loads(pickle.dumps(value))
    assert restored.dimensionality == value.dimensionality
    assert restored.designation_signature == value.designation_signature
    assert restored == value


@pytest.mark.parametrize("units, kind", [("J", "Energy"), ("m[x]", None), ("degC", None)])
def test_zeros_like_metadata(reg: xpint.SemanticRegistry, units: str, kind: str | None) -> None:
    x = reg.Quantity(np.array([1, 2], dtype=np.int64), units, kind=kind)
    z = np.zeros_like(x)
    assert isinstance(z, xpint.SemanticQuantity)
    assert z.kind == x.kind and z.units == x.units and z.affine_role == x.affine_role
    assert z.designation_signature == x.designation_signature
    assert z.magnitude.dtype == x.magnitude.dtype
    np.testing.assert_array_equal(z.magnitude, [0, 0])


def test_unit_quantity_equality_both_orders(reg: xpint.SemanticRegistry) -> None:
    quantity = reg.Quantity(1, "m[x]")
    unit = reg.m["x"]
    assert unit == quantity
    assert quantity == unit
    lookup: dict[object, str] = {quantity: "ok"}
    assert lookup[unit] == "ok"


def test_equal_angular_velocities_hash_equally(reg: xpint.SemanticRegistry) -> None:
    x = reg.Quantity(1, "rad/s", kind="AngularVelocity")
    y = x.to("Hz")
    assert x == y and y == x
    assert hash(x) == hash(y)
    assert {x: "ok"}[y] == "ok"


@pytest.mark.parametrize("op", ["stack", "concatenate", "round", "take"])
def test_positional_output_guard(reg: xpint.SemanticRegistry, op: str) -> None:
    x = reg.Quantity(np.array([1, 2], dtype=np.int64), "J", kind="Energy")
    shape = {"stack": (2, 2), "concatenate": (4,)}.get(op, (2,))
    out = np.zeros(shape, dtype=np.int64)
    with pytest.raises(TypeError, match="output"):
        if op == "stack":
            np.stack((x, x), 0, out)
        elif op == "concatenate":
            np.concatenate((x, x), 0, out)
        elif op == "round":
            x.round(0, out)
        else:
            x.take([0, 1], None, out)
    np.testing.assert_array_equal(out, np.zeros_like(out))


def test_offset_assignment_matches_conversion(reg: xpint.SemanticRegistry) -> None:
    x = reg.Quantity(np.array([20], dtype=np.float64), "degC")
    x[0] = reg.Quantity(32, "degF")
    # Near freezing, subtracting the two offsets loses several decimal places.
    np.testing.assert_allclose(x.magnitude, [0], atol=1e-12, rtol=0)


def test_wraps_rejects_designated_argument_string(reg: xpint.SemanticRegistry) -> None:
    with pytest.raises(TypeError, match=r"classified|designat"):
        wrapped = reg.wraps(None, "m[x]")(lambda x: x)
        wrapped(reg.Quantity(1, "m"))
