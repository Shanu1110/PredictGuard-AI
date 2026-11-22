
import numpy as np
import pandas as pd
import pytest

from src.features import prepare_features


@pytest.fixture
def sample_machine():
    return pd.DataFrame([{
        "Type": "L",
        "Air temperature [K]": 298.1,
        "Process temperature [K]": 308.6,
        "Rotational speed [rpm]": 1500,
        "Torque [Nm]": 40.0,
        "Tool wear [min]": 200,
    }])


def test_mechanical_power(sample_machine):
    result = prepare_features(sample_machine)

    expected = 2 * np.pi * 1500 * 40 / 60

    assert result["Mechanical_power_W"].iloc[0] == (
        pytest.approx(expected)
    )


def test_temperature_difference(sample_machine):
    result = prepare_features(sample_machine)

    assert (
        result["Temperature_difference_K"].iloc[0]
        == pytest.approx(10.5)
    )


def test_wear_torque_interaction(sample_machine):
    result = prepare_features(sample_machine)

    assert (
        result["Wear_torque_interaction"].iloc[0]
        == pytest.approx(8000)
    )


def test_original_feature_names_preserved(
    sample_machine,
):
    result = prepare_features(sample_machine)

    assert "Torque [Nm]" in result.columns
    assert "Rotational speed [rpm]" in result.columns
    assert "Mechanical_power_W" in result.columns


def test_missing_feature_rejected(sample_machine):
    bad_data = sample_machine.drop(
        columns=["Torque [Nm]"]
    )

    with pytest.raises(ValueError):
        prepare_features(bad_data)


def test_no_nulls_after_transformation(sample_machine):
    result = prepare_features(sample_machine)

    assert not result.isnull().any().any()
