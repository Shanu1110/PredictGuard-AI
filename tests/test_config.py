
import pytest
from pydantic import ValidationError

from api.config import Settings


def test_default_settings():
    settings = Settings(
        _env_file=None,
        environment="development",
        max_batch_size=100,
    )

    assert settings.environment == "development"
    assert settings.max_batch_size == 100


def test_invalid_batch_size():
    with pytest.raises(ValidationError):
        Settings(
            _env_file=None,
            max_batch_size=0,
        )


def test_invalid_environment():
    with pytest.raises(ValidationError):
        Settings(
            _env_file=None,
            environment="invalid",
        )
