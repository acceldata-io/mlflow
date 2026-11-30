from mlflow.server.auth.permission_provider import (
    DEFAULT_PERMISSION_PROVIDER,
    SqlAlchemyPermissionProvider,
    load_permission_provider,
)
from mlflow.server.auth.ranger_provider import RangerPermissionProvider


def test_default_provider_spec_loads_sqlalchemy():
    provider = load_permission_provider(DEFAULT_PERMISSION_PROVIDER)
    assert isinstance(provider, SqlAlchemyPermissionProvider)
    assert provider.manages_roles_externally is False


def test_ranger_provider_spec_loads():
    provider = load_permission_provider(
        "mlflow.server.auth.ranger_provider:RangerPermissionProvider"
    )
    assert isinstance(provider, RangerPermissionProvider)
    assert provider.manages_roles_externally is True


def test_invalid_provider_spec_raises():
    try:
        load_permission_provider("not_a_valid_spec")
        raise AssertionError("expected ValueError")
    except ValueError:
        pass
