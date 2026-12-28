"""Unit tests for RangerPermissionProvider (mocked Ranger Admin HTTP)."""

from __future__ import annotations

import io
import json
import urllib.error
from configparser import ConfigParser
from unittest import mock

import pytest

from mlflow.exceptions import MlflowException
from mlflow.server.auth.permissions import EDIT, MANAGE, NO_PERMISSIONS, READ, USE
from mlflow.server.auth.ranger_provider import RangerAdminClient, RangerPermissionProvider


def _config(**overrides) -> ConfigParser:
    cfg = ConfigParser()
    cfg.add_section("mlflow")
    base = {
        "ranger.admin.urls": "https://ranger.example.com:6182",
        "ranger.service.name": "cl1_mlflow",
        "ranger.admin.auth.type": "basic",
        "ranger.admin.username": "mlflow",
        "ranger.admin.password": "secret",
        "ranger.cache.ttl.seconds": "60",
        "ranger.cache.version.refresh.seconds": "60",
        "ranger.cache.stale.on.error": "true",
        "ranger.batch.size": "100",
    }
    base.update({k: str(v) for k, v in overrides.items()})
    for k, v in base.items():
        cfg.set("mlflow", k, v)
    return cfg


@pytest.fixture
def provider():
    p = RangerPermissionProvider()
    p.initialize(_config())
    return p


def test_manages_roles_externally(provider):
    assert provider.manages_roles_externally is True


def test_client_builds_basic_auth_header():
    client = RangerAdminClient(
        ["https://ranger.example.com:6182"],
        "cl1_mlflow",
        auth_type="basic",
        username="u",
        password="p",
    )
    headers = client._auth_headers()
    assert headers["Authorization"].startswith("Basic ")


def test_get_permission_probes_highest_access(provider):
    # manage denied, edit allowed -> EDIT
    def fake_check(body):
        access = body["accessType"]
        allowed = access in {"edit", "use", "read"}
        return {
            "policyVersion": 1,
            "results": [{"id": "0", "allowed": allowed, "policyId": 2, "audited": False}],
        }

    with mock.patch.object(provider._client, "check_access", side_effect=fake_check) as m, mock.patch.object(
        provider._client, "policy_version", return_value={"policyVersion": 1, "userStoreVersion": 1}
    ):
        perm = provider.get_permission("alice", "experiment", "/prod/x", "finance", audit=False)
    assert perm == EDIT
    # manage + edit probes (and no audit re-check because audit=False)
    assert [c.args[0]["accessType"] for c in m.call_args_list] == ["manage", "edit"]


def test_get_permission_returns_no_permissions_when_all_denied():
    provider = RangerPermissionProvider()
    provider.initialize(_config())
    with mock.patch.object(
        provider._client,
        "check_access",
        return_value={"policyVersion": 1, "results": [{"id": "0", "allowed": False}]},
    ), mock.patch.object(
        provider._client, "policy_version", return_value={"policyVersion": 1}
    ):
        perm = provider.get_permission("alice", "experiment", "/prod/x", "finance", audit=False)
    assert perm == NO_PERMISSIONS


def test_make_read_predicate_and_filter_workspaces(provider):
    def fake_check(body):
        results = []
        for item in body["items"]:
            resource = item["resource"]
            allowed = resource.get("experiment", resource["workspace"]) in {"finance", "exp-1"}
            results.append({"id": item["id"], "allowed": allowed})
        return {"policyVersion": 3, "results": results}

    with mock.patch.object(provider._client, "check_access", side_effect=fake_check), mock.patch.object(
        provider._client, "policy_version", return_value={"policyVersion": 3}
    ):
        pred = provider.make_read_predicate("alice", "experiment", "finance")
        assert pred("exp-1") is True
        assert pred("exp-2") is False
        allowed = provider.filter_accessible_workspaces("alice", ["finance", "hr", "ops"])
        assert allowed == {"finance"}


def test_decision_cache_hit_avoids_second_roundtrip(provider):
    calls = {"n": 0}

    def fake_check(body):
        calls["n"] += 1
        return {
            "policyVersion": 1,
            "userStoreVersion": 1,
            "results": [{"id": "0", "allowed": True}],
        }

    with mock.patch.object(provider._client, "check_access", side_effect=fake_check), mock.patch.object(
        provider._client,
        "policy_version",
        return_value={"policyVersion": 1, "userStoreVersion": 1},
    ):
        assert provider._is_allowed(
            username="alice",
            access_type="read",
            resource={"workspace": "finance", "experiment": "/a"},
            action=None,
            client_ip=None,
            audit=False,
        )
        assert provider._is_allowed(
            username="alice",
            access_type="read",
            resource={"workspace": "finance", "experiment": "/a"},
            action=None,
            client_ip=None,
            audit=False,
        )
    assert calls["n"] == 1


def test_stale_on_error_serves_cached_decision(provider):
    responses = iter(
        [
            {
                "policyVersion": 1,
                "userStoreVersion": 1,
                "results": [{"id": "0", "allowed": True}],
            },
            RuntimeError("ranger down"),
        ]
    )

    def fake_check(_body):
        item = next(responses)
        if isinstance(item, Exception):
            raise item
        return item

    with mock.patch.object(provider._client, "check_access", side_effect=fake_check), mock.patch.object(
        provider._client,
        "policy_version",
        return_value={"policyVersion": 1, "userStoreVersion": 1},
    ):
        resource = {"workspace": "finance", "experiment": "/a"}
        assert provider._is_allowed(
            username="alice",
            access_type="read",
            resource=resource,
            action=None,
            client_ip=None,
            audit=False,
        )
        # Second call raises; stale cache should still allow.
        assert provider._is_allowed(
            username="alice",
            access_type="read",
            resource=resource,
            action=None,
            client_ip=None,
            audit=False,
        )


def test_policy_version_change_clears_cache(provider):
    with mock.patch.object(
        provider._client,
        "check_access",
        return_value={
            "policyVersion": 1,
            "userStoreVersion": 1,
            "results": [{"id": "0", "allowed": True}],
        },
    ), mock.patch.object(
        provider._client,
        "policy_version",
        return_value={"policyVersion": 1, "userStoreVersion": 1},
    ):
        provider._is_allowed(
            username="alice",
            access_type="read",
            resource={"workspace": "ws", "experiment": "e"},
            action=None,
            client_ip=None,
            audit=False,
        )
        assert len(provider._decision_cache) == 1
        provider._remember_versions({"policyVersion": 2, "userStoreVersion": 1})
        assert len(provider._decision_cache) == 0


def test_build_resource_for_workspace_only(provider):
    assert provider._build_resource("workspace", "*", "finance") == {"workspace": "finance"}


def test_ha_failover_to_second_url():
    client = RangerAdminClient(
        ["https://dead.example.com:6182", "https://live.example.com:6182"],
        "cl1_mlflow",
        auth_type="basic",
        username="u",
        password="p",
    )
    payloads = {"https://live.example.com:6182/service/plugins/access/check/cl1_mlflow": {"results": []}}

    def fake_urlopen(req, timeout=None, context=None):
        url = req.full_url
        if "dead.example.com" in url:
            raise OSError("connection refused")

        class Resp:
            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def read(self):
                return json.dumps(payloads[url]).encode("utf-8")

        return Resp()

    with mock.patch("urllib.request.urlopen", side_effect=fake_urlopen):
        assert client.check_access({"user": "alice", "accessType": "read", "items": []}) == {
            "results": []
        }


@pytest.mark.parametrize(
    ("status", "expected"),
    [
        (401, "UNAUTHENTICATED"),
        (403, "PERMISSION_DENIED"),
        (404, "INVALID_PARAMETER_VALUE"),
        (500, "INVALID_PARAMETER_VALUE"),
    ],
)
def test_http_error_status_maps_to_error_code(status, expected):
    url = "https://ranger.example.com:6182"
    client = RangerAdminClient([url], "cl1_mlflow", username="u", password="p")
    error = urllib.error.HTTPError(url, status, "error", hdrs=None, fp=io.BytesIO(b"detail"))
    with (
        mock.patch("urllib.request.urlopen", side_effect=error),
        pytest.raises(MlflowException, match=f"HTTP {status}") as exc_info,
    ):
        client.check_access({"user": "alice", "accessType": "read", "items": []})
    assert exc_info.value.error_code == expected


def test_ssl_ca_cert_loaded_into_ssl_context(tmp_path):
    ca_file = tmp_path / "ranger-ca.pem"
    ca_file.write_text("-----BEGIN CERTIFICATE-----\ndummy\n-----END CERTIFICATE-----\n")

    fake_ctx = mock.MagicMock()
    with mock.patch("ssl.create_default_context", return_value=fake_ctx) as create_ctx:
        provider = RangerPermissionProvider()
        provider.initialize(_config(**{"ranger.admin.ssl.ca.cert": str(ca_file)}))

    create_ctx.assert_called_once_with()
    fake_ctx.load_verify_locations.assert_called_once_with(cafile=str(ca_file))

    captured = {}

    class Resp:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self):
            return b'{"results": []}'

    def fake_urlopen(req, timeout=None, context=None):
        captured["context"] = context
        return Resp()

    with mock.patch("urllib.request.urlopen", side_effect=fake_urlopen):
        provider._client.check_access({"user": "alice", "accessType": "read", "items": []})

    assert captured["context"] is fake_ctx


def test_ssl_insecure_overrides_ca_cert():
    import ssl

    client = RangerAdminClient(
        ["https://ranger.example.com:6182"],
        "cl1_mlflow",
        auth_type="basic",
        username="u",
        password="p",
        insecure=True,
        ca_cert="/nonexistent/ignored-when-insecure.pem",
    )
    assert client._ssl_context is not None
    assert client._ssl_context.verify_mode == ssl.CERT_NONE


def test_can_create_in_workspace_evaluates_default_workspace_when_workspaces_disabled(
    provider, monkeypatch
):
    from mlflow.environment_variables import MLFLOW_ENABLE_WORKSPACES

    monkeypatch.delenv(MLFLOW_ENABLE_WORKSPACES.name, raising=False)

    captured_bodies = []

    def fake_check(body):
        captured_bodies.append(body)
        return {
            "policyVersion": 1,
            "userStoreVersion": 1,
            "results": [{"id": "0", "allowed": False, "policyId": 9, "audited": True}],
        }

    with mock.patch.object(provider._client, "check_access", side_effect=fake_check), mock.patch.object(
        provider._client, "policy_version", return_value={"policyVersion": 1, "userStoreVersion": 1}
    ):
        assert provider.can_create_in_workspace("alice", "") is False

    assert len(captured_bodies) == 1
    assert captured_bodies[0]["user"] == "alice"
    assert captured_bodies[0]["accessType"] == "use"
    assert captured_bodies[0]["audit"] is True
    assert captured_bodies[0]["items"] == [{"id": "0", "resource": {"workspace": "default"}}]


def test_validate_can_create_blocked_by_ranger_deny_when_workspaces_disabled(
    provider, monkeypatch
):
    from types import SimpleNamespace

    from mlflow.environment_variables import MLFLOW_ENABLE_WORKSPACES
    from mlflow.server import auth as auth_module

    monkeypatch.delenv(MLFLOW_ENABLE_WORKSPACES.name, raising=False)
    monkeypatch.setattr(auth_module, "permission_provider", provider)
    monkeypatch.setattr(
        auth_module, "authenticate_request", lambda: SimpleNamespace(username="alice")
    )

    captured_bodies = []

    def deny_check(body):
        captured_bodies.append(body)
        return {
            "policyVersion": 1,
            "userStoreVersion": 1,
            "results": [{"id": "0", "allowed": False, "policyId": 10, "audited": True}],
        }

    with mock.patch.object(provider._client, "check_access", side_effect=deny_check), mock.patch.object(
        provider._client, "policy_version", return_value={"policyVersion": 1, "userStoreVersion": 1}
    ):
        assert auth_module.validate_can_create_experiment() is False
        assert auth_module.validate_can_create_registered_model() is False
        assert auth_module.validate_can_create_mcp_server("alice") is False

    assert len(captured_bodies) == 3
    for body in captured_bodies:
        assert body["accessType"] == "use"
        assert body["items"] == [{"id": "0", "resource": {"workspace": "default"}}]

    provider._decision_cache.clear()
    with mock.patch.object(
        provider._client,
        "check_access",
        return_value={
            "policyVersion": 2,
            "userStoreVersion": 1,
            "results": [{"id": "0", "allowed": True, "policyId": 11, "audited": True}],
        },
    ), mock.patch.object(
        provider._client, "policy_version", return_value={"policyVersion": 2, "userStoreVersion": 1}
    ):
        assert auth_module.validate_can_create_experiment() is True
        assert auth_module.validate_can_create_registered_model() is True


