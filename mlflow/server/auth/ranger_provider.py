"""Ranger-backed PermissionProvider for MLflow Server (zero-sidecar).

Talks to Ranger Admin's in-process access-check REST API:

  POST /service/plugins/access/check/{serviceName}
  GET  /service/plugins/access/policy-version/{serviceName}

Authentication of end-users to MLflow remains pluggable via
``authorization_function`` (Basic DB, LDAP, SPNEGO, or Knox helpers below).
"""

from __future__ import annotations

import base64
import json
import logging
import socket
import ssl
import threading
import time
import urllib.error
import urllib.request
from configparser import ConfigParser
from typing import Any, Callable
from urllib.parse import quote, urlencode

from cachetools import TTLCache
from flask import Request, request
from werkzeug.datastructures import Authorization

from mlflow.exceptions import MlflowException
from mlflow.protos.databricks_pb2 import (
    BAD_REQUEST,
    INVALID_PARAMETER_VALUE,
    PERMISSION_DENIED,
    UNAUTHENTICATED,
    ErrorCode,
)
from mlflow.server.auth.permission_provider import AbstractPermissionProvider
from mlflow.server.auth.permissions import (
    EDIT,
    MANAGE,
    NO_PERMISSIONS,
    READ,
    USE,
    Permission,
)
from mlflow.utils.workspace_utils import DEFAULT_WORKSPACE_NAME

_logger = logging.getLogger(__name__)

_ACCESS_ORDER = ("manage", "edit", "use", "read")
_ACCESS_TO_PERMISSION = {
    "manage": MANAGE,
    "edit": EDIT,
    "use": USE,
    "read": READ,
}

# Resources whose MLflow auth key is an opaque id that Ranger policies address by name.
_ID_TYPED_RESOURCES = frozenset(
    {
        "experiment",
        "gateway_secret",
        "gateway_endpoint",
        "gateway_model_definition",
    }
)


def _cfg_get(section: dict[str, str], key: str, default: str = "") -> str:
    return str(section.get(key, default)).strip()


def _cfg_getbool(section: dict[str, str], key: str, default: bool = False) -> bool:
    raw = _cfg_get(section, key, "true" if default else "false").lower()
    return raw in {"1", "true", "yes", "on"}


def _cfg_getint(section: dict[str, str], key: str, default: int) -> int:
    raw = _cfg_get(section, key, "")
    if not raw:
        return default
    return int(raw)


class RangerAdminClient:
    """Minimal HTTPS client for Ranger Admin access-check endpoints."""

    def __init__(
        self,
        urls: list[str],
        service_name: str,
        *,
        auth_type: str = "basic",
        username: str = "",
        password: str = "",
        connect_timeout: float = 5.0,
        read_timeout: float = 15.0,
        insecure: bool = False,
        ca_cert: str = "",
    ):
        if not urls:
            raise ValueError("ranger.admin.urls must list at least one Ranger Admin URL")
        if not service_name:
            raise ValueError("ranger.service.name is required")
        self._urls = [u.rstrip("/") for u in urls if u.strip()]
        self._service_name = service_name
        self._auth_type = (auth_type or "basic").lower()
        self._username = username
        self._password = password
        self._connect_timeout = connect_timeout
        self._read_timeout = read_timeout
        self._insecure = insecure
        self._ca_cert = (ca_cert or "").strip()
        self._ssl_context = self._build_ssl_context()
        self._url_index = 0
        self._lock = threading.Lock()

    def _build_ssl_context(self) -> ssl.SSLContext | None:
        if self._insecure:
            return ssl._create_unverified_context()  # noqa: S323 - operator opt-in
        if self._ca_cert:
            ctx = ssl.create_default_context()
            ctx.load_verify_locations(cafile=self._ca_cert)
            return ctx
        if any(u.lower().startswith("https:") for u in self._urls):
            return ssl.create_default_context()
        return None

    def check_access(self, body: dict[str, Any]) -> dict[str, Any]:
        path = f"/service/plugins/access/check/{quote(self._service_name, safe='')}"
        return self._request_json("POST", path, body)

    def policy_version(
        self,
        *,
        plugin_id: str | None = None,
        cluster_name: str | None = None,
        last_known_version: int | None = None,
        last_activation_time: int | None = None,
    ) -> dict[str, Any]:
        path = f"/service/plugins/access/policy-version/{quote(self._service_name, safe='')}"
        params = {
            "pluginId": plugin_id,
            "clusterName": cluster_name,
            "lastKnownVersion": str(last_known_version) if last_known_version is not None else None,
            "lastActivationTime": (
                str(last_activation_time) if last_activation_time is not None else None
            ),
        }
        clean_params = {k: v for k, v in params.items() if v is not None and v != ""}
        if clean_params:
            path = f"{path}?{urlencode(clean_params)}"
        return self._request_json("GET", path, None)

    def _request_json(self, method: str, path: str, body: dict[str, Any] | None) -> dict[str, Any]:
        data = None if body is None else json.dumps(body).encode("utf-8")
        last_error: Exception | None = None
        with self._lock:
            start = self._url_index
        for offset in range(len(self._urls)):
            idx = (start + offset) % len(self._urls)
            url = f"{self._urls[idx]}{path}"
            try:
                result = self._do_request(method, url, data)
                with self._lock:
                    self._url_index = idx
                return result
            except Exception as exc:  # noqa: BLE001 - failover across HA URLs
                last_error = exc
                _logger.warning("Ranger Admin request failed for %s: %s", url, exc)
        error_code = (
            ErrorCode.Value(last_error.error_code)
            if isinstance(last_error, MlflowException)
            else INVALID_PARAMETER_VALUE
        )
        raise MlflowException(
            f"All Ranger Admin URLs failed for {path}: {last_error}",
            error_code=error_code,
        ) from last_error

    def _do_request(self, method: str, url: str, data: bytes | None) -> dict[str, Any]:
        headers = {"Accept": "application/json"}
        if data is not None:
            headers["Content-Type"] = "application/json"
        headers.update(self._auth_headers())

        req = urllib.request.Request(url, data=data, headers=headers, method=method)
        context = self._ssl_context if url.lower().startswith("https:") else None

        try:
            with urllib.request.urlopen(
                req,
                timeout=self._read_timeout,
                context=context,
            ) as resp:
                payload = resp.read().decode("utf-8")
                return json.loads(payload) if payload else {}
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            raise MlflowException(
                f"Ranger Admin HTTP {exc.code} for {url}: {detail}",
                error_code=(
                    UNAUTHENTICATED
                    if exc.code == 401
                    else PERMISSION_DENIED
                    if exc.code == 403
                    else INVALID_PARAMETER_VALUE
                ),
            ) from exc

    def _auth_headers(self) -> dict[str, str]:
        if self._auth_type in {"none", "anonymous"}:
            return {}
        if self._auth_type == "basic":
            if not self._username:
                raise MlflowException(
                    "ranger.admin.username is required for basic auth to Ranger Admin",
                    error_code=INVALID_PARAMETER_VALUE,
                )
            token = base64.b64encode(
                f"{self._username}:{self._password}".encode("utf-8")
            ).decode("ascii")
            return {"Authorization": f"Basic {token}"}
        if self._auth_type in {"kerberos", "spnego"}:
            return self._spnego_header()
        raise MlflowException(
            f"Unsupported ranger.admin.auth.type '{self._auth_type}'",
            error_code=INVALID_PARAMETER_VALUE,
        )

    def _spnego_header(self) -> dict[str, str]:
        try:
            import gssapi  # type: ignore
        except ImportError as exc:
            raise MlflowException(
                "ranger.admin.auth.type=kerberos requires the 'gssapi' package",
                error_code=INVALID_PARAMETER_VALUE,
            ) from exc
        # Host-based service name derived from the first Admin URL host.
        from urllib.parse import urlparse

        host = urlparse(self._urls[0]).hostname or "localhost"
        name = gssapi.Name(f"HTTP@{host}", name_type=gssapi.NameType.hostbased_service)
        ctx = gssapi.SecurityContext(name=name, usage="initiate")
        token = ctx.step(None)
        if token is None:
            raise MlflowException(
                "Failed to obtain SPNEGO token for Ranger Admin",
                error_code=UNAUTHENTICATED,
            )
        encoded = base64.b64encode(bytes(token)).decode("ascii")
        return {"Authorization": f"Negotiate {encoded}"}


class RangerPermissionProvider(AbstractPermissionProvider):
    """PermissionProvider that evaluates MLflow authz via Ranger Admin."""

    def __init__(self):
        self._client: RangerAdminClient | None = None
        self._decision_cache: TTLCache | None = None
        self._decision_lock = threading.Lock()
        self._policy_version: int | None = None
        self._user_store_version: int | None = None
        self._last_activation_time_ms: int = 0
        self._version_checked_at = 0.0
        self._version_ttl_seconds = 5.0
        self._stale_on_error = True
        self._batch_size = 500
        self._plugin_id: str = ""
        self._cluster_name: str = ""
        self._agent_hostname: str = ""
        self._audit_enabled: bool = True
        self._heartbeat_interval_seconds: float = 0.0
        self._heartbeat_thread: threading.Thread | None = None
        self._name_cache: TTLCache = TTLCache(maxsize=4096, ttl=300)
        self._name_lock = threading.Lock()

    @property
    def manages_roles_externally(self) -> bool:
        return True

    def initialize(self, raw_config: ConfigParser) -> None:
        section = dict(raw_config.items("mlflow")) if raw_config.has_section("mlflow") else {}
        urls = [
            u.strip()
            for u in _cfg_get(section, "ranger.admin.urls", "").split(",")
            if u.strip()
        ]
        service_name = _cfg_get(section, "ranger.service.name", "mlflow")
        self._client = RangerAdminClient(
            urls=urls,
            service_name=service_name,
            auth_type=_cfg_get(section, "ranger.admin.auth.type", "basic"),
            username=_cfg_get(section, "ranger.admin.username", ""),
            password=_cfg_get(section, "ranger.admin.password", ""),
            connect_timeout=float(_cfg_get(section, "ranger.admin.connect.timeout", "5")),
            read_timeout=float(_cfg_get(section, "ranger.admin.read.timeout", "15")),
            insecure=_cfg_getbool(section, "ranger.admin.ssl.insecure", False),
            ca_cert=_cfg_get(section, "ranger.admin.ssl.ca.cert", ""),
        )
        self._agent_hostname = _cfg_get(section, "ranger.agent.hostname", "") or socket.getfqdn()
        self._plugin_id = (
            _cfg_get(section, "ranger.plugin.id", "")
            or f"mlflow@{self._agent_hostname}-{service_name}"
        )
        self._cluster_name = _cfg_get(section, "ranger.cluster.name", "")
        self._audit_enabled = _cfg_getbool(section, "ranger.audit.enabled", True)
        cache_ttl = _cfg_getint(section, "ranger.cache.ttl.seconds", 30)
        cache_size = _cfg_getint(section, "ranger.cache.max.size", 10000)
        self._decision_cache = TTLCache(maxsize=cache_size, ttl=cache_ttl) if cache_ttl > 0 else None
        self._version_ttl_seconds = float(
            _cfg_get(section, "ranger.cache.version.refresh.seconds", "5")
        )
        self._stale_on_error = _cfg_getbool(section, "ranger.cache.stale.on.error", True)
        self._batch_size = max(1, _cfg_getint(section, "ranger.batch.size", 500))
        self._heartbeat_interval_seconds = float(
            _cfg_get(section, "ranger.heartbeat.interval.seconds", "30")
        )
        if _cfg_getbool(section, "ranger.register.on.startup", False):
            self._heartbeat_thread = threading.Thread(
                target=self._heartbeat_loop,
                name="ranger-mlflow-heartbeat",
                daemon=True,
            )
            self._heartbeat_thread.start()
        _logger.info(
            "Initialized RangerPermissionProvider service=%s plugin_id=%s cluster=%s audit=%s urls=%s",
            service_name,
            self._plugin_id,
            self._cluster_name,
            self._audit_enabled,
            urls,
        )

    def _heartbeat_loop(self) -> None:
        self._refresh_policy_version(force=True)
        while self._heartbeat_interval_seconds > 0:
            time.sleep(self._heartbeat_interval_seconds)
            self._refresh_policy_version(force=True)

    def get_permission(
        self,
        username: str,
        resource_type: str,
        resource_key: str,
        workspace: str,
        *,
        action: str | None = None,
        client_ip: str | None = None,
        audit: bool = True,
    ) -> Permission | None:
        workspace = workspace or DEFAULT_WORKSPACE_NAME
        resource = self._build_resource(resource_type, resource_key, workspace)
        # Probe highest -> lowest so impliedGrants collapse into one Permission tier.
        # Probes themselves are silent; optionally emit one audit for the effective level.
        granted: str | None = None
        for access in _ACCESS_ORDER:
            if self._is_allowed(
                username=username,
                access_type=access,
                resource=resource,
                action=action,
                client_ip=client_ip,
                audit=False,
            ):
                granted = access
                break
        if audit:
            self._is_allowed(
                username=username,
                access_type=granted or "read",
                resource=resource,
                action=action,
                client_ip=client_ip,
                audit=True,
            )
        if granted is None:
            return NO_PERMISSIONS
        return _ACCESS_TO_PERMISSION[granted]

    def can_create_in_workspace(
        self,
        username: str,
        workspace: str,
        *,
        resource_type: str | None = None,
        resource_name: str | None = None,
        action: str | None = None,
        client_ip: str | None = None,
    ) -> bool:
        workspace = workspace or DEFAULT_WORKSPACE_NAME
        resource = {"workspace": workspace}
        if resource_type and resource_name:
            resource[resource_type] = resource_name
        return self._is_allowed(
            username=username,
            access_type="use",
            resource=resource,
            action=action or "create",
            client_ip=client_ip,
            audit=True,
        )

    def make_read_predicate(
        self,
        username: str,
        resource_type: str,
        workspace: str,
        *,
        action: str | None = None,
        client_ip: str | None = None,
    ) -> Callable[[str], bool]:
        workspace = workspace or DEFAULT_WORKSPACE_NAME
        # Deferred evaluation: callers typically filter tens–hundreds of ids.
        # Cache individual decisions; bulk-prefetch when a list is known.
        def predicate(resource_key: str) -> bool:
            resource = self._build_resource(resource_type, resource_key, workspace)
            return self._is_allowed(
                username=username,
                access_type="read",
                resource=resource,
                action=action or f"filter:{resource_type}",
                client_ip=client_ip,
                audit=False,
            )

        return predicate

    def filter_accessible_workspaces(
        self,
        username: str,
        candidate_workspaces: list[str],
        *,
        client_ip: str | None = None,
    ) -> set[str]:
        if not candidate_workspaces:
            return set()
        allowed: set[str] = set()
        for chunk in _chunks(candidate_workspaces, self._batch_size):
            items = [
                {"id": ws, "resource": {"workspace": ws}}
                for ws in chunk
            ]
            results = self._check_many(
                username=username,
                access_type="read",
                items=items,
                action="filter:workspaces",
                client_ip=client_ip,
                audit=False,
            )
            for item_id, ok in results.items():
                if ok:
                    allowed.add(item_id)
        return allowed

    def prefetch_read_access(
        self,
        username: str,
        resource_type: str,
        workspace: str,
        resource_keys: list[str],
        *,
        action: str | None = None,
        client_ip: str | None = None,
    ) -> set[str]:
        """Batch-evaluate read access; returns the allowed resource keys."""
        workspace = workspace or DEFAULT_WORKSPACE_NAME
        allowed: set[str] = set()
        for chunk in _chunks(resource_keys, self._batch_size):
            items = [
                {
                    "id": key,
                    "resource": self._build_resource(resource_type, key, workspace),
                }
                for key in chunk
            ]
            results = self._check_many(
                username=username,
                access_type="read",
                items=items,
                action=action or f"filter:{resource_type}",
                client_ip=client_ip,
                audit=False,
            )
            for key, ok in results.items():
                if ok:
                    allowed.add(key)
        return allowed

    # --- internals ---------------------------------------------------------

    def _build_resource(
        self, resource_type: str, resource_key: str, workspace: str
    ) -> dict[str, str]:
        workspace = workspace or DEFAULT_WORKSPACE_NAME
        if resource_type == "workspace":
            return {"workspace": workspace}
        name = self._resolve_resource_name(resource_type, resource_key, workspace)
        return {"workspace": workspace, resource_type: name}

    def _resolve_resource_name(
        self, resource_type: str, resource_key: str, workspace: str
    ) -> str:
        if resource_type not in _ID_TYPED_RESOURCES:
            return resource_key
        cache_key = f"{resource_type}:{workspace}:{resource_key}"
        with self._name_lock:
            cached = self._name_cache.get(cache_key)
        if cached is not None:
            return cached
        resolved = resource_key
        try:
            if resource_type == "experiment":
                from mlflow.server.handlers import _get_tracking_store

                exp = _get_tracking_store().get_experiment(resource_key)
                if exp is not None and getattr(exp, "name", None):
                    resolved = exp.name
            # Gateway entities: keep the id/name as provided; Ambari lookup uses names
            # when available. Callers that already pass names are unaffected.
        except Exception as exc:  # noqa: BLE001
            _logger.debug(
                "Failed to resolve %s '%s' to a name; using key as-is: %s",
                resource_type,
                resource_key,
                exc,
            )
        with self._name_lock:
            self._name_cache[cache_key] = resolved
        return resolved

    def _is_allowed(
        self,
        *,
        username: str,
        access_type: str,
        resource: dict[str, str],
        action: str | None,
        client_ip: str | None,
        audit: bool,
    ) -> bool:
        effective_audit = bool(audit and self._audit_enabled)
        cache_key = self._decision_key(username, access_type, resource)
        self._refresh_policy_version()
        # Cache hits skip the Ranger round-trip. Audited checks always call Ranger so
        # Access Audit records are emitted server-side even when the decision is known.
        if not effective_audit:
            with self._decision_lock:
                if self._decision_cache is not None and cache_key in self._decision_cache:
                    return bool(self._decision_cache[cache_key])

        results = self._check_many(
            username=username,
            access_type=access_type,
            items=[{"id": "0", "resource": resource}],
            action=action,
            client_ip=client_ip,
            audit=effective_audit,
        )
        return bool(results.get("0", False))

    def _check_many(
        self,
        *,
        username: str,
        access_type: str,
        items: list[dict[str, Any]],
        action: str | None,
        client_ip: str | None,
        audit: bool,
    ) -> dict[str, bool]:
        assert self._client is not None
        effective_audit = bool(audit and self._audit_enabled)
        body = {
            "user": username,
            "accessType": access_type,
            "action": action,
            "clientIPAddress": client_ip,
            "pluginId": self._plugin_id or None,
            "clusterName": self._cluster_name or None,
            "agentHostname": self._agent_hostname or None,
            "audit": effective_audit,
            "items": items,
        }
        # Drop nulls so Ranger's NON_NULL JSON shape stays clean.
        body = {k: v for k, v in body.items() if v is not None}
        try:
            response = self._client.check_access(body)
            self._remember_versions(response)
            out: dict[str, bool] = {}
            for result in response.get("results") or []:
                item_id = str(result.get("id", ""))
                allowed = bool(result.get("allowed", False))
                out[item_id] = allowed
                resource = next(
                    (it.get("resource") for it in items if str(it.get("id")) == item_id),
                    None,
                )
                if resource is not None:
                    self._store_decision(username, access_type, resource, allowed)
            # Fill misses as deny (fail closed).
            for item in items:
                out.setdefault(str(item.get("id")), False)
            return out
        except Exception as exc:  # noqa: BLE001
            _logger.error("Ranger access-check failed: %s", exc)
            if self._stale_on_error and self._decision_cache is not None:
                stale: dict[str, bool] = {}
                for item in items:
                    resource = item.get("resource") or {}
                    key = self._decision_key(username, access_type, resource)
                    with self._decision_lock:
                        if key in self._decision_cache:
                            stale[str(item.get("id"))] = bool(self._decision_cache[key])
                if len(stale) == len(items):
                    _logger.warning("Serving stale Ranger decisions after access-check error")
                    return stale
            # Fail closed.
            return {str(item.get("id")): False for item in items}

    def _store_decision(
        self,
        username: str,
        access_type: str,
        resource: dict[str, str],
        allowed: bool,
    ) -> None:
        if self._decision_cache is None:
            return
        key = self._decision_key(username, access_type, resource)
        with self._decision_lock:
            self._decision_cache[key] = allowed

    def _decision_key(
        self, username: str, access_type: str, resource: dict[str, str]
    ) -> tuple:
        resource_items = tuple(sorted((str(k), str(v)) for k, v in resource.items()))
        return (
            self._policy_version,
            self._user_store_version,
            username,
            access_type,
            resource_items,
        )

    def _refresh_policy_version(self, *, force: bool = False) -> None:
        assert self._client is not None
        now = time.monotonic()
        if not force and now - self._version_checked_at < self._version_ttl_seconds:
            return
        try:
            payload = self._client.policy_version(
                plugin_id=self._plugin_id or None,
                cluster_name=self._cluster_name or None,
                last_known_version=self._policy_version if self._policy_version is not None else -1,
                last_activation_time=self._last_activation_time_ms or None,
            )
            self._remember_versions(payload)
            self._version_checked_at = now
        except Exception as exc:  # noqa: BLE001
            _logger.debug("policy-version refresh failed: %s", exc)
            self._version_checked_at = now

    def _remember_versions(self, payload: dict[str, Any]) -> None:
        policy_version = payload.get("policyVersion")
        user_store_version = payload.get("userStoreVersion")
        changed = False
        if policy_version is not None and policy_version != self._policy_version:
            self._policy_version = policy_version
            self._last_activation_time_ms = int(time.time() * 1000)
            changed = True
        if user_store_version is not None and user_store_version != self._user_store_version:
            self._user_store_version = user_store_version
            changed = True
        if changed and self._decision_cache is not None:
            with self._decision_lock:
                self._decision_cache.clear()


def _chunks(values: list[str], size: int):
    for i in range(0, len(values), size):
        yield values[i : i + size]


# ---------------------------------------------------------------------------
# Optional end-user authentication helpers (authorization_function targets)
# ---------------------------------------------------------------------------


def _unauthorized(www_authenticate: str = 'Basic realm="mlflow"'):
    from flask import make_response

    resp = make_response("You are not authenticated. Please provide valid credentials.")
    resp.status_code = 401
    resp.headers["WWW-Authenticate"] = www_authenticate
    return resp


def authenticate_request_ldap() -> Authorization | Any:
    """
    Authenticate ``Authorization: Basic`` against LDAP/AD.

    Required ini keys under ``[mlflow]``:
      ldap.uri, ldap.user.dn.template  (e.g. ``uid={username},ou=people,dc=example,dc=com``)
    Optional: ldap.bind.dn, ldap.bind.password for search-then-bind flows with
      ldap.user.search.base + ldap.user.search.filter (``(uid={username})``).
    """
    if request.authorization is None:
        return _unauthorized()
    username = request.authorization.username or ""
    password = request.authorization.password or ""
    if not username or password is None:
        return _unauthorized()

    from mlflow.server.auth.config import _get_auth_config_path
    import configparser

    cfg = configparser.ConfigParser()
    cfg.read(_get_auth_config_path())
    section = dict(cfg.items("mlflow")) if cfg.has_section("mlflow") else {}
    uri = _cfg_get(section, "ldap.uri")
    if not uri:
        raise MlflowException(
            "ldap.uri must be set for authenticate_request_ldap",
            error_code=INVALID_PARAMETER_VALUE,
        )

    try:
        import ldap  # type: ignore
    except ImportError as exc:
        raise MlflowException(
            "authenticate_request_ldap requires the 'python-ldap' package",
            error_code=INVALID_PARAMETER_VALUE,
        ) from exc

    user_dn_template = _cfg_get(section, "ldap.user.dn.template")
    search_base = _cfg_get(section, "ldap.user.search.base")
    search_filter = _cfg_get(section, "ldap.user.search.filter", "(uid={username})")
    bind_dn = _cfg_get(section, "ldap.bind.dn")
    bind_password = _cfg_get(section, "ldap.bind.password")

    conn = ldap.initialize(uri)
    conn.set_option(ldap.OPT_REFERRALS, 0)
    try:
        if user_dn_template:
            user_dn = user_dn_template.format(username=username)
        elif search_base:
            if bind_dn:
                conn.simple_bind_s(bind_dn, bind_password)
            filt = search_filter.format(username=ldap.filter.escape_filter_chars(username))
            results = conn.search_s(search_base, ldap.SCOPE_SUBTREE, filt, ["dn"])
            if not results:
                return _unauthorized()
            user_dn = results[0][0]
        else:
            raise MlflowException(
                "Configure ldap.user.dn.template or ldap.user.search.base",
                error_code=INVALID_PARAMETER_VALUE,
            )
        conn.simple_bind_s(user_dn, password)
    except ldap.INVALID_CREDENTIALS:
        return _unauthorized()
    finally:
        try:
            conn.unbind_s()
        except Exception:  # noqa: BLE001
            pass

    return Authorization("basic", {"username": username, "password": password})


def authenticate_request_spnego() -> Authorization | Any:
    """
    Authenticate via Kerberos/SPNEGO (``Authorization: Negotiate``).

    Optional ini keys: ``spnego.service.name`` (default ``HTTP``),
    ``spnego.session.secret`` for HMAC-signed session cookie reuse.
    """
    auth_header = request.headers.get("Authorization", "")
    cookie_user = _spnego_cookie_user(request)
    if cookie_user:
        return Authorization("negotiate", {"username": cookie_user})

    if not auth_header.lower().startswith("negotiate "):
        return _unauthorized('Negotiate')

    try:
        import gssapi  # type: ignore
    except ImportError as exc:
        raise MlflowException(
            "authenticate_request_spnego requires the 'gssapi' package",
            error_code=INVALID_PARAMETER_VALUE,
        ) from exc

    token_b64 = auth_header.split(" ", 1)[1].strip()
    try:
        in_token = base64.b64decode(token_b64)
    except Exception as exc:  # noqa: BLE001
        raise MlflowException("Invalid SPNEGO token", error_code=BAD_REQUEST) from exc

    from mlflow.server.auth.config import _get_auth_config_path
    import configparser

    cfg = configparser.ConfigParser()
    cfg.read(_get_auth_config_path())
    section = dict(cfg.items("mlflow")) if cfg.has_section("mlflow") else {}
    service_name = _cfg_get(section, "spnego.service.name", "HTTP")

    server_name = gssapi.Name(service_name, name_type=gssapi.NameType.hostbased_service)
    creds = gssapi.Credentials(usage="accept", name=server_name)
    ctx = gssapi.SecurityContext(creds=creds, usage="accept")
    out_token = ctx.step(in_token)
    if not ctx.complete:
        resp = _unauthorized("Negotiate")
        if out_token:
            resp.headers["WWW-Authenticate"] = "Negotiate " + base64.b64encode(
                bytes(out_token)
            ).decode("ascii")
        return resp

    principal = str(ctx.initiator_name)
    short = principal.split("@", 1)[0].split("/", 1)[0]
    auth = Authorization("negotiate", {"username": short})
    return auth


def _spnego_cookie_user(req: Request) -> str | None:
    # Cookie session support is intentionally minimal; Ambari can front MLflow
    # with Knox when browser SSO without cookies is required.
    return None


def authenticate_request_knox() -> Authorization | Any:
    """
    Trust Apache Knox as an authenticating reverse proxy.

    Required ini keys:
      knox.trusted.proxies  — comma-separated proxy IPs / CIDRs
    Principal sources (first match wins):
      knox.user.header (default ``X-Forwarded-User``), or ``knox.jwt.header`` +
      ``knox.jwt.public.key`` (PEM) for ``hadoop-jwt`` verification.
    """
    from ipaddress import ip_address, ip_network
    from mlflow.server.auth.config import _get_auth_config_path
    import configparser

    cfg = configparser.ConfigParser()
    cfg.read(_get_auth_config_path())
    section = dict(cfg.items("mlflow")) if cfg.has_section("mlflow") else {}
    trusted = [
        p.strip()
        for p in _cfg_get(section, "knox.trusted.proxies", "").split(",")
        if p.strip()
    ]
    if not trusted:
        raise MlflowException(
            "knox.trusted.proxies must be configured for authenticate_request_knox",
            error_code=INVALID_PARAMETER_VALUE,
        )

    remote = request.headers.get("X-Forwarded-For", request.remote_addr or "").split(",")[0].strip()
    try:
        addr = ip_address(remote)
    except ValueError:
        return _unauthorized()
    if not any(
        addr in (ip_network(t, strict=False) if "/" in t else ip_network(f"{t}/32", strict=False))
        for t in trusted
    ):
        _logger.warning("Rejected Knox request from untrusted proxy %s", remote)
        return _unauthorized()

    user_header = _cfg_get(section, "knox.user.header", "X-Forwarded-User")
    username = request.headers.get(user_header, "").strip()
    if not username:
        jwt_header = _cfg_get(section, "knox.jwt.header", "")
        pem = _cfg_get(section, "knox.jwt.public.key", "")
        if jwt_header and pem:
            username = _verify_knox_jwt(request.headers.get(jwt_header, ""), pem) or ""
    if not username:
        return _unauthorized()
    return Authorization("knox", {"username": username})


def _verify_knox_jwt(token: str, pem: str) -> str | None:
    if not token:
        return None
    if token.lower().startswith("bearer "):
        token = token.split(" ", 1)[1]
    try:
        import jwt  # type: ignore
        from cryptography.hazmat.primitives import serialization
    except ImportError:
        _logger.error("PyJWT+cryptography required for knox JWT verification")
        return None
    try:
        key = serialization.load_pem_public_key(pem.encode("utf-8"))
        claims = jwt.decode(token, key=key, algorithms=["RS256", "RS512"])
        return (
            claims.get("sub")
            or claims.get("user")
            or claims.get("preferred_username")
        )
    except Exception as exc:  # noqa: BLE001
        _logger.warning("Knox JWT verification failed: %s", exc)
        return None
