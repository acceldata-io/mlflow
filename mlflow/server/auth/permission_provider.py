"""Pluggable authorization PermissionProvider SPI for MLflow Server."""

from __future__ import annotations

import importlib
import logging
from abc import ABC, abstractmethod
from configparser import ConfigParser
from typing import Callable

from mlflow.server.auth.permissions import (
    NO_PERMISSIONS,
    Permission,
    get_permission,
)
from mlflow.utils.workspace_utils import DEFAULT_WORKSPACE_NAME

_logger = logging.getLogger(__name__)

DEFAULT_PERMISSION_PROVIDER = (
    "mlflow.server.auth.permission_provider:SqlAlchemyPermissionProvider"
)


class AbstractPermissionProvider(ABC):
    """
    Pluggable Policy Enforcement Point (PEP) for MLflow 3.16.0+.

    When ``permission_provider`` is omitted / set to
    ``SqlAlchemyPermissionProvider``, MLflow keeps its built-in SQL RBAC.
    When set to an external provider (for example
    ``mlflow.server.auth.ranger_provider:RangerPermissionProvider``), MLflow
    delegates runtime authorization, collection filtering, and container
    creation checks to that provider while authentication stays pluggable via
    ``authorization_function``.
    """

    def initialize(self, raw_config: ConfigParser) -> None:
        """Initialize provider state from the parsed auth config ini."""

    @property
    def manages_roles_externally(self) -> bool:
        """
        When True:
          * Super-admin data-plane bypass (``sender_is_admin``) is disabled so
            external DENY policies apply uniformly.
          * Post-create/delete/rename SQL grant-mutation hooks become no-ops.
          * Native role/permission mutation REST endpoints return HTTP 403.
          * Stateless authenticated principals (LDAP, Kerberos/SPNEGO, Knox) do
            not need pre-existing rows in ``basic_auth.db`` for authorization.
        """
        return False

    @abstractmethod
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
        """
        Resolve effective permission for
        ``(username, workspace, resource_type, resource_key)``.

        Return ``None`` to let the caller apply ``default_permission`` as a
        floor (SQL provider, workspaces disabled). Return ``NO_PERMISSIONS`` for
        an explicit workspace-boundary / policy deny.
        """

    @abstractmethod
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
        """Whether ``username`` can create a new resource in ``workspace``."""

    def can_manage_workspace(
        self,
        username: str,
        workspace: str,
        *,
        action: str | None = None,
        client_ip: str | None = None,
    ) -> bool:
        """Whether ``username`` holds ``MANAGE`` on ``workspace``."""
        perm = self.get_permission(
            username,
            "workspace",
            "*",
            workspace,
            action=action,
            client_ip=client_ip,
            audit=True,
        )
        return perm is not None and perm.can_manage

    def can_rename_resource(
        self,
        username: str,
        resource_type: str,
        old_name: str,
        new_name: str,
        workspace: str,
        *,
        action: str | None = None,
        client_ip: str | None = None,
    ) -> bool:
        """Verify ``EDIT`` on both ``old_name`` and ``new_name`` before rename."""
        old_perm = self.get_permission(
            username,
            resource_type,
            old_name,
            workspace,
            action=action or f"rename:{resource_type}:source",
            client_ip=client_ip,
            audit=True,
        )
        if old_perm is None or not old_perm.can_update:
            return False
        new_perm = self.get_permission(
            username,
            resource_type,
            new_name,
            workspace,
            action=action or f"rename:{resource_type}:target",
            client_ip=client_ip,
            audit=True,
        )
        return new_perm is not None and new_perm.can_update

    @abstractmethod
    def make_read_predicate(
        self,
        username: str,
        resource_type: str,
        workspace: str,
        *,
        action: str | None = None,
        client_ip: str | None = None,
    ) -> Callable[[str], bool]:
        """Return ``fn(resource_id_or_name) -> bool`` for list/search filters."""

    @abstractmethod
    def filter_accessible_workspaces(
        self,
        username: str,
        candidate_workspaces: list[str],
        *,
        client_ip: str | None = None,
    ) -> set[str]:
        """Return the subset of workspaces ``username`` can view."""


class SqlAlchemyPermissionProvider(AbstractPermissionProvider):
    """Default provider: delegates to ``mlflow.server.auth.sqlalchemy_store``."""

    def initialize(self, raw_config: ConfigParser) -> None:
        # Lazy import avoids circular import with mlflow.server.auth.__init__.
        from mlflow.server import auth as auth_module

        self._store = auth_module.store
        self._auth_config = auth_module.auth_config
        self._grant_default = bool(
            getattr(self._auth_config, "grant_default_workspace_access", False)
        )
        self._default_permission = get_permission(self._auth_config.default_permission)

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
        user = self._store.get_user(username)
        return self._store.get_role_permission_for_resource(
            user.id, resource_type, resource_key, workspace
        )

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
        from mlflow.environment_variables import MLFLOW_ENABLE_WORKSPACES
        from mlflow.server import auth as auth_module

        if not MLFLOW_ENABLE_WORKSPACES.get():
            return True
        user = self._store.get_user(username)
        perm = self._store.get_role_permission_for_resource(
            user.id, "workspace", "*", workspace
        )
        if perm is not None and perm.can_use:
            return True
        if perm is None and auth_module._user_inherits_default_workspace_grant(workspace):
            return self._default_permission.can_use
        return False

    def make_read_predicate(
        self,
        username: str,
        resource_type: str,
        workspace: str,
        *,
        action: str | None = None,
        client_ip: str | None = None,
    ) -> Callable[[str], bool]:
        from mlflow.environment_variables import MLFLOW_ENABLE_WORKSPACES
        from mlflow.server import auth as auth_module

        user = self._store.get_user(username)
        readable: set[str] = set()
        wildcard_can_read = False
        for resource_pattern, permission in self._store.list_role_grants_for_user_in_workspace(
            user.id, workspace, resource_type
        ):
            if not get_permission(permission).can_read:
                continue
            if resource_pattern == "*":
                wildcard_can_read = True
            else:
                readable.add(resource_pattern)

        default_can_read = self._default_permission.can_read
        fallback = (
            default_can_read
            if (
                not MLFLOW_ENABLE_WORKSPACES.get()
                or auth_module._user_inherits_default_workspace_grant(workspace)
            )
            else False
        )

        def predicate(resource_id: str) -> bool:
            return resource_id in readable or wildcard_can_read or fallback

        return predicate

    def filter_accessible_workspaces(
        self,
        username: str,
        candidate_workspaces: list[str],
        *,
        client_ip: str | None = None,
    ) -> set[str]:
        allowed = set(self._store.list_accessible_workspace_names(username))
        if self._grant_default:
            allowed.add(DEFAULT_WORKSPACE_NAME)
        return {ws for ws in candidate_workspaces if ws in allowed}


def load_permission_provider(spec: str | None) -> AbstractPermissionProvider:
    """Import ``module.path:ClassName`` and return an uninitialized provider instance."""
    provider_spec = (spec or "").strip() or DEFAULT_PERMISSION_PROVIDER
    mod_name, _, cls_name = provider_spec.partition(":")
    if not mod_name or not cls_name:
        raise ValueError(
            f"Invalid permission_provider '{provider_spec}'. "
            "Expected 'module.submodule:ClassName'."
        )
    module = importlib.import_module(mod_name)
    cls = getattr(module, cls_name)
    if not issubclass(cls, AbstractPermissionProvider):
        raise TypeError(f"{provider_spec} is not an AbstractPermissionProvider")
    return cls()
