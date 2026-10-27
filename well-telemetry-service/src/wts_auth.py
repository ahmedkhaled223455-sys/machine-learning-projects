"""API-key authentication and role/asset authorization.

Keys are random tokens shown once; only their SHA-256 hash is stored.
Roles are ordered reader < writer < admin. A key may be restricted to a
set of assets (None = all assets).
"""

from __future__ import annotations

import hashlib
import hmac
import secrets
from dataclasses import dataclass

ROLES = {"reader": 1, "writer": 2, "admin": 3}


class AuthError(Exception):
    """Missing or unknown credentials (HTTP 401)."""


class Forbidden(Exception):
    """Valid credentials without the needed permission (HTTP 403)."""


@dataclass(frozen=True)
class Principal:
    name: str
    role: str
    assets: tuple[str, ...] | None = None


def generate_key() -> str:
    return "wts_" + secrets.token_urlsafe(32)


def hash_key(key: str) -> str:
    return hashlib.sha256(key.encode()).hexdigest()


def keys_match(key: str, stored_hash: str) -> bool:
    return hmac.compare_digest(hash_key(key), stored_hash)


def authorize(principal: Principal | None, required_role: str, asset_id: str | None = None) -> Principal:
    if principal is None:
        raise AuthError("missing or invalid API key")
    if principal.role not in ROLES or required_role not in ROLES:
        raise Forbidden("unknown role")
    if ROLES[principal.role] < ROLES[required_role]:
        raise Forbidden(f"role '{principal.role}' cannot perform '{required_role}' actions")
    if asset_id is not None and principal.assets is not None and asset_id not in principal.assets:
        raise Forbidden(f"key is not authorized for asset '{asset_id}'")
    return principal
