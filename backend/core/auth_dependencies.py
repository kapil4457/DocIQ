import uuid
from typing import Annotated

from fastapi import Depends, Request
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from sqlalchemy.orm import Session

from database.db_engine import get_db
from database.models.user import User, UserRole
from core.jwt_handler import decode_token
from core.exception_handler import UnauthorizedError, ForbiddenError

bearer_scheme = HTTPBearer(auto_error=False)

# Accounts with a temporary password may only replace it (or log out) until
# the credential is changed; every other authenticated route is blocked.
PASSWORD_CHANGE_ALLOWED_PATHS = frozenset({"/user/change-password", "/user/logout"})


def get_current_user(
    credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(bearer_scheme)],
    db: Annotated[Session, Depends(get_db)],
    request: Request = None,
) -> User:
    if credentials is None:
        raise UnauthorizedError("Authentication required")

    try:
        payload = decode_token(credentials.credentials, expected_type="access")
    except ValueError as exc:
        raise UnauthorizedError(str(exc)) from exc

    try:
        user_id = uuid.UUID(payload["sub"])
    except (KeyError, TypeError, ValueError) as exc:
        raise UnauthorizedError("Malformed token subject") from exc

    user = db.get(User, user_id)
    if user is None:
        raise UnauthorizedError("User no longer exists")

    # Token-version gate: password reset/change, role change and refresh
    # reuse bump the counter, invalidating access tokens minted before it.
    token_tv = payload.get("tv")
    if token_tv is not None:
        try:
            if int(token_tv) != int(getattr(user, "token_version", 0) or 0):
                raise UnauthorizedError("Session has been revoked; please sign in again")
        except (TypeError, ValueError) as exc:
            raise UnauthorizedError("Malformed token") from exc

    must_change = bool(getattr(user, "password_must_change", False)) or bool(
        payload.get("pwd_required")
    )
    # The claim alone must not block a user whose stored flag was cleared
    # (the password-change response issues a fresh token anyway); the
    # stored flag is authoritative, the claim is the legacy fallback.
    must_change = bool(getattr(user, "password_must_change", False))
    if must_change:
        path = request.url.path if request is not None else ""
        if path not in PASSWORD_CHANGE_ALLOWED_PATHS:
            raise ForbiddenError(
                "You must change your temporary password before continuing"
            )

    return user


CurrentUser = Annotated[User, Depends(get_current_user)]


def require_super_admin(user: CurrentUser) -> User:
    if user.role != UserRole.SUPER_ADMIN:
        raise ForbiddenError("Super admin access required")
    return user


SuperAdmin = Annotated[User, Depends(require_super_admin)]


def require_org_super_admin(organization_id: uuid.UUID, user: CurrentUser) -> User:
    if user.role != UserRole.ORG_SUPER_ADMIN or user.organizationId != organization_id:
        raise ForbiddenError("Organization super admin access required")
    return user


def _org_super_admin(
    organization_id: uuid.UUID,
    user: CurrentUser,
) -> User:
    return require_org_super_admin(organization_id, user)


OrgSuperAdminDependency = Annotated[User, Depends(_org_super_admin)]
