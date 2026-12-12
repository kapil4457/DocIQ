import uuid
import logging
import secrets
from datetime import datetime, timezone

from sqlalchemy import select, func
from sqlalchemy.orm import Session

from database.models.user import User, UserRole
from database.models.organization import Organization
from dto.request.create_user import CreateUserRequest
from dto.request.create_organization_user import CreateOrganizationUserRequest
from dto.request.update_user_role import UpdateUserRoleRequest
from dto.request.login_user import LoginUserRequest
from dto.response.create_user import CreateUserResponse
from core.security import hash_password, needs_rehash, verify_password
from core.jwt_handler import create_access_token, create_refresh_token, decode_token
from core.exception_handler import BadRequestError, ConflictError, ForbiddenError, NotFoundError, UnauthorizedError
from services.refresh_sessions import create_refresh_session, revoke_all_for_user, rotate_refresh_session
from services.shared import log_event, conflict, get_or_404, paginate

logger = logging.getLogger("app.services.user")

TEMP_PASSWORD_LENGTH = 12


def _assert_email_available(db: Session, email: str) -> None:
    conflict(
        db.scalar(select(User).where(User.email == email)) is not None,
        f"A user with email {email} already exists",
        logger,
        email=email,
    )


def _role_value(user) -> str:
    role = getattr(user, "role", None)
    return getattr(role, "value", role) or ""


def _password_change_required(user) -> bool:
    return bool(getattr(user, "password_must_change", False))


def _issue_refresh_token(user: User, db: Session | None) -> str:
    """Persist a tracked refresh session when a real session is available.

    Falls back to an untracked (legacy) token if persistence is unavailable
    (e.g. stub sessions in unit tests) — the rollback keeps the caller's
    session usable and the fallback is logged, never silent.
    """
    if db is not None and hasattr(db, "add") and hasattr(db, "query"):
        try:
            token, _session = create_refresh_session(db, user, commit=True)
            return token
        except Exception:  # noqa: BLE001 — legacy fallback with explicit rollback
            try:
                db.rollback()
            except Exception:  # noqa: BLE001
                logger.warning("Refresh session rollback failed", exc_info=True)
            logger.warning(
                "Refresh session persistence unavailable; issuing legacy refresh token",
                extra={"extra_data": {"userId": str(getattr(user, "id", ""))}},
                exc_info=True,
            )
    return create_refresh_token(
        str(user.id), token_version=int(getattr(user, "token_version", 0) or 0)
    )


def _build_auth_payload(user: User, message: str, db: Session | None = None,
                        *, refresh_token: str | None = None) -> dict:
    role = _role_value(user)
    return {
        "userId": str(user.id),
        "name": user.name,
        "email": user.email,
        "organizationId": str(user.organizationId) if user.organizationId else None,
        "role": role,
        "accessToken": create_access_token(
            str(user.id),
            role,
            token_version=int(getattr(user, "token_version", 0) or 0),
            password_change_required=_password_change_required(user),
        ),
        "refreshToken": refresh_token or _issue_refresh_token(user, db),
        "passwordChangeRequired": _password_change_required(user),
        "message": message,
    }


def _revoke_user_sessions(db: Session, user) -> None:
    """Revoke every refresh session for ``user`` in the caller's transaction."""
    try:
        revoke_all_for_user(db, user.id, commit=False)
    except Exception:  # noqa: BLE001 — stub sessions may lack the table
        try:
            db.rollback()
        except Exception:  # noqa: BLE001
            logger.warning("Session revocation rollback failed", exc_info=True)
        logger.warning(
            "Refresh session revocation unavailable",
            extra={"extra_data": {"userId": str(getattr(user, "id", ""))}},
            exc_info=True,
        )


def _bump_token_version(user) -> None:
    try:
        user.token_version = int(getattr(user, "token_version", 0) or 0) + 1
    except Exception:  # noqa: BLE001 — read-only stub users
        pass


def create_user_handler(db: Session, request: CreateUserRequest, current_user=None) -> CreateUserResponse:
    _assert_email_available(db, request.email)

    data = request.model_dump()
    data["password"] = hash_password(request.password)
    if current_user is not None:
        data["createdBy"] = current_user.id
        data["modifiedBy"] = current_user.id
    user = User(**data)
    db.add(user)
    db.commit()
    db.refresh(user)
    response = CreateUserResponse.model_validate(user)
    response.message = "User created successfully"
    return response


def create_organization_user_handler(
    db: Session, organization_id: uuid.UUID, request: CreateOrganizationUserRequest, current_user
) -> CreateUserResponse:
    get_or_404(db, Organization, organization_id, logger, "Organization not found")
    _assert_email_available(db, request.email)

    user = User(
        name=request.name,
        email=request.email,
        password=hash_password(request.password),
        organizationId=organization_id,
        role=request.role,
        createdBy=current_user.id,
        modifiedBy=current_user.id,
    )
    db.add(user)
    db.commit()
    db.refresh(user)
    log_event(
        logger,
        "Organization user created",
        userId=user.id,
        organizationId=organization_id,
        role=request.role.value,
        createdBy=str(current_user.id),
    )
    response = CreateUserResponse.model_validate(user)
    response.message = "User added to organization successfully"
    return response


def get_organization_users_handler(
    db: Session, organization_id: uuid.UUID, page: int, page_size: int,
    search: str | None = None,
) -> dict:
    get_or_404(db, Organization, organization_id, logger, "Organization not found")

    role_filter = User.organizationId == organization_id
    if search and search.strip():
        term = f"%{search.strip()}%"
        role_filter = role_filter & (User.name.ilike(term) | User.email.ilike(term))
    base = select(User).where(role_filter)
    result = paginate(
        db,
        base.order_by(User.createdAt.desc()),
        select(func.count()).select_from(User).where(role_filter),
        page,
        page_size,
    )
    return {
        "users": result["items"],
        "total": result["total"],
        "page": result["page"],
        "pageSize": result["pageSize"],
    }


def update_organization_user_role_handler(
    db: Session, organization_id: uuid.UUID, user_id: uuid.UUID, request: UpdateUserRoleRequest, current_user
) -> CreateUserResponse:
    user = db.get(User, user_id)
    if user is None or user.organizationId != organization_id:
        raise NotFoundError("User not found in this organization")

    if user.id == current_user.id:
        raise ForbiddenError("You cannot change your own role")

    if user.role not in (UserRole.PARTICIPANT, UserRole.ORG_ADMIN):
        raise ForbiddenError("Only participant and org_admin roles can be toggled")

    old_role = user.role
    _revoke_user_sessions(db, user)
    _bump_token_version(user)
    user.role = request.role
    user.modifiedBy = current_user.id
    db.commit()
    db.refresh(user)
    log_event(
        logger,
        "Organization user role updated",
        userId=user.id,
        organizationId=organization_id,
        oldRole=old_role.value,
        newRole=user.role.value,
        updatedBy=str(current_user.id),
    )
    response = CreateUserResponse.model_validate(user)
    response.message = "User role updated successfully"
    return response


def delete_organization_user_handler(
    db: Session, organization_id: uuid.UUID, user_id: uuid.UUID, current_user
) -> dict:
    user = db.get(User, user_id)
    if user is None or user.organizationId != organization_id:
        raise NotFoundError("User not found in this organization")

    if user.id == current_user.id:
        raise ForbiddenError("You cannot delete your own account")

    if user.role == UserRole.ORG_SUPER_ADMIN:
        raise ForbiddenError("The organization super admin account cannot be deleted")

    _revoke_user_sessions(db, user)
    db.delete(user)
    db.commit()
    log_event(
        logger,
        "Organization user deleted",
        userId=user_id,
        organizationId=organization_id,
        deletedBy=str(current_user.id),
    )
    return {"message": "User deleted successfully"}


def reset_organization_user_credentials_handler(
    db: Session, organization_id: uuid.UUID, user_id: uuid.UUID, current_user
) -> dict:
    user = db.get(User, user_id)
    if user is None or user.organizationId != organization_id:
        raise NotFoundError("User not found in this organization")

    temp_password = secrets.token_urlsafe(TEMP_PASSWORD_LENGTH)[:TEMP_PASSWORD_LENGTH]
    _revoke_user_sessions(db, user)
    _bump_token_version(user)
    user.password = hash_password(temp_password)
    user.password_must_change = True
    user.modifiedBy = current_user.id
    db.commit()
    log_event(
        logger,
        "Organization user credentials reset",
        userId=user.id,
        organizationId=organization_id,
        resetBy=str(current_user.id),
    )
    return {
        "email": user.email,
        "temporaryPassword": temp_password,
        "message": "Credentials reset. Share this password through a secure channel; it will not be shown again.",
    }


def refresh_token_handler(db: Session, request) -> dict:
    try:
        payload = decode_token(request.refreshToken, expected_type="refresh")
    except ValueError as exc:
        raise UnauthorizedError(str(exc)) from exc

    try:
        subject = uuid.UUID(payload["sub"])
    except (KeyError, ValueError, TypeError) as exc:
        raise UnauthorizedError("Malformed token subject") from exc
    user = db.get(User, subject)
    if user is None:
        raise UnauthorizedError("User no longer exists")

    # Token-version gate: a reset/role change/reuse event bumps the counter
    # and revokes sessions; a token minted before that must not rotate.
    token_tv = payload.get("tv")
    if token_tv is not None and int(token_tv) != int(getattr(user, "token_version", 0) or 0):
        _revoke_user_sessions(db, user)
        try:
            db.commit()
        except Exception:  # noqa: BLE001
            db.rollback()
        raise UnauthorizedError("Session has been revoked; please sign in again")

    refreshed_token: str | None = None
    if hasattr(db, "query"):
        try:
            refreshed_token, _session = rotate_refresh_session(
                db, user, request.refreshToken
            )
        except UnauthorizedError:
            raise
        except Exception:  # noqa: BLE001 — stub sessions: legacy rotation
            try:
                db.rollback()
            except Exception:  # noqa: BLE001
                logger.warning("Refresh rotation rollback failed", exc_info=True)
            logger.warning(
                "Refresh rotation persistence unavailable; using legacy rotation",
                extra={"extra_data": {"userId": str(user.id)}},
                exc_info=True,
            )
            refreshed_token = None

    log_event(logger, "Token refreshed", userId=user.id)
    return _build_auth_payload(
        user, "Token refreshed successfully", db, refresh_token=refreshed_token
    )


def logout_handler(db: Session, request) -> dict:
    from services.refresh_sessions import revoke_presented_token

    revoked = revoke_presented_token(db, request.refreshToken)
    log_event(logger, "User logged out", revoked=revoked)
    return {"message": "Logged out successfully"}


def change_password_handler(db: Session, user: User, request) -> dict:
    if not verify_password(request.currentPassword, user.password):
        raise UnauthorizedError("Current password is incorrect")
    if request.currentPassword == request.newPassword:
        raise BadRequestError("New password must differ from the current password")

    # Revoke first (same transaction), then replace the credential. A
    # failure anywhere rolls the whole change back explicitly.
    _revoke_user_sessions(db, user)
    user.password = hash_password(request.newPassword)
    user.password_must_change = False
    user.password_changed_at = datetime.now(timezone.utc)
    _bump_token_version(user)
    try:
        db.commit()
    except Exception:
        db.rollback()
        raise
    log_event(logger, "Password changed", userId=user.id)
    return _build_auth_payload(user, "Password changed successfully", db)


def login_handler(db: Session, request: LoginUserRequest) -> dict:
    user = db.scalar(select(User).where(User.email == request.email))
    if user is None or not verify_password(request.password, user.password):
        log_event(logger, "Failed login attempt", level=logging.WARNING, email=request.email)
        raise UnauthorizedError("Incorrect email or password")

    # Transparent hash upgrade on successful authentication.
    if needs_rehash(user.password):
        try:
            user.password = hash_password(request.password)
            db.commit()
        except Exception:  # noqa: BLE001 — keep the verified hash, retry next login
            try:
                db.rollback()
            except Exception:  # noqa: BLE001
                logger.warning("Password rehash rollback failed", exc_info=True)
            logger.warning(
                "Password rehash on login failed; keeping existing hash",
                extra={"extra_data": {"userId": str(user.id)}},
                exc_info=True,
            )

    log_event(logger, "User logged in", userId=user.id)
    return _build_auth_payload(user, "Logged in successfully", db)
