"""AI gateway/model config response DTOs."""

from pydantic import BaseModel


class GatewayEntry(BaseModel):
    id: str
    name: str
    displayName: str
    baseUrl: str | None = None
    isDefault: bool = False
    active: bool = True
    hasApiKey: bool = False


class GatewayListResponse(BaseModel):
    gateways: list[GatewayEntry] = []


class ModelCatalogEntry(BaseModel):
    id: str
    gatewayId: str
    model: str
    displayName: str
    modality: str
    allowed: bool
    active: bool = True
    inputPerM: float | None = None
    outputPerM: float | None = None


class ModelCatalogResponse(BaseModel):
    models: list[ModelCatalogEntry] = []


class TaskChainEntry(BaseModel):
    task: str
    source: str          # org | global
    chain: list[dict | None] = []


class TaskChainResponse(BaseModel):
    gatewayId: str = ""
    tasks: list[TaskChainEntry] = []


class OrgModelConfigResponse(BaseModel):
    organizationId: str
    tasks: list[TaskChainEntry] = []
