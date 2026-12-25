from __future__ import annotations

import uuid
from typing import Literal, TypeAlias

from pydantic import AnyUrl, BaseModel, Field, JsonValue


class TextContent(BaseModel):
    type: Literal["text"]
    text: str


class ImageContent(BaseModel):
    type: Literal["image"]
    data: str
    mimeType: str


class AudioContent(BaseModel):
    type: Literal["audio"]
    data: str
    mimeType: str


class ResourceLink(BaseModel):
    type: Literal["resource_link"]
    name: str
    title: str | None = None
    uri: AnyUrl
    description: str | None = None
    mimeType: str | None = None
    size: int | None = None


class TextResourceContents(BaseModel):
    uri: AnyUrl
    mimeType: str | None = None
    text: str


class BlobResourceContents(BaseModel):
    uri: AnyUrl
    mimeType: str | None = None
    blob: str


class EmbeddedResource(BaseModel):
    type: Literal["resource"]
    resource: TextResourceContents | BlobResourceContents


ContentBlock: TypeAlias = (
    TextContent | ImageContent | AudioContent | ResourceLink | EmbeddedResource
)


class PromptMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: ContentBlock


class Tool(BaseModel):
    name: str
    description: str | None = None
    inputSchema: dict[str, JsonValue]


class ToolCall(BaseModel):
    name: str
    arguments: dict[str, JsonValue] | str | None = None
    id: str = Field(default_factory=lambda: str(uuid.uuid4()))


class ToolResult(BaseModel):
    content: list[ContentBlock]
    structuredContent: dict[str, JsonValue] | None = None
    isError: bool = False
    call_id: str | None = None
