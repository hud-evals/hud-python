from __future__ import annotations

import uuid
from typing import Literal, TypeAlias

from pydantic import AnyUrl, BaseModel, ConfigDict, Field, JsonValue


class TextContent(BaseModel):
    type: Literal["text"] = "text"
    text: str


class ImageContent(BaseModel):
    type: Literal["image"] = "image"
    data: str
    mime_type: str


class AudioContent(BaseModel):
    type: Literal["audio"] = "audio"
    data: str
    mime_type: str


class ResourceLink(BaseModel):
    type: Literal["resource_link"] = "resource_link"
    name: str
    title: str | None = None
    uri: AnyUrl
    description: str | None = None
    mime_type: str | None = None
    size: int | None = None


class TextResourceContents(BaseModel):
    uri: AnyUrl
    mime_type: str | None = None
    text: str


class BlobResourceContents(BaseModel):
    uri: AnyUrl
    mime_type: str | None = None
    blob: str


class EmbeddedResource(BaseModel):
    type: Literal["resource"] = "resource"
    resource: TextResourceContents | BlobResourceContents


ContentBlock: TypeAlias = (
    TextContent | ImageContent | AudioContent | ResourceLink | EmbeddedResource
)


class PromptMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: ContentBlock


class ToolCall(BaseModel):
    name: str
    arguments: dict[str, JsonValue] | str | None = None
    id: str = Field(default_factory=lambda: str(uuid.uuid4()))


class ToolResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    content: list[ContentBlock]
    structured_content: dict[str, JsonValue] | None = None
    is_error: bool = False
