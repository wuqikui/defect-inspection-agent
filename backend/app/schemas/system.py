# -*- coding: utf-8 -*-
"""系统 / 模型状态相关数据模型。"""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class ApiKeyUpdateRequest(BaseModel):
    """保存提供方 API Key 请求体。"""

    api_key: str = Field(min_length=8, max_length=256, description="明文 API Key")


class ProviderSelectRequest(BaseModel):
    """设为默认提供方请求体。"""

    role: Literal["text", "vision"] = Field(description="角色：文本模型 / 视觉模型")
