# -*- coding: utf-8 -*-
# 模块作用：定义 FastAPI 接口的输入输出数据结构，确保请求格式清晰、可验证。
# 输入：推荐请求体（用户数值/类别特征、查询、候选广告文本等）。
# 输出：排序后的广告列表及点击概率。
# 核心原理：使用 Pydantic 校验字段并提供默认值，避免在线数据质量问题。

from typing import Dict, List, Optional

from pydantic import BaseModel, Field


class Candidate(BaseModel):
    ad_id: int
    text: str = ""


class RecommendRequest(BaseModel):
    query: str = Field("", description="用户检索意图或上下文")
    num_features: Dict[str, float] = Field(default_factory=dict, description="数值特征，键需匹配 meta.json 的 num_cols")
    cat_features: Dict[str, str] = Field(default_factory=dict, description="类别特征，键需匹配 meta.json 的 cat_cols")
    history: List[str] = Field(default_factory=list, description="用户历史行为（广告文本或 ID 字符串）")
    candidates: Optional[List[Candidate]] = None
    top_k: int = 20


class RankedAd(BaseModel):
    ad_id: int
    score: float
    source: str = "fusion"


class RecommendResponse(BaseModel):
    items: List[RankedAd]
