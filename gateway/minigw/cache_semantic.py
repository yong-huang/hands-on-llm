"""语义缓存（gateway 实验 15）：换一种说法也能命中。

与精确缓存（14）的级联关系：先查精确哈希（逐字符一致，零成本），再查语义
索引（embedding 余弦相似度 ≥ 阈值）。语义索引：ollama bge-m3 的 /v1/embeddings
（1024 维）向量化查询，numpy 归一化 + 点积做暴力检索（万条内足够）。

阈值标定是本篇的灵魂：不同嵌入模型的相似度分布差异巨大——阈值必须用本机
bge-m3 实测标定（正样本对/负样本对的余弦分布画出来，取分离带的中点），
标定产物写进 README。查寻向量的重复 embed 用 LRU 缓住（同问法反复查不重算）。
"""
from __future__ import annotations

import asyncio
import json
import time
from collections import OrderedDict

import httpx


class VectorIndex:
    """内存向量索引：归一化 + 点积 = 余弦相似度。"""

    def __init__(self, dim: int = 1024, max_items: int = 4096):
        self.dim = dim
        self.max_items = max_items
        self._vectors: list[tuple[str, list[float]]] = []  # (cache_key, vector)
        self._lock = asyncio.Lock()

    async def add(self, cache_key: str, vector: list[float]) -> None:
        async with self._lock:
            self._vectors.append((cache_key, vector))
            if len(self._vectors) > self.max_items:
                self._vectors = self._vectors[-self.max_items // 2:]

    async def search(self, vector: list[float], top_k: int = 1) -> list[tuple[str, float]]:
        """返回 [(cache_key, cosine)]，按相似度降序。"""
        norm = _norm(vector)
        if norm == 0:
            return []
        q = [x / norm for x in vector]
        async with self._lock:
            scored = []
            for key, vec in self._vectors:
                n = _norm(vec)
                if n == 0:
                    continue
                score = sum(a * b for a, b in zip(q, [x / n for x in vec]))
                scored.append((key, score))
        scored.sort(key=lambda kv: -kv[1])
        return scored[:top_k]


def _norm(v: list[float]) -> float:
    return sum(x * x for x in v) ** 0.5


class SemanticCache:
    """语义缓存层：query → embedding → 检索 → 阈值判定 → 命中返回缓存响应。

    级联契约：精确缓存（14）先查——本层只接管精确 miss 的请求。
    """

    def __init__(self, embed_url: str = "http://127.0.0.1:11434",
                 embed_model: str = "bge-m3", threshold: float = 0.92,
                 max_items: int = 4096):
        self.embed_url = embed_url.rstrip("/")
        self.embed_model = embed_model
        self.threshold = threshold
        self.index = VectorIndex(max_items=max_items)
        self._client = httpx.AsyncClient(trust_env=False, timeout=30.0)
        self._resp_store: dict[str, dict] = {}   # cache_key → 响应 JSON
        self._embed_lru: OrderedDict[str, list[float]] = OrderedDict()
        self._embed_lru_size = 512
        self.hits = 0
        self.misses = 0

    async def embed(self, text: str) -> list[float]:
        cached = self._embed_lru.get(text)
        if cached is not None:
            self._embed_lru.move_to_end(text)
            return cached
        r = await self._client.post(f"{self.embed_url}/v1/embeddings",
                              json={"model": self.embed_model, "input": text})
        r.raise_for_status()
        vec = r.json()["data"][0]["embedding"]
        self._embed_lru[text] = vec
        if len(self._embed_lru) > self._embed_lru_size:
            self._embed_lru.popitem(last=False)
        return vec

    async def lookup(self, query: str) -> tuple[str | None, float]:
        """返回 (cache_key|None, 相似度)。命中判定：cos ≥ threshold。"""
        vec = await self.embed(query)
        scored = await self.index.search(vec, top_k=1)
        if scored and scored[0][1] >= self.threshold:
            self.hits += 1
            return scored[0]
        self.misses += 1
        return None, (scored[0][1] if scored else 0.0)

    async def store(self, query: str, cache_key: str, response: dict) -> None:
        vec = await self.embed(query)
        await self.index.add(cache_key, vec)
        self._resp_store[cache_key] = response

    def get_response(self, cache_key: str) -> dict | None:
        return self._resp_store.get(cache_key)

    def snapshot(self) -> dict:
        return {"items": len(self.index._vectors), "threshold": self.threshold,
                "hits": self.hits, "misses": self.misses}

    async def aclose(self) -> None:
        await self._client.aclose()


def dump_threshold_report(pairs: list[dict], path: str) -> None:
    """阈值标定报告：正/负样本对的余弦分布落盘。"""
    with open(path, "w", encoding="utf-8") as f:
        json.dump(pairs, f, ensure_ascii=False, indent=2)
