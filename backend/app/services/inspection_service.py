# -*- coding: utf-8 -*-
"""
检测任务编排服务
================
职责：
1. 接收单张任意尺寸工业图片（安全校验、解码验证、大图像素安全阀）；
2. 创建检测任务（SQLite 行 + 进度字段），后台异步执行；
3. 执行前做“冲突门禁”（仍有未解决规则冲突则拒绝检测）；
4. 组装检测规则上下文（active 结构化规则 + RAG 检索片段）；
5. 调用视觉检测器（滑窗 / 模型 / CV / 分割），实时回写进度；
6. 为每个缺陷附加 RAG 规则依据（相似度 + 文档名 + 页码，可解释）；
7. 生成文字结论与标注图，完成后落库；支持历史查询与详情轮询。
"""
from __future__ import annotations

import asyncio
import json
import shutil
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, BinaryIO, Dict, List, Set

from PIL import Image

from app.config import settings
from app.core.exceptions import (
    AppException,
    ImageProcessError,
    ModelCallError,
    NotFoundError,
    ValidationError,
)
from app.core.security import safe_join, validate_image
from app.db.database import db, utcnow_iso
from app.services.conflict_service import conflict_service
from app.services.vector_store import vector_store
from app.services.vision.annotator import save_annotated
from app.services.vision.detector import defect_detector

# 支持的图像格式 → PIL format 映射（解码验证用）
_PIL_FORMATS = {"JPEG", "PNG", "BMP", "TIFF", "WEBP"}
_NO_DEFECT_SUMMARY = "本次检测未检出缺陷，放行请按现场质检标准确认。"
Image.MAX_IMAGE_PIXELS = settings.image_max_pixels or None


class InspectionService:
    """检测任务创建 / 执行 / 查询 / 历史。"""

    def __init__(self) -> None:
        self._tasks: Set[asyncio.Task] = set()
        self._uploading = 0
        self._workers = asyncio.Semaphore(settings.inspection_workers)

    @asynccontextmanager
    async def admit_upload(self):
        """在解析上传体之前限制每进程正在上传和已接收的任务数。"""
        capacity = settings.inspection_workers + settings.inspection_pending_limit
        if len(self._tasks) + self._uploading >= capacity:
            raise AppException("检测任务已满，请稍后重试。", "inspection_busy", 503)
        self._uploading += 1
        try:
            yield
        finally:
            self._uploading -= 1

    async def submit(self, filename: str, source: BinaryIO) -> str:
        job_id = await asyncio.to_thread(self.create_job, filename, source)
        task = asyncio.create_task(self._run_with_slot(job_id))
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)
        return job_id

    async def _run_with_slot(self, job_id: str) -> None:
        async with self._workers:
            await self.run_job(job_id)

    async def drain(self) -> None:
        if self._tasks:
            await asyncio.gather(*self._tasks)

    # ------------------------------------------------------------------
    # 创建任务
    # ------------------------------------------------------------------
    def create_job(self, filename: str, source: BinaryIO) -> str:
        """
        校验并落盘待测图片，创建 processing 状态的检测任务。

        :return: job_id
        """
        conflict_service.ensure_no_pending()
        size = source.seek(0, 2)
        source.seek(0)
        ext = validate_image(filename, source.read(16), size)
        source.seek(0)
        with self._open_image(source) as image:
            width, height = image.size
        source.seek(0)

        job_id = uuid.uuid4().hex
        stored_image = f"{job_id}{ext}"
        img_path = safe_join(settings.result_dir, stored_image)
        try:
            with img_path.open("wb") as output:
                shutil.copyfileobj(source, output, length=1024 * 1024)
            db.execute(
                """INSERT INTO inspection_jobs
                   (id, image_name, stored_image, width, height, status,
                    progress, stage, created_at)
                   VALUES (?,?,?,?,?,?,?,?,?)""",
                (
                    job_id, filename, stored_image, width, height,
                    "processing", 0, "等待开始…", utcnow_iso(),
                ),
            )
        except Exception:
            img_path.unlink(missing_ok=True)
            raise
        return job_id

    # ------------------------------------------------------------------
    # 执行检测
    # ------------------------------------------------------------------
    async def run_job(self, job_id: str) -> None:
        """完整检测流水线（任何异常都会落为 failed 状态并写友好提示）。"""
        try:
            job = self._get_job_row(job_id)
            # 0) 门禁：必须有规则文档且无未解决冲突
            conflict_service.ensure_no_pending()
            if db.count_documents() == 0:
                raise ValidationError("请先上传至少一份缺陷检测规则文档。")

            await self._inspect_job(job)
        except Exception as exc:  # noqa: BLE001
            message = exc.message if isinstance(exc, AppException) else f"检测失败：{exc}"
            db.execute(
                """UPDATE inspection_jobs
                      SET status='failed', progress=100, stage='检测失败',
                          error_message=?, completed_at=?
                    WHERE id=?""",
                (message, utcnow_iso(), job_id),
            )

    async def _inspect_job(self, job: Dict[str, Any]) -> None:
        job_id = job["id"]
        last_percent = 0

        async def progress(percent: int, stage: str) -> None:
            nonlocal last_percent
            if percent > last_percent:
                db.execute(
                    "UPDATE inspection_jobs SET progress=?, stage=? WHERE id=?",
                    (percent, stage, job_id),
                )
                last_percent = percent

        await progress(2, "检索规则知识库…")
        rule_context, known_types, excluded_docs = await asyncio.to_thread(self._build_rule_context)

        with await asyncio.to_thread(self._load_job_image, job) as image:
            result = await defect_detector.detect(
                image=image,
                rule_context=rule_context,
                known_defect_types=known_types,
                progress=progress,
            )
            defects = result["defects"]

            await progress(99, "匹配规则依据与生成标注…")
            evidences = await asyncio.to_thread(
                self._collect_evidences,
                list(dict.fromkeys(d["defect_type"] for d in defects)),
                excluded_docs,
            )
            for defect in defects:
                defect["evidences"] = evidences.get(defect["defect_type"], [])
            summary = self._compose_summary(defects, result["engine"])

            # 5) 绘制并保存标注图
            annotated_name = f"{job_id}_annotated.jpg"
            annotated_path = safe_join(settings.result_dir, annotated_name)
            await asyncio.to_thread(
                save_annotated, image, defects, annotated_path
            )

            # 6) 落库
            db.insert_job_result(
                {
                    "id": job_id,
                    "status": "completed",
                    "progress": 100,
                    "stage": "检测完成",
                    "has_defect": bool(defects),
                    "summary": summary,
                    "defects": defects,
                    "annotated_path": annotated_name,
                    "width": image.size[0],
                    "height": image.size[1],
                }
            )

    # ------------------------------------------------------------------
    # 查询
    # ------------------------------------------------------------------
    def get_job(self, job_id: str) -> Dict[str, Any]:
        """获取任务详情（含结构化检测结果，供前端轮询与结果页使用）。"""
        row = self._get_job_row(job_id)
        return self._hydrate(row)

    def list_history(self, limit: int = 50) -> List[Dict[str, Any]]:
        """检测历史（仅已完成任务，倒序）。"""
        rows = db.query_all(
            """SELECT * FROM inspection_jobs
                WHERE status='completed'
                ORDER BY created_at DESC LIMIT ?""",
            (max(1, min(limit, 200)),),
        )
        items = []
        for row in rows:
            defects = json.loads(row["result_json"] or "[]")
            items.append(
                {
                    "id": row["id"],
                    "image_name": row["image_name"],
                    "width": row["width"],
                    "height": row["height"],
                    "has_defect": bool(row["has_defect"]),
                    "defect_count": len(defects),
                    "summary": row["summary"] if row["has_defect"] else _NO_DEFECT_SUMMARY,
                    "created_at": row["created_at"],
                    "annotated_url": f"/api/inspection/results/{row['annotated_path']}"
                    if row["annotated_path"]
                    else "",
                }
            )
        return items

    # ------------------------------------------------------------------
    # 内部工具
    # ------------------------------------------------------------------
    @staticmethod
    def _open_image(source: BinaryIO | Path) -> Image.Image:
        """读取并检查图片头；真正的解码在取得检测名额后执行。"""
        try:
            image = Image.open(source)
        except Image.DecompressionBombError as exc:
            raise ImageProcessError("图像像素总量超过安全上限，请缩小后重新上传。") from exc
        except Exception as exc:  # noqa: BLE001
            raise ImageProcessError(f"图像无法解码，可能已损坏：{exc}") from exc
        try:
            if image.format not in _PIL_FORMATS:
                raise ValidationError(f"暂不支持的图像格式：{image.format}")
            if min(image.size) < 16:
                raise ValidationError("图像尺寸过小（短边至少 16 像素）。")
            limit = settings.image_max_pixels
            if limit and image.width * image.height > limit:
                raise ImageProcessError("图像像素总量超过安全上限，请缩小后重新上传。")
        except AppException:
            if isinstance(source, Path):
                image.close()
            raise
        return image

    @staticmethod
    def _load_job_image(job: Dict) -> Image.Image:
        """从 results 目录读取任务原图。"""
        path = safe_join(settings.result_dir, job["stored_image"])
        if not path.exists():
            raise NotFoundError("待测图片文件已丢失。")
        image = InspectionService._open_image(path)
        try:
            image.load()
        except Exception as exc:
            image.close()
            raise ImageProcessError("图像无法完整解码，可能已损坏。") from exc
        return image

    @staticmethod
    def _build_rule_context() -> tuple[str, List[str], List[str]]:
        """返回规则文本、缺陷类型及排除的原文文档。结构化规则优先占用上下文预算。"""
        stored = db.query_all("SELECT doc_id, defect_type, content, status FROM rules")
        rules = [row for row in stored if row["status"] == "active"]
        # 一个原文切片可能混有多个规则，无法安全删去其中已被裁决淘汰的句子。
        excluded_docs = sorted({row["doc_id"] for row in stored if row["status"] == "superseded"})
        if not rules:
            # 没有结构化规则时（LLM 抽取为空）退化为纯 RAG 片段
            chunks = InspectionService._retrieve(
                ["工业产品表面缺陷 判定标准 气孔 划痕"], 6, excluded_docs
            )[0]
            context = "\n".join(
                f"- [{c.metadata.get('doc_name', '')}] {c.text}" for c in chunks
            )
            return context or "（未检索到明确规则，请按通用工业表面缺陷经验判断）", [], excluded_docs

        types = sorted({r["defect_type"] for r in rules})
        lines = [f"- 【{r['defect_type']}】{r['content']}" for r in rules]
        # 对每种类型补充最相关的原文片段
        extras: List[str] = []
        # 文本前缀跨缺陷类型去重，也减少与结构化规则重叠的片段。
        seen_keys: Set[str] = {r["content"][:64] for r in rules}
        matches = InspectionService._retrieve(
            [f"{dtype} 判定标准" for dtype in types], 2, excluded_docs
        )
        for dtype, hits in zip(types, matches):
            for hit in hits:
                dedup_key = hit.text[:64]
                if dedup_key in seen_keys:
                    continue
                seen_keys.add(dedup_key)
                extras.append(
                    f"- 【{dtype}·补充·{hit.metadata.get('doc_name', '')}"
                    f"{hit.metadata.get('source_location', '')}】{hit.text}"
                )
        budget = 12000
        context = "检测规则（必须严格遵守）：\n" + "\n".join(lines)
        if extras:
            supplement = "\n\n规则原文补充：\n"
            remaining = budget - len(context) - len(supplement)
            kept: List[str] = []
            for line in extras:
                if len(line) + 1 > remaining:  # +1 给换行符
                    break
                kept.append(line)
                remaining -= len(line) + 1
            if kept:
                context += supplement + "\n".join(kept)
        return context[:budget], types, excluded_docs

    @staticmethod
    def _retrieve(queries: List[str], top_k: int, excluded_docs: List[str]):
        try:
            return vector_store.query_many(queries, top_k, excluded_docs=excluded_docs)
        except ModelCallError:
            # Embedding 服务不可用时，保留结构化规则与视觉结果。
            return [[] for _ in queries]

    @staticmethod
    def _collect_evidences(
        types: List[str], excluded_docs: List[str]
    ) -> Dict[str, List[Dict[str, Any]]]:
        matches = InspectionService._retrieve(
            [f"{dtype} 缺陷 判定标准 阈值" for dtype in types], 3, excluded_docs
        )
        return {
            dtype: [
                {
                    "doc_name": hit.metadata.get("doc_name", "未知文档"),
                    "source_location": hit.metadata.get("source_location", ""),
                    "content": hit.text[:500],
                    "similarity": hit.similarity,
                }
                for hit in hits
            ]
            for dtype, hits in zip(types, matches)
        }

    # 检测引擎展示名（engine 标识 → 人类可读描述）
    _ENGINE_LABELS = {
        "vlm": "本地定位+多模态大模型裁决",
        "yolo": "本地深度模型（PatchCore 哨兵 + YOLO-World 定位）",
        "cv": "经典视觉算法（离线兜底）",
    }

    def _compose_summary(self, defects: List[Dict], engine: str) -> str:
        """直接汇总检测结果，避免为生成结论额外调用模型。"""
        if not defects:
            return _NO_DEFECT_SUMMARY
        # 类型聚合统计
        counter: Dict[str, int] = {}
        for d in defects:
            counter[d["defect_type"]] = counter.get(d["defect_type"], 0) + 1
        type_text = "、".join(f"{k}×{v}" for k, v in counter.items())
        engine_label = self._ENGINE_LABELS.get(engine, engine)
        pending = sum(bool(d.get("review_pending")) for d in defects)
        pending_text = f"其中 {pending} 处未完成云端审核。" if pending else ""
        return (
            f"共标记 {len(defects)} 处缺陷候选：{type_text}。{pending_text}"
            f"检测引擎：{engine_label}，请结合标注框与相关规则复核。"
        )

    @staticmethod
    def _get_job_row(job_id: str) -> Dict[str, Any]:
        row = db.query_one(
            "SELECT * FROM inspection_jobs WHERE id=?", (job_id,)
        )
        if not row:
            raise NotFoundError("检测任务不存在。")
        return row

    @staticmethod
    def _serialize_defect(defect: Dict[str, Any]) -> Dict[str, Any]:
        """
        把检测引擎内部缺陷结构转换为 API 约定结构：
        bbox 由内部的 [x, y, w, h] 列表转换为 {x, y, width, height} 对象。
        """
        bbox = defect.get("bbox") or [0, 0, 0, 0]
        x, y, w, h = (int(v) for v in bbox[:4])
        polygon = defect.get("mask_polygon")
        if polygon:
            # OpenCV / numpy 元素统一转成 Python int，保证 JSON / Pydantic 兼容
            polygon = [[int(p[0]), int(p[1])] for p in polygon]
        return {
            "defect_type": defect.get("defect_type", "未知缺陷"),
            "confidence": float(defect.get("confidence", 0.0)),
            "bbox": {"x": x, "y": y, "width": w, "height": h},
            "segmentation_available": bool(
                defect.get("segmentation_available", polygon)
            ),
            "mask_polygon": polygon,
            "description": defect.get("description", ""),
            "evidences": defect.get("evidences") or [],
            "review_pending": bool(defect.get("review_pending")),
            "tile_index": int(defect.get("tile_index", -1)),
        }

    @staticmethod
    def _hydrate(row: Dict[str, Any]) -> Dict[str, Any]:
        """把数据库行转换为 API 返回结构（解析结果 JSON、补图片 URL）。"""
        raw_defects = json.loads(row.get("result_json") or "[]")
        defects = [
            InspectionService._serialize_defect(d) for d in raw_defects
        ]
        return {
            "id": row["id"],
            "image_name": row["image_name"],
            "width": row["width"],
            "height": row["height"],
            "status": row["status"],
            "progress": row["progress"],
            "stage": row["stage"],
            "has_defect": bool(row["has_defect"]),
            "summary": _NO_DEFECT_SUMMARY
            if row["status"] == "completed" and not row["has_defect"] else row["summary"],
            "defects": defects,
            "error_message": row["error_message"],
            "created_at": row["created_at"],
            "completed_at": row.get("completed_at", ""),
            "image_url": f"/api/inspection/image/{row['id']}",
            "annotated_url": f"/api/inspection/results/{row['annotated_path']}"
            if row["annotated_path"]
            else "",
        }


# 全局单例
inspection_service = InspectionService()
