"""
WisdomHub — FastAPI Application Entry Point

启动:
    python main.py
    uvicorn main:app --host 0.0.0.0 --port 8000 --reload

环境变量:
    WISDOMHUB_HOST=0.0.0.0
    WISDOMHUB_PORT=8000
    WISDOMHUB_LOG_LEVEL=INFO
"""

import os
import sys
from contextlib import asynccontextmanager
from pathlib import Path

# 确保项目根在 sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent))

from utils.logger import get_logger, configure_logging

# ---- 日志 ----
log_level = os.environ.get("WISDOMHUB_LOG_LEVEL", "INFO")
configure_logging(log_level=log_level)
logger = get_logger(__name__)


# ---- 应用生命周期 ----

@asynccontextmanager
async def lifespan(app):
    """FastAPI 生命周期管理"""
    logger.info("WisdomHub 启动中...")
    logger.info("日志级别: %s", log_level)

    # 启动时初始化 (预加载 Provider 等)
    try:
        from api.deps import get_chat_service, get_task_service
        get_chat_service()  # 预初始化
        get_task_service()
        logger.info("Service 初始化完成")
    except Exception as e:
        logger.warning("Service 预初始化失败 (非致命): %s", e)

    yield  # 应用运行中

    # 关闭时清理
    logger.info("WisdomHub 关闭中...")
    try:
        from utils.device import clear_gpu_cache
        clear_gpu_cache()
    except Exception:
        pass
    logger.info("WisdomHub 已关闭")


# ---- FastAPI App ----

try:
    from fastapi import FastAPI
    from fastapi.middleware.cors import CORSMiddleware

    app = FastAPI(
        title="WisdomHub API",
        description="Multi-Agent Document Understanding Platform",
        version="2.0.0",
        lifespan=lifespan,
    )

    # CORS
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # 注册路由
    try:
        from api.routes.chat import router as chat_router
        if chat_router:
            app.include_router(chat_router)
            logger.info("路由已注册: /api/v1/chat")
    except Exception as e:
        logger.warning("chat 路由注册失败: %s", e)

    try:
        from api.routes.document import router as doc_router
        if doc_router:
            app.include_router(doc_router)
            logger.info("路由已注册: /api/v1/document")
    except Exception as e:
        logger.warning("document 路由注册失败: %s", e)

    try:
        from api.routes.task import router as task_router
        if task_router:
            app.include_router(task_router)
            logger.info("路由已注册: /api/v1/task")
    except Exception as e:
        logger.warning("task 路由注册失败: %s", e)

    # ---- 根路径 + Health ----

    @app.get("/")
    async def root():
        return {
            "service": "WisdomHub API",
            "version": "2.0.0",
            "docs": "/docs",
            "health": "/health",
        }

    @app.get("/health")
    async def health():
        return {
            "status": "healthy",
            "version": "2.0.0",
            "timestamp": __import__("datetime").datetime.now().isoformat(),
        }

    @app.get("/readiness")
    async def readiness():
        """Kubernetes readiness probe — 检查关键依赖"""
        checks = {}
        try:
            from storage.database import get_db
            get_db().execute("SELECT 1")
            checks["database"] = "ok"
        except Exception as e:
            checks["database"] = f"error: {e}"

        try:
            from task_queue.task_queue import get_queue
            q = get_queue()
            checks["queue"] = f"ok ({type(q).__name__})"
        except Exception as e:
            checks["queue"] = f"error: {e}"

        all_ok = all(v == "ok" or v.startswith("ok") for v in checks.values())
        return {
            "status": "ready" if all_ok else "not_ready",
            "checks": checks,
        }

    @app.get("/liveness")
    async def liveness():
        """Kubernetes liveness probe — 最简单的存活检查"""
        return {"status": "alive"}

except ImportError:
    # FastAPI 未安装时的回退
    logger.warning("FastAPI 未安装。运行: pip install fastapi uvicorn")
    app = None


# ---- 入口 ----

if __name__ == "__main__":
    import uvicorn

    host = os.environ.get("WISDOMHUB_HOST", "0.0.0.0")
    port = int(os.environ.get("WISDOMHUB_PORT", "8000"))

    logger.info("启动 WisdomHub API 服务: %s:%s", host, port)
    logger.info("API 文档: http://%s:%s/docs", host, port)

    uvicorn.run(
        "main:app",
        host=host,
        port=port,
        reload=True,
        log_level=log_level.lower(),
        reload_dirs = ["api", "core", "utils", "workflow"]  # 改成你实际的源码文件夹
    )
