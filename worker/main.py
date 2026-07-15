"""
WisdomHub — Worker Entry Point

启动:
    python worker/main.py

Docker:
    CMD ["python", "worker/main.py"]
"""

import os, sys, signal, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from utils.logger import get_logger, configure_logging

configure_logging(log_level=os.environ.get("WISDOMHUB_LOG_LEVEL", "INFO"))
logger = get_logger(__name__)


def main():
    logger.info("WisdomHub Worker starting...")

    # Init DB
    try:
        from database.models import init_db
        init_db()
        logger.info("Database initialized")
    except Exception as e:
        logger.warning("Database init failed (non-fatal): %s", e)

    # Init Queue
    try:
        from task_queue.task_queue import get_queue
        queue = get_queue()
        logger.info("Task queue: %s", type(queue).__name__)
    except Exception as e:
        logger.error("Task queue init failed: %s", e)
        return

    # Init TaskWorker
    from worker.task_worker import TaskWorker
    from database.repositories.task_repo import TaskRepository

    worker = TaskWorker(task_repo=TaskRepository(), poll_interval=2.0)

    # Register handlers
    def handle_document_index(task):
        from worker.task_worker import process_document_task
        return process_document_task(task)

    worker.handlers["document_index"] = handle_document_index

    # Graceful shutdown
    def shutdown(signum, frame):
        logger.info("Worker shutting down (signal %s)...", signum)
        worker.stop()
        sys.exit(0)

    signal.signal(signal.SIGINT, shutdown)
    signal.signal(signal.SIGTERM, shutdown)

    worker.start()
    logger.info("Worker running. Press Ctrl+C to stop.")

    try:
        while True:
            time.sleep(10)
    except KeyboardInterrupt:
        shutdown(None, None)


if __name__ == "__main__":
    main()
