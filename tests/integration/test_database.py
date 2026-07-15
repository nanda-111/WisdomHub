"""
Integration: Database → SQLAlchemy models + repositories
"""

import sys, os, tempfile
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

# Must set DATABASE_URL BEFORE importing database modules
db_tmp = tempfile.NamedTemporaryFile(suffix=".db", delete=False)
db_tmp.close()
os.environ["DATABASE_URL"] = f"sqlite:///{db_tmp.name}"

import database.models as dm
from database.repositories.task_repo import TaskRepository
from database.repositories.document_repo import DocumentRepository
from storage.models import TaskRecord, DocumentRecord


class TestDatabaseIntegration:
    def setup(self):
        self.tmp_path = db_tmp.name  # string path
        dm.Base.metadata.create_all(bind=dm.engine)

    def teardown(self):
        if dm.SessionLocal:
            dm.SessionLocal.close_all()
        try: os.unlink(self.tmp_path)
        except PermissionError: pass

    def test_task_repo_create_get(self):
        repo = TaskRepository()
        r = TaskRecord(task_id="it1", type="test", status="pending")
        repo.create(r)
        fetched = repo.get("it1")
        assert fetched is not None
        assert fetched.type == "test"

    def test_task_repo_update(self):
        repo = TaskRepository()
        repo.create(TaskRecord(task_id="it2", type="t", status="pending"))
        repo.update("it2", status="done", progress=1.0)
        assert repo.get("it2").status == "done"

    def test_doc_repo(self):
        repo = DocumentRepository()
        repo.create(DocumentRecord(doc_id="id1", source="test.pdf", page_count=3))
        assert repo.get("id1").page_count == 3
        repo.delete("id1")
        assert repo.get("id1") is None


def run():
    t = TestDatabaseIntegration()
    t.setup()
    passed = 0
    tests = [("create_get", t.test_task_repo_create_get), ("update", t.test_task_repo_update), ("doc_repo", t.test_doc_repo)]
    for name, fn in tests:
        try:
            fn()
            print(f"  [OK] {name}")
            passed += 1
        except Exception as e:
            print(f"  [FAIL] {name}: {e}")
    t.teardown()
    print(f"  Total: {passed}/{len(tests)}")
    return passed == len(tests)


if __name__ == "__main__":
    exit(0 if run() else 1)
