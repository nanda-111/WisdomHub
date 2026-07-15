"""
测试 storage/ — Database + Repositories
"""

import sys, os, tempfile
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent.parent))

from storage.database import Database
from storage.models import TaskRecord, DocumentRecord
from database.repositories.task_repo import TaskRepository
from database.repositories.document_repo import DocumentRepository


class TestDatabase:
    def test_init_creates_tables(self):
        tmp = tempfile.NamedTemporaryFile(suffix=".db", delete=False)
        tmp.close()
        try:
            db = Database(tmp.name)
            tables = db.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
            names = [t[0] for t in tables]
            assert "tasks" in names
            assert "documents" in names
            assert "sessions" in names
            db.close()
        finally:
            os.unlink(tmp.name)


class TestTaskRepository:
    def setup(self):
        self.tmp = tempfile.NamedTemporaryFile(suffix=".db", delete=False)
        self.tmp.close()
        from storage.database import _db
        import storage.database as sd
        sd._db = Database(self.tmp.name)
        self.repo = TaskRepository()

    def teardown(self):
        import storage.database as sd
        if sd._db:
            sd._db.close()
            sd._db = None
        try:
            os.unlink(self.tmp.name)
        except PermissionError:
            pass  # Windows may still hold lock briefly

    def test_create_and_get(self):
        r = TaskRecord(task_id="t1", type="test", status="pending")
        self.repo.create(r)
        fetched = self.repo.get("t1")
        assert fetched is not None
        assert fetched.task_id == "t1"

    def test_update(self):
        self.repo.create(TaskRecord(task_id="t2", type="test", status="pending"))
        self.repo.update("t2", status="running", progress=0.5)
        t = self.repo.get("t2")
        assert t.status == "running"
        assert t.progress == 0.5

    def test_list_all(self):
        self.repo.create(TaskRecord(task_id="a1", type="x"))
        self.repo.create(TaskRecord(task_id="a2", type="y"))
        assert len(self.repo.list_all()) >= 2


class TestDocumentRepository:
    def setup(self):
        self.tmp = tempfile.NamedTemporaryFile(suffix=".db", delete=False)
        self.tmp.close()
        import storage.database as sd
        sd._db = Database(self.tmp.name)
        self.repo = DocumentRepository()

    def teardown(self):
        import storage.database as sd
        if sd._db:
            sd._db.close()
            sd._db = None
        try:
            os.unlink(self.tmp.name)
        except PermissionError:
            pass  # Windows may still hold lock briefly

    def test_create_and_get(self):
        r = DocumentRecord(doc_id="d1", source="test.pdf", page_count=5)
        self.repo.create(r)
        assert self.repo.get("d1").page_count == 5

    def test_delete(self):
        self.repo.create(DocumentRecord(doc_id="d2"))
        assert self.repo.delete("d2") is True
        assert self.repo.get("d2") is None


def run_tests():
    db_tests = TestDatabase()

    # Manual fixture management for repo tests
    all_tests = [
        ("test_init_creates_tables", lambda: db_tests.test_init_creates_tables()),
    ]

    tr = TestTaskRepository()
    tr.setup()
    all_tests += [
        ("TaskRepo: create_and_get", tr.test_create_and_get),
        ("TaskRepo: update", tr.test_update),
        ("TaskRepo: list_all", tr.test_list_all),
    ]

    dr = TestDocumentRepository()
    dr.setup()
    all_tests += [
        ("DocRepo: create_and_get", dr.test_create_and_get),
        ("DocRepo: delete", dr.test_delete),
    ]

    passed = 0
    for name, func in all_tests:
        try:
            func()
            print(f"  [OK] {name}")
            passed += 1
        except Exception as e:
            print(f"  [FAIL] {name}: {e}")

    tr.teardown()
    dr.teardown()

    print(f"\n  Total: {passed}/{len(all_tests)}")
    return passed == len(all_tests)


if __name__ == "__main__":
    ok = run_tests()
    exit(0 if ok else 1)
