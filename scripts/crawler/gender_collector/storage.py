from __future__ import annotations

from datetime import datetime, timezone
from collections import defaultdict
import hashlib
import hmac
import json
import os
from pathlib import Path
import secrets
import sqlite3
import uuid

TABLES = {"search_runs":"search_run_id", "search_hits":"hit_id", "posts":"video_id", "comments":"comment_key", "media_assets":"asset_id",
          "relevance_annotations":"annotation_id"}
SECRET_KEYS = {"cookie", "cookies", "authorization", "access_token", "access-token", "refresh_token", "client_secret", "password", "sessionid", "sessionid_ss", "token"}


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sanitize(value):
    if isinstance(value, dict):
        return {k: ("[REDACTED]" if k.lower() in SECRET_KEYS else sanitize(v)) for k,v in value.items()}
    if isinstance(value, list):
        return [sanitize(v) for v in value]
    return value


class Store:
    def __init__(self, config):
        self.config = config
        self._comment_ids_by_batch = {}
        self.root = config.root
        for subdir in ("raw", "media", "derived", "annotations", "logs", "manifests"):
            (self.root / subdir).mkdir(parents=True, exist_ok=True, mode=0o700)
        config.private.mkdir(parents=True, exist_ok=True, mode=0o700)
        key_path = config.private / "anonymous.key"
        if not key_path.exists():
            fd = os.open(key_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            with os.fdopen(fd, "wb") as handle:
                handle.write(secrets.token_bytes(32))
        self.key = key_path.read_bytes()
        if len(self.key) != 32:
            raise ValueError("anonymous.key 必须为 32 字节；不可更换现有数据的匿名化密钥")
        self.mapping = sqlite3.connect(config.private / "identity_mapping.sqlite")
        self.mapping.execute("CREATE TABLE IF NOT EXISTS identities (original TEXT PRIMARY KEY, anonymous TEXT UNIQUE)")
        self.db = sqlite3.connect(self.root / "manifests/state.sqlite")
        self.db.row_factory = sqlite3.Row
        self.db.execute("PRAGMA foreign_keys=ON")
        self.db.execute("PRAGMA busy_timeout=5000")
        for table in TABLES:
            self.db.execute(f"CREATE TABLE IF NOT EXISTS {table} (id TEXT PRIMARY KEY, record TEXT NOT NULL)")
        self.db.executescript("""
        CREATE TABLE IF NOT EXISTS batches (id TEXT PRIMARY KEY, mode TEXT NOT NULL, status TEXT NOT NULL, record TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS candidates (batch_id TEXT, video_id TEXT, group_name TEXT, PRIMARY KEY(batch_id,video_id));
        CREATE TABLE IF NOT EXISTS checkpoints (batch_id TEXT, job TEXT, status TEXT, record TEXT, PRIMARY KEY(batch_id,job));
        """)
        self.db.commit()
        for path in (key_path, config.private / "identity_mapping.sqlite", self.root / "manifests/state.sqlite"):
            path.chmod(0o600)

    def close(self):
        self.db.close()
        self.mapping.close()

    def anonymous(self, original):
        if original is None:
            return None
        original = "douyin:" + original
        value = "u_" + hmac.new(self.key, original.encode(), hashlib.sha256).hexdigest()[:24]
        self.mapping.execute("INSERT OR IGNORE INTO identities VALUES (?,?)", (original,value))
        self.mapping.commit()
        return value

    def envelope(self, batch_id):
        return {"batch_id":batch_id, "program_version":self.config.version, "collected_at":now(), "collected_at_timezone":"UTC", "observation_id":uuid.uuid4().hex}

    def append(self, kind, batch_id, data):
        row = {**sanitize(data), **self.envelope(batch_id)}
        target = self.root / "raw" / batch_id / f"{kind}.jsonl"
        target.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        with target.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        target.chmod(0o600)
        return row

    def put(self, table, batch_id, row):
        key = TABLES[table]
        old = self.get(table, row[key])
        row = self.append(table, batch_id, {**row, "duplicate_observation":old is not None})
        self.db.execute(f"INSERT INTO {table} VALUES (?,?) ON CONFLICT(id) DO UPDATE SET record=excluded.record", (row[key],json.dumps(row,ensure_ascii=False)))
        self.db.commit()
        return row

    def put_many(self, table, batch_id, rows):
        """Make one response durable before committing its database index."""
        if not rows:
            return []
        key = TABLES[table]
        records = []
        page_keys = set()
        for row in rows:
            duplicate = row[key] in page_keys or self.get(table, row[key]) is not None
            records.append({**sanitize(row), "duplicate_observation": duplicate,
                            **self.envelope(batch_id)})
            page_keys.add(row[key])
        target = self.root / "raw" / batch_id / f"{table}.jsonl"
        target.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        encoded = [json.dumps(row, ensure_ascii=False) for row in records]
        with target.open("a", encoding="utf-8") as handle:
            handle.write("\n".join(encoded) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        target.chmod(0o600)
        with self.db:
            self.db.executemany(
                f"INSERT INTO {table} VALUES (?,?) ON CONFLICT(id) DO UPDATE SET record=excluded.record",
                [(row[key], raw) for row, raw in zip(records, encoded)],
            )
        return records

    def get(self, table, key):
        row = self.db.execute(f"SELECT record FROM {table} WHERE id=?", (key,)).fetchone()
        return json.loads(row[0]) if row else None

    def rows(self, table):
        return [json.loads(row[0]) for row in self.db.execute(f"SELECT record FROM {table} ORDER BY id")]

    def comment_ids(self, batch_id, video_id):
        if batch_id not in self._comment_ids_by_batch:
            grouped = defaultdict(set)
            path = self.root / "raw" / batch_id / "comments.jsonl"
            if path.exists():
                with path.open(encoding="utf-8") as handle:
                    for line in handle:
                        row = json.loads(line)
                        if row.get("is_top_level"):
                            grouped[row["video_id"]].add(row["comment_id"])
            self._comment_ids_by_batch[batch_id] = grouped
        return self._comment_ids_by_batch[batch_id][video_id]

    def checkpoint(self, batch_id, job, status, **data):
        row = {"job":job,"status":status,**data}
        self.append("checkpoints",batch_id,row)
        self.db.execute("INSERT INTO checkpoints VALUES (?,?,?,?) ON CONFLICT(batch_id,job) DO UPDATE SET status=excluded.status, record=excluded.record",(batch_id,job,status,json.dumps(row,ensure_ascii=False)))
        self.db.commit()

    def checkpoint_get(self, batch_id, job):
        row = self.db.execute("SELECT record FROM checkpoints WHERE batch_id=? AND job=?", (batch_id,job)).fetchone()
        return json.loads(row[0]) if row else None

    def start(self, mode):
        batch_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + uuid.uuid4().hex[:8]
        row = {**self.envelope(batch_id),"mode":mode,"status":"running","config":self.config.values,"anonymous_key_fingerprint":hashlib.sha256(self.key).hexdigest()[:12]}
        self.db.execute("INSERT INTO batches VALUES (?,?,?,?)",(batch_id,mode,"running",json.dumps(row,ensure_ascii=False)))
        self.db.commit()
        target = self.root / "manifests" / f"{batch_id}_config.json"
        temporary = target.with_name(target.name + "." + uuid.uuid4().hex + ".tmp")
        with temporary.open("x",encoding="utf-8") as handle:
            json.dump(row,handle,ensure_ascii=False,indent=2)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary,target)
        return batch_id

    def batch(self, batch_id):
        row = self.db.execute("SELECT record FROM batches WHERE id=?",(batch_id,)).fetchone()
        if not row:
            raise ValueError("未知批次")
        return json.loads(row[0])

    def finish(self, batch_id, status):
        row = self.batch(batch_id)
        row.update(status=status,updated_at=now())
        self.db.execute("UPDATE batches SET status=?,record=? WHERE id=?",(status,json.dumps(row,ensure_ascii=False),batch_id))
        self.db.commit()

    def failure(self,batch_id,stage,reason,video_id=None,search_run_id=None):
        self.append("failures",batch_id,{"stage":stage,"failure_type":reason,"video_id":video_id,"search_run_id":search_run_id})

    def select(self,batch_id,video_id,group):
        self.db.execute("INSERT OR IGNORE INTO candidates VALUES (?,?,?)",(batch_id,video_id,group))
        self.db.commit()

    def candidates(self,batch_id):
        return [dict(row) for row in self.db.execute("SELECT * FROM candidates WHERE batch_id=? ORDER BY group_name,video_id",(batch_id,))]
