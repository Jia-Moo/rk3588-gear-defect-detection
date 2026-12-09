import hashlib
import json
import os
import sqlite3
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from uuid import uuid4
from app.common.io import read_image, write_image_new
from app.common.types import Box, STATUSES
from app.common.regions import ROI_SPACE, SYNTHETIC_ROI_SPACE, require_region


class Store:
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as db:
            db.executescript('''
                PRAGMA journal_mode=WAL;
                CREATE TABLE IF NOT EXISTS images (
                    image_id TEXT PRIMARY KEY, image_path TEXT UNIQUE NOT NULL,
                    specimen_id TEXT NOT NULL, session_id TEXT NOT NULL,
                    capture_timestamp TEXT NOT NULL, camera_id TEXT, resolution TEXT,
                    actual_camera_settings TEXT, augmentation_settings TEXT,
                    original_image_id TEXT REFERENCES images(image_id),
                    sample_condition TEXT, annotation_status TEXT DEFAULT 'unlabeled',
                    dataset_split TEXT, provenance TEXT, sha256 TEXT, boxes TEXT DEFAULT '[]'
                );
                CREATE INDEX IF NOT EXISTS images_specimen ON images(specimen_id);
                CREATE TABLE IF NOT EXISTS records (record_id TEXT PRIMARY KEY, payload TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS presets (name TEXT PRIMARY KEY, settings TEXT NOT NULL);
            ''')
            # 旧库只补字段，不改写图片或旧标签；旧记录默认仍为全景。
            columns = {r[1] for r in db.execute("PRAGMA table_info(images)")}
            for name, definition in (("image_space", "TEXT NOT NULL DEFAULT 'full_frame'"),
                                     ("raw_image_path", "TEXT"), ("raw_sha256", "TEXT"),
                                     ("raw_resolution", "TEXT")):
                if name not in columns:
                    db.execute(f"ALTER TABLE images ADD COLUMN {name} {definition}")

    @contextmanager
    def connect(self):
        db = sqlite3.connect(self.path, timeout=10)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys=ON")
        try:
            with db:
                yield db
        finally:
            db.close()

    def rows(self):
        with self.connect() as db:
            return [dict(r) for r in db.execute("SELECT * FROM images ORDER BY capture_timestamp DESC")]

    def get(self, image_id):
        with self.connect() as db:
            row = db.execute("SELECT * FROM images WHERE image_id=?", (image_id,)).fetchone()
            if row is None:
                raise ValueError("图像记录不存在")
            return dict(row)

    def capture(self, image, folder, specimen_id, session_id, camera_id, settings=None,
                condition="normal", augmentation=None, original_id=None, provenance="Hardware Capture",
                image_space="full_frame", raw_image=None):
        if not specimen_id.strip() or not session_id.strip():
            raise ValueError("请填写工件编号和采集批次")
        parent = self.get(original_id) if original_id else None
        if parent:
            require_region(parent)
            specimen_id, session_id = parent["specimen_id"], parent["session_id"]
            condition = parent["sample_condition"]
            provenance = "Digital Augmentation" if parent["provenance"] != "SYNTHETIC TEST DATA" else "SYNTHETIC TEST DATA"
            image_space = parent["image_space"]
        if image_space not in ("full_frame", ROI_SPACE, SYNTHETIC_ROI_SPACE):
            raise ValueError("未知图像坐标空间")
        if image_space == SYNTHETIC_ROI_SPACE and provenance != "SYNTHETIC TEST DATA":
            raise ValueError("合成识别区不能冒充真实采集")
        if raw_image is not None and (parent or image_space != ROI_SPACE):
            raise ValueError("成对保存仅适用于同帧校正识别区采集")
        uid = uuid4().hex
        timestamp = datetime.now().astimezone().isoformat(timespec="milliseconds")
        stem = f"{datetime.now():%Y%m%d_%H%M%S}_{uid}"
        path = Path(folder).resolve() / f"{stem}.png"
        raw_path = Path(folder).resolve() / "originals" / f"{stem}_raw.png" if raw_image is not None else None
        created = []
        try:
            write_image_new(path, image)
            created.append(path)
            if raw_path:
                write_image_new(raw_path, raw_image)
                created.append(raw_path)
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            raw_digest = hashlib.sha256(raw_path.read_bytes()).hexdigest() if raw_path else (parent["raw_sha256"] if parent else None)
            raw_size = json.dumps(list(raw_image.shape[1::-1])) if raw_path else (parent["raw_resolution"] if parent else None)
            with self.connect() as db:
                db.execute('''INSERT INTO images
                    (image_id,image_path,specimen_id,session_id,capture_timestamp,camera_id,resolution,
                     actual_camera_settings,augmentation_settings,original_image_id,sample_condition,
                     provenance,sha256,dataset_split,image_space,raw_image_path,raw_sha256,raw_resolution)
                     VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)''',
                    (uid, str(path), specimen_id.strip(), session_id.strip(), timestamp, str(camera_id),
                     json.dumps([image.shape[1], image.shape[0]]), json.dumps(settings or {}, ensure_ascii=False),
                     json.dumps(augmentation or {}), original_id, condition, provenance, digest,
                     parent["dataset_split"] if parent else None, image_space,
                     str(raw_path) if raw_path else (parent["raw_image_path"] if parent else None), raw_digest, raw_size))
                if parent and parent["annotation_status"] != "unlabeled":
                    db.execute("UPDATE images SET boxes=?,annotation_status=? WHERE image_id=?",
                               (parent["boxes"], parent["annotation_status"], uid))
        except Exception:
            for created_path in created:
                created_path.unlink(missing_ok=True)
            raise
        return self.get(uid)

    def annotate(self, image_id, boxes, status, expected_status=None):
        if status not in STATUSES:
            raise ValueError("未知标签状态")
        record = self.get(image_id)
        require_region(record)
        image = read_image(record["image_path"])
        for box in boxes:
            box.validate(image.shape[1], image.shape[0])
        with self.connect() as db:
            query = "UPDATE images SET boxes=?,annotation_status=? WHERE image_id=?"
            values = [json.dumps([b.dict() for b in boxes]), status, image_id]
            if expected_status is not None:
                query += " AND annotation_status=?"
                values.append(expected_status)
            return db.execute(query, values).rowcount == 1

    def remove(self, image_id):
        """仅移除数据库记录，原始文件保留，便于恢复。"""
        with self.connect() as db:
            if db.execute("SELECT 1 FROM images WHERE original_image_id=?", (image_id,)).fetchone():
                raise ValueError("该图像有关联增强图，请先移除增强图记录")
            db.execute("DELETE FROM images WHERE image_id=?", (image_id,))

    def delete_capture(self, image_id):
        """删除一条记录及其独占图像；文件或提交失败时恢复已删除的文件。"""
        removed = []
        shared, missing = [], []
        try:
            with self.connect() as db:
                db.execute("BEGIN IMMEDIATE")
                selected = db.execute("SELECT * FROM images WHERE image_id=?", (image_id,)).fetchone()
                if selected is None:
                    raise ValueError("图像记录不存在，请刷新列表")
                if db.execute("SELECT 1 FROM images WHERE original_image_id=?", (image_id,)).fetchone():
                    raise ValueError("此照片有关联增强图，请先删除增强图，再删除原始采集，避免来源断开")
                record = dict(selected)
                # 共享全景常由增强图与原始采集共同引用，不能随单张增强图删除。
                references = set()
                for other in db.execute("SELECT image_path,raw_image_path FROM images WHERE image_id<>?", (image_id,)):
                    for value in other:
                        if value:
                            references.add(os.path.normcase(str(Path(value).resolve())))
                files = {}
                for column, hash_column in (("image_path", "sha256"), ("raw_image_path", "raw_sha256")):
                    if not record[column]:
                        continue
                    original = Path(record[column])
                    if original.is_symlink():
                        raise ValueError("图像路径是符号链接，请先核查，未执行删除")
                    path = original.resolve()
                    if os.path.normcase(str(path)) in references:
                        shared.append(str(path))
                        continue
                    suffix = "_raw" if column == "raw_image_path" else ""
                    if path.suffix != ".png" or not path.stem.endswith(f"_{image_id}{suffix}"):
                        raise ValueError("图像路径与采集编号不符，未执行删除")
                    if not path.exists():
                        missing.append(str(path))
                        continue
                    data = path.read_bytes()
                    if hashlib.sha256(data).hexdigest() != record[hash_column]:
                        raise ValueError("图像已被外部修改，请先检查文件，未执行删除")
                    files[path] = data
                db.execute("DELETE FROM images WHERE image_id=?", (image_id,))
                for path, data in files.items():
                    path.unlink()
                    removed.append((path, data))
        except Exception as exc:
            restore_errors = []
            for path, data in reversed(removed):
                try:
                    # 独占恢复，不覆盖期间出现的其他文件。
                    with path.open("xb") as stream:
                        stream.write(data)
                except OSError as restore_exc:
                    restore_errors.append(f"{path}：{restore_exc}")
            if restore_errors:
                raise RuntimeError("删除失败，数据库已回滚，但以下文件恢复失败："+"；".join(restore_errors)) from exc
            raise
        return {"image_id": image_id, "deleted_files": len(removed),
                "shared_files_kept": shared, "missing_files": missing}

    def save_preset(self, name, settings):
        with self.connect() as db:
            db.execute("INSERT OR REPLACE INTO presets VALUES (?,?)", (name, json.dumps(settings)))

    def presets(self):
        with self.connect() as db:
            return {r["name"]: json.loads(r["settings"]) for r in db.execute("SELECT * FROM presets")}

    def add_record(self, record):
        with self.connect() as db:
            db.execute("INSERT INTO records VALUES (?,?)", (uuid4().hex, json.dumps(record, ensure_ascii=False)))

    def records(self):
        with self.connect() as db:
            return [json.loads(r[0]) for r in db.execute("SELECT payload FROM records")]

    def integrity(self):
        missing, changed, duplicates, raw_missing, raw_changed = [], [], [], [], []
        seen = {}
        for row in self.rows():
            if row["raw_image_path"]:
                raw = Path(row["raw_image_path"])
                if not raw.is_file():
                    raw_missing.append(row["image_id"])
                elif hashlib.sha256(raw.read_bytes()).hexdigest() != row["raw_sha256"]:
                    raw_changed.append(row["image_id"])
            p = Path(row["image_path"])
            if not p.is_file():
                missing.append(row["image_id"])
                continue
            digest = hashlib.sha256(p.read_bytes()).hexdigest()
            if digest != row["sha256"]:
                changed.append(row["image_id"])
            if digest in seen:
                duplicates.append([seen[digest], row["image_id"]])
            seen[digest] = row["image_id"]
        return {"missing": missing, "changed": changed, "duplicates": duplicates,
                "raw_missing": raw_missing, "raw_changed": raw_changed}

    @staticmethod
    def boxes(row):
        return [Box(**b) for b in json.loads(row["boxes"])]
