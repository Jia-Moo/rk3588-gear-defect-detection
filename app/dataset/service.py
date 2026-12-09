import csv
import hashlib
import json
import math
import random
import shutil
from collections import Counter, defaultdict
from pathlib import Path
import yaml
from app.common.io import read_image, write_json
from app.common.regions import require_region, is_region
from app.common.types import Box, CLASSES


def assign_splits(store, by_session=True, seed=42):
    """用连通分量同时约束同一工件、来源链和批次，防止间接泄漏。"""
    rows = store.rows()
    parents = {r["image_id"]: r["image_id"] for r in rows}

    def find(x):
        while parents[x] != x:
            parents[x] = parents[parents[x]]
            x = parents[x]
        return x

    seen = {}
    for r in rows:
        keys = [("specimen", r["specimen_id"]), ("hash", r["sha256"])]
        if by_session:
            keys.append(("session", r["session_id"]))
        if r["original_image_id"] in parents:
            parents[find(r["image_id"])] = find(r["original_image_id"])
        for key in keys:
            if key in seen:
                parents[find(r["image_id"])] = find(seen[key])
            seen[key] = r["image_id"]
    groups = defaultdict(list)
    for row in rows:
        groups[find(row["image_id"])].append(row["image_id"])
    keys = sorted(groups)
    random.Random(seed).shuffle(keys)
    n = len(keys)
    ntest = max(1, round(n*.15)) if n >= 3 else 0
    nval = max(1, round(n*.15)) if n >= 2 else 0
    counts = Counter()
    with store.connect() as db:
        for index, key in enumerate(keys):
            split = "test" if index < ntest else "val" if index < ntest+nval else "train"
            for uid in groups[key]:
                db.execute("UPDATE images SET dataset_split=? WHERE image_id=?", (split, uid))
                counts[split] += 1
    return {"groups": n, "images": dict(counts), "note": "同工件、同源和完全重复图不会跨组；联合批次时连通的大批次可能导致分组不足。"}


def export_yolo(store, destination, include_synthetic=False):
    dest = Path(destination).resolve()
    if dest.exists() and any(dest.iterdir()):
        raise ValueError("请选空目录，禁止覆盖已有导出数据")
    rows = [r for r in store.rows() if r["annotation_status"] == "approved" and
            (include_synthetic or r["provenance"] != "SYNTHETIC TEST DATA")]
    if not rows:
        raise ValueError("没有已审核的可导出图像（正式导出默认排除合成数据）")
    if any(r["dataset_split"] not in ("train", "val", "test") for r in rows):
        raise ValueError("请先划分训练/验证/测试集")
    # 所有已分配图像均须遵守工件分组。
    specimen_splits, digest_splits = defaultdict(set), defaultdict(set)
    all_rows = {r["image_id"]: r for r in store.rows()}
    for r in all_rows.values():
        if r["dataset_split"]:
            specimen_splits[r["specimen_id"]].add(r["dataset_split"])
            digest_splits[r["sha256"]].add(r["dataset_split"])
        parent = all_rows.get(r["original_image_id"])
        if parent and r["dataset_split"] != parent["dataset_split"]:
            raise ValueError("原图与增强图划分泄漏")
    if any(len(v) > 1 for v in (*specimen_splits.values(), *digest_splits.values())):
        raise ValueError("检测到工件或重复图数据泄漏")
    prepared = []
    for r in rows:
        require_region(r)
        image = read_image(r["image_path"])
        if hashlib.sha256(Path(r["image_path"]).read_bytes()).hexdigest() != r["sha256"]:
            raise ValueError(f"原图已被外部修改，需重新审核：{r['image_id']}")
        boxes = store.boxes(r)
        lines = [b.yolo(image.shape[1], image.shape[0]) for b in boxes]
        prepared.append((r, lines))
    for split in ("train", "val", "test"):
        (dest / "images" / split).mkdir(parents=True, exist_ok=True)
        (dest / "labels" / split).mkdir(parents=True, exist_ok=True)
    manifest = []
    for r, lines in prepared:
        split, uid = r["dataset_split"], r["image_id"]
        suffix = Path(r["image_path"]).suffix
        shutil.copy2(r["image_path"], dest / "images" / split / (uid+suffix))
        (dest / "labels" / split / (uid+".txt")).write_text("\n".join(lines), encoding="utf-8")
        manifest.append({k: r[k] for k in ("image_id", "specimen_id", "session_id", "original_image_id", "dataset_split", "annotation_status", "provenance", "sha256", "image_space")})
    config = {"path": dest.as_posix(), "train": "images/train", "val": "images/val", "names": dict(enumerate(CLASSES))}
    if any(r["dataset_split"] == "test" for r in rows):
        config["test"] = "images/test"
    (dest / "data.yaml").write_text(yaml.safe_dump(config, allow_unicode=True), encoding="utf-8")
    write_json(dest / "manifest.json", manifest)
    return dest / "data.yaml"


def validate_dataset(yaml_path, allow_synthetic=False):
    """训练前严格检查。GearVision 导出清单是审核与分组的证据。"""
    config_file = Path(yaml_path).resolve()
    cfg = yaml.safe_load(config_file.read_text(encoding="utf-8"))
    if not isinstance(cfg, dict) or set(cfg)-{"path", "train", "val", "test", "names", "nc"}:
        raise ValueError("仅接受本程序导出的本地检测数据配置；不允许自动下载或脚本字段")
    for split in ("train", "val", "test"):
        if split in cfg and cfg[split] != f"images/{split}":
            raise ValueError("数据路径必须与审核清单的 images/train、val、test 一致")
    names = cfg.get("names", {})
    actual = list(names.values()) if isinstance(names, dict) else names
    if actual != list(CLASSES):
        raise ValueError("data.yaml 的四个类别必须严格按 gear、missing_tooth、surface_pit、contamination 顺序；旧划痕标签须重新标注审核，不能直接改名")
    root = Path(cfg.get("path", config_file.parent))
    if not root.is_absolute():
        root = config_file.parent / root
    manifest_path = root / "manifest.json"
    if not manifest_path.is_file():
        raise ValueError("缺少 manifest.json，无法验证标签审核状态和工件泄漏；请经本程序审核导出")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not manifest:
        raise ValueError("没有已审核数据")
    groups, hashes, counts = defaultdict(set), defaultdict(set), Counter()
    errors, empty = [], 0
    class_counts = {split: Counter() for split in ("train", "val", "test")}
    known = {r["image_id"]: r for r in manifest}
    if len(known) != len(manifest):
        raise ValueError("导出清单含重复 image_id")
    for r in manifest:
        if not is_region(r):
            errors.append("训练只接受校正识别区；旧全景导出须重新采集、标注和导出")
        split, uid = r["dataset_split"], r["image_id"]
        if split not in ("train", "val", "test"):
            errors.append(f"非法分组 {uid}")
            continue
        if len(uid) != 32 or any(c not in "0123456789abcdef" for c in uid):
            errors.append("非法图像编号")
            continue
        if r["annotation_status"] != "approved":
            errors.append(f"未审核 {uid}")
        if r["provenance"] == "SYNTHETIC TEST DATA" and not allow_synthetic:
            errors.append("正式训练禁止使用合成测试数据")
        groups[r["specimen_id"]].add(split)
        hashes[r["sha256"]].add(split)
        parent = known.get(r["original_image_id"])
        if parent and parent["dataset_split"] != split:
            errors.append("来源链跨组")
        images = list((root / "images" / split).glob(uid+".*"))
        label = root / "labels" / split / (uid+".txt")
        if len(images) != 1 or not label.is_file():
            errors.append(f"图片/标签缺失 {uid}")
            continue
        read_image(images[0])
        if hashlib.sha256(images[0].read_bytes()).hexdigest() != r["sha256"]:
            errors.append(f"图片内容已改变 {uid}")
        lines = label.read_text(encoding="utf-8").splitlines()
        empty += not bool(lines)
        for line in lines:
            try:
                parts = line.split()
                if len(parts) != 5 or parts[0] not in ("0", "1", "2", "3"):
                    raise ValueError()
                cx, cy, w, h = map(float, parts[1:])
                if not all(math.isfinite(v) for v in (cx, cy, w, h)) or min(w, h) <= 0:
                    raise ValueError()
                if min(cx-w/2, cy-h/2) < -1e-6 or max(cx+w/2, cy+h/2) > 1.000001:
                    raise ValueError()
                class_counts[split][parts[0]] += 1
            except ValueError:
                errors.append(f"标签格式/坐标错误 {uid}")
        counts[split] += 1
    for split in ("train", "val", "test"):
        expected = {r["image_id"] for r in manifest if r["dataset_split"] == split}
        image_ids = {p.stem for p in (root / "images" / split).iterdir() if p.is_file()} if (root / "images" / split).is_dir() else set()
        label_ids = {p.stem for p in (root / "labels" / split).glob("*.txt")}
        if expected != image_ids or expected != label_ids:
            errors.append(f"{split} 有缺失或清单以外的图片/标签，不能确认已审核")
    if any(len(s) > 1 for s in (*groups.values(), *hashes.values())):
        errors.append("同一工件或完全重复图片跨越数据集")
    if not counts["train"] or not counts["val"]:
        errors.append("至少需要有已审核训练集和验证集，且来自不同实体工件")
    if not class_counts["train"]["0"] or not class_counts["val"]["0"]:
        errors.append("训练集和验证集各需至少一个已审核 gear 目标；允许单张空标签，不允许以全空标签训练")
    if errors:
        raise ValueError("\n".join(errors[:15]))
    missing = [CLASSES[i] for i in range(1, 4) if not class_counts["train"][str(i)]]
    return {"counts": dict(counts), "empty_labels": empty, "class_counts": {s: dict(c) for s, c in class_counts.items()},
            "warning": f"训练集缺少缺陷类别：{missing}；这些缺陷不能期待被学会" if missing else "",
            "evaluation": "验证集；不是独立测试集" if not counts["test"] else "训练期间为验证集；独立测试集需另行评估"}


def export_csv(path, records):
    if not records:
        raise ValueError("没有可导出的记录")
    fields = list(dict.fromkeys(k for row in records for k in row))
    with Path(path).open("x", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in records:
            writer.writerow({k: json.dumps(v, ensure_ascii=False) if isinstance(v, (list, dict)) else v for k, v in row.items()})
