"""生成可复查的纯合成端到端验收产物；不训练、不加载模型。"""
from dataclasses import asdict
from datetime import datetime
import json
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from PySide6.QtWidgets import QApplication
from app.annotation.auto import TraditionalAnnotator
from app.calibration.service import Calibration
from app.common.io import ROOT, read_image, write_json
from app.dataset.service import assign_splits, export_yolo, validate_dataset
from app.dataset.synthetic import populate
from app.gui.window import MainWindow
from app.measurement.diameter import measure


def main():
    app = QApplication([])
    folder = ROOT / "runs/verification" / ("demo_pipeline_"+datetime.now().strftime("%Y%m%d_%H%M%S"))
    window = MainWindow(folder, auto_probe=False)
    window.show()
    records = populate(window.store, folder / "synthetic")
    # 这里只检验标签存储和审核状态流转。建议框的缺陷语义不作为算法正确性的证据。
    for r in records:
        boxes = TraditionalAnnotator().suggest(read_image(r["image_path"]))
        window.store.annotate(r["image_id"], boxes, "suggested")
        window.store.annotate(r["image_id"], boxes, "approved")
    splits = assign_splits(window.store)
    path = export_yolo(window.store, folder / "yolo_debug", include_synthetic=True)
    checked = validate_dataset(path, allow_synthetic=True)
    try:
        validate_dataset(path)
        raise AssertionError("正式训练未拒绝合成测试数据")
    except ValueError as exc:
        training_block_reason = str(exc)
    cal = Calibration()
    cal.set_scale(60, 400, (640, 640), "SYNTHETIC TEST DATA：已知几何 400px，假设比例仅用于程序测试")
    measurements = []
    for r in records:
        result = measure(read_image(r["image_path"]), cal)
        measurements.append({"sample": r["sample_condition"], **asdict(result)})
    for index, name in ((3, "dataset"), (4, "annotation"), (6, "training"), (8, "measurement")):
        window.navigation.setCurrentRow(index)
        if index == 3:
            window.dataset.list.setCurrentRow(0)
        if index == 4:
            window.annotation.list.setCurrentRow(0)
        if index == 8:
            window.calibration = cal
            window.measurement.image = read_image(records[0]["image_path"])
            window.measurement.image_path = records[0]["image_path"]
            window.measurement.reference_note.setText(cal.reference_note)
            window.measurement.refresh()
            window.measurement.run()
        app.processEvents()
        window.grab().save(str(folder / f"{name}.png"))
    evidence = {"provenance": "SYNTHETIC TEST DATA", "scope": "仅软件流程和几何基础逻辑；没有真实模型训练或工业精度结论",
        "split": splits, "debug_validation": checked, "formal_training_blocked": training_block_reason,
        "measurements": measurements, "export": str(path)}
    write_json(folder / "evidence.json", evidence)
    print(json.dumps(evidence, ensure_ascii=False, indent=2))
    window.close()


if __name__ == "__main__":
    main()
