"""独立子进程训练入口；无有效真实审核数据时拒绝启动。"""
import argparse
import csv
import json
import platform
from pathlib import Path
import sys
import threading
from app import __version__
from app.common.io import write_json
from app.dataset.service import validate_dataset
from app.training.checkpoint import StopCheckpoint


def run(config):
    validation = validate_dataset(config["data"])
    print(json.dumps(validation, ensure_ascii=False), flush=True)
    import torch
    from ultralytics import YOLO
    import ultralytics
    if config["device"] != "cpu" and not torch.cuda.is_available():
        raise RuntimeError("CUDA 不可用，请改用 CPU 或修复 PyTorch 安装")
    checkpoint = config.get("resume") or config["model"]
    if config.get("resume") and not Path(checkpoint).is_file():
        raise ValueError("恢复训练需要真实 last.pt")
    model = YOLO(checkpoint)
    if config.get("resume"):
        previous_data = model.ckpt.get("train_args", {}).get("data")
        if not isinstance(previous_data, str) or Path(previous_data).resolve() != Path(config["data"]).resolve():
            raise ValueError("断点记录的数据集与当前已检查数据集不同；请使用相同数据集恢复，或作为新训练加载权重")
    stop = threading.Event()

    def command_reader():
        for line in sys.stdin:
            if line.strip() == "STOP":
                stop.set()

    threading.Thread(target=command_reader, daemon=True).start()

    def on_epoch(trainer):
        print(f"GEARVISION_PROGRESS {trainer.epoch+1}/{trainer.epochs}", flush=True)
        if stop.is_set():
            trainer.stop = True

    model.add_callback("on_train_epoch_end", on_epoch)
    model.add_callback("on_train_start", lambda trainer: print(f"GEARVISION_OUTPUT {trainer.save_dir}", flush=True))
    keeper = StopCheckpoint(stop)
    model.add_callback("on_model_save", keeper.on_model_save)
    model.add_callback("on_fit_epoch_end", keeper.on_fit_epoch_end)
    kwargs = {key: config[key] for key in ("data", "epochs", "imgsz", "batch", "device", "lr0", "project")}
    kwargs.update(workers=0, name=config.get("name", "gear_train"), exist_ok=False, optimizer="AdamW", resume=bool(config.get("resume")))
    whole_gear = config.get("augmentation_profile") in ("whole_gear_v1", "whole_gear_v2", "reviewed_gear_v3", "shape_quarter_v4", "shape_polygon_v4", "pit_localization_v5", "independent_heads_v6") and config.get("augment", True)
    if whole_gear:
        from app.training.whole_gear import trainer_class
        balanced = config.get("augmentation_profile") != "whole_gear_v1"
        selected_trainer=trainer_class(.35 if balanced else 0.)
        if config.get("augmentation_profile") in ("reviewed_gear_v3", "shape_quarter_v4", "shape_polygon_v4"):
            from app.training.reviewed_gear import trainer_class as reviewed_trainer
            selected_trainer=reviewed_trainer(config.get('training_shapes'),config.get('augmentation_profile')=='shape_polygon_v4')
        if config.get('augmentation_profile') == 'pit_localization_v5':
            from app.training.pit_localization import trainer_class as pit_trainer
            selected_trainer=pit_trainer(config['training_shapes'],config.get('pit_box_gain',3.),
                                         config.get('preserve_teacher'),config.get('preserve_box_gain',5.),
                                         config.get('pit_phase_jitter',False),config.get('pit_corner_gain',0.))
        if config.get('augmentation_profile') == 'independent_heads_v6':
            from app.training.independent_heads import trainer_class as independent_trainer
            selected_trainer=independent_trainer(config['training_shapes'])
        kwargs.update(trainer=selected_trainer,degrees=0.,translate=0.,scale=0.,mosaic=0.,mixup=0.,cutmix=0.,
            copy_paste=0.,perspective=0.,shear=0.,flipud=0.,fliplr=0.,hsv_h=0.,hsv_s=0.,hsv_v=0.,
            close_mosaic=0,warmup_bias_lr=config["lr0"] if balanced else .01,patience=config.get('patience',30))
    for key in ('seed', 'freeze', 'save_period'):
        if key in config:kwargs[key]=config[key]
    if config.get('protected_selection'):
        from app.training.protected_selection import ValidationSelection
        model.add_callback('on_fit_epoch_end', ValidationSelection(config['protected_selection']))
    if not config.get("augment", True):
        kwargs.update(hsv_h=0., hsv_s=0., hsv_v=0., degrees=0., translate=0., scale=0., shear=0., perspective=0.,
                      flipud=0., fliplr=0., mosaic=0., mixup=0., copy_paste=0., erasing=0., auto_augment=None)
    model.train(**kwargs)
    keeper.restore(model.trainer)
    output = Path(model.trainer.save_dir)
    metrics = model.trainer.metrics
    write_json(output / "gearvision_run.json", {
        "config": config, "validation": validation, "metrics": metrics,
        "interrupted": stop.is_set(), "best_weights": str(output / "weights" / "best.pt"),
        "augmentation_profile": config.get("augmentation_profile") if whole_gear else "standard",
        "software": {"gearvision": __version__, "python": platform.python_version(), "torch": torch.__version__, "ultralytics": ultralytics.__version__},
        "evaluation": "训练指标来自验证集。独立测试需另行运行 evaluate.py。",
    })
    best = output / "weights" / "best.pt"
    if best.is_file() and not stop.is_set():
        # 从最佳权重重新评估，保存各类指标和混淆矩阵文件。
        result = YOLO(str(best)).val(data=config["data"], device=config["device"], imgsz=config['imgsz'],batch=config['batch'],workers=0,plots=True, project=str(output), name="best_validation")
        write_json(output / "best_validation_metrics.json", result.summary())
    print(f"GEARVISION_OUTPUT {output}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("config")
    args = parser.parse_args()
    try:
        run(json.loads(Path(args.config).read_text(encoding="utf-8")))
    except Exception as exc:
        print(f"训练失败：{exc}", file=sys.stderr, flush=True)
        raise SystemExit(1)
