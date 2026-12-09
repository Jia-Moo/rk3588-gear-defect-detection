"""训练前固定逐类约束，只在验证集选择权重，不读取测试集。"""
import shutil

from app.common.io import write_json


class ValidationSelection:
    def __init__(self, protocol):
        self.protocol = protocol
        self.epochs = set()
        self.best_protected = float('-inf')
        self.best_balanced = float('-inf')
        self.history = []

    def __call__(self, trainer):
        epoch = trainer.epoch + 1
        if epoch in self.epochs:
            return  # final_eval再次触发同名回调，不能覆盖训练期选择。
        self.epochs.add(epoch)
        metric = trainer.validator.metrics
        ap = {str(int(c)): float(a.mean()) for c, a in zip(metric.box.ap_class_index, metric.box.all_ap)}
        ap50 = {str(int(c)): float(a[0]) for c, a in zip(metric.box.ap_class_index, metric.box.all_ap)}
        counts = trainer.validator.operating_counts
        # 基线来自Ultralytics summary的五位小数，必须使用同一精度比较。
        ratios = [round(ap.get(c, 0),5) / minimum for c, minimum in self.protocol['min_ap5095'].items()]
        protected = all(r + 1e-9 >= 1 for r in ratios)
        errors = []
        for c, minimum in self.protocol.get('min_ap50', {}).items():
            if round(ap50.get(c, 0),5) + 1e-9 < minimum:
                protected = False
                errors.append(f'{c}_AP50')
        for c, limits in self.protocol['max_counts'].items():
            for k, limit in limits.items():
                if counts[c][k] > limit:
                    protected = False
                    errors.append(f'{c}_{k}')
        quality = sum(ap.get(str(c), 0) for c in (1, 2, 3)) / 3
        balanced = min(ratios) + quality * .001
        row = dict(epoch=epoch, ap5095=ap, ap50=ap50, counts=counts, protected=protected,
                   errors=errors, min_ratio=min(ratios), defect_mean_AP=quality)
        self.history.append(row)
        path = trainer.save_dir / 'weights'
        if balanced > self.best_balanced:
            self.best_balanced = balanced
            shutil.copy2(trainer.last, path / 'balanced_best.pt')
            write_json(trainer.save_dir / 'balanced_selection.json', row)
        if protected and quality > self.best_protected:
            self.best_protected = quality
            shutil.copy2(trainer.last, path / 'protected_best.pt')
            write_json(trainer.save_dir / 'protected_selection.json', row)
        write_json(trainer.save_dir / 'class_validation_history.json', self.history)
