"""保留安全停止时的优化器状态，避免 Ultralytics 最终评估精简 last.pt。"""
import shutil
from pathlib import Path


class StopCheckpoint:
    def __init__(self, stop_event):
        self.stop_event = stop_event
        self.saved_epoch = None
        self.path = None

    def on_model_save(self, trainer):
        if self.stop_event.is_set() and trainer.epoch+1 < trainer.epochs:
            self.preserve(trainer)

    def preserve(self, trainer):
        if self.saved_epoch == trainer.epoch:
            return
        last = Path(trainer.last)
        if last.is_file():
            self.path = last.with_name("resume_last.pt")
            shutil.copy2(last, self.path)
            self.saved_epoch = trainer.epoch

    def on_fit_epoch_end(self, trainer):
        if self.stop_event.is_set():
            if trainer.epoch+1 < trainer.epochs:
                self.preserve(trainer)
            trainer.stop = True

    def restore(self, trainer):
        if self.path and self.path.is_file():
            shutil.copy2(self.path, trainer.last)
