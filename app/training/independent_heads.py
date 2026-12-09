"""仅训练凹坑/污渍专属框分支，保留原模型特征、分类和缺齿框。"""
from copy import copy
from app.inference.class_specific_head import install_class_heads,freeze_except_specialists,specialist_train_mode
from app.training.pit_localization import ProtectionValidator,PitDetectionLoss


def trainer_class(shape_path):
    from app.training.reviewed_gear import trainer_class as reviewed_trainer
    Parent=reviewed_trainer(shape_path,arbitrary=True)

    class IndependentTrainer(Parent):
        def get_model(self,cfg=None,weights=None,verbose=True):
            model=super().get_model(cfg,weights,verbose)
            install_class_heads(model,(2,3))
            if weights:model.load(weights)  # 恢复已有专属分支时也能加载完整参数。
            return model

        def build_dataset(self,img_path,mode='train',batch=None):
            dataset=super().build_dataset(img_path,mode,batch)
            if mode=='train':
                from app.training.pit_phase import PitPhaseAugment
                dataset.transforms.transforms[0]=PitPhaseAugment(dataset.transforms.transforms[0])
            return dataset

        def get_validator(self):
            self.loss_names='box_loss','cls_loss','dfl_loss'
            return ProtectionValidator(self.test_loader,save_dir=self.save_dir,args=copy(self.args),_callbacks=self.callbacks)

        def _setup_train(self):
            super()._setup_train();freeze_except_specialists(self.model)
            self.model.criterion=PitDetectionLoss(self.model,3.,2.)

        def _model_train(self):
            super()._model_train();specialist_train_mode(self.model)

    return IndependentTrainer
