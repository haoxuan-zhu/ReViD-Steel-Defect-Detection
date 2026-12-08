"""Run the retained original trainer and stop at the historical handoff epoch.

The original validation callback runs first. Its metric and scheduler input are
unchanged; the fixed mode only chooses which completed epoch is passed onward.
"""
from pathlib import Path
import functools,importlib.util,json,os,sys,time

ROOT=Path(__file__).resolve().parent
SPECS={'base':('src/base_train.py',44,100),'robust':('src/train.py',7,8),
       'contrastive':('src/contrastive/train.py',1,2),'denoising':('src/denoising/train.py',3,4),
       'context':('src/context/train.py',1,4),'stabilize':('src/stabilize/train.py',1,4)}

def install(original,stage):
    entry,target,horizon=SPECS[stage]
    assert original.CONFIG['train']['epochs']==horizon,'Keep the original scheduler horizon'
    if stage!='base':
        assert original.CONFIG['train']['lr_scheduler_kwargs']['T_max']==horizon
    method=original.SteelScore.on_validation_epoch_end
    @functools.wraps(method)
    def after_validation(self,trainer,module):
        prior=bool(trainer.should_stop)
        method(self,trainer,module)
        if self.admission or trainer.sanity_checking or not trainer.optimizers:return
        epoch=trainer.current_epoch+1
        if epoch>target:raise RuntimeError('The fixed handoff epoch was missed')
        if epoch==target:
            if trainer.is_global_zero:
                source=self.out/'epoch_weights'/f'epoch{epoch:03d}.pth'
                metadata=original.read(source.with_suffix('.json'))
                assert metadata['epoch']==epoch and original.sha(source)==metadata['sha256']
                folder=self.out/'fixed_reproduction';folder.mkdir(exist_ok=False)
                destination=folder/'model.pth'
                os.link(source,destination)
                original.save(folder/'selection.json',dict(stage=stage,epoch=epoch,
                    path=str(destination),weight_sha256=metadata['sha256'],
                    selection_rule='fixed_historical_epoch',native_best_unchanged=True,
                    original_schedule_horizon=horizon))
            trainer.strategy.barrier()
            trainer.should_stop=True
        elif stage=='base' and not prior:
            # Fixed mode defers the original convergence stop, retaining its
            # original wall budget and the unchanged Plateau metric/schedule.
            elapsed=time.time()-self.started
            trainer.should_stop=elapsed>=original.CONFIG['budget']['max_training_wall_hours']*3600
    original.SteelScore.on_validation_epoch_end=after_validation

def main():
    stage=os.environ['STEEL_FIXED_STAGE'];entry,target,_=SPECS[stage]
    path=ROOT/entry
    sys.path[:0]=[str(path.parent),str(ROOT/'src')]
    name='steel_original_'+stage
    spec=importlib.util.spec_from_file_location(name,path)
    original=importlib.util.module_from_spec(spec);sys.modules[name]=original;spec.loader.exec_module(original)
    fixed=os.environ.get('STEEL_TRAIN_MODE','fixed')=='fixed'
    if fixed:install(original,stage)
    # Lightning reexecutes this file with the same environment for other ranks.
    original.main()
    if fixed and '--prepare' not in sys.argv and '--admission' not in sys.argv and os.environ.get('LOCAL_RANK','0')=='0':
        selected=original.RUN/'training/fixed_reproduction/selection.json'
        if not selected.exists():raise RuntimeError('Training ended before the fixed epoch; preserve the checkpoint and inspect the original wall budget')
        assert original.read(selected)['epoch']==target

if __name__=='__main__':main()
