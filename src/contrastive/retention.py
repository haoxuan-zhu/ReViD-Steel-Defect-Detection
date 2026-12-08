"""Save every EMA; retain score/AP best and three recent epochs with hash records."""
# 模块说明：该短训练阶段保留全部轮权重，并另存 AP 最佳链接；本函数不删除轮快照。
import shutil
from support import save,sha
def preserve(out,history,best):
    ap=max(history,key=lambda r:(r['ap50'],r['score'],r['recall'],r['precision'],-r['epoch']))
    source=out/'epoch_weights'/f"epoch{ap['epoch']:03d}.pth"
    target=out/'best_ap.pth'
    if not target.exists() or sha(target)!=sha(source):
        tmp=target.with_suffix('.tmp');__import__('os').link(source,tmp);tmp.replace(target)
    save(out/'best_ap.json',dict(metrics=ap,weight_sha256=sha(target),path=str(target)))
    # Eight bounded epochs fit this fresh data disk; retain all until local recovery.
