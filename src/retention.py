"""Save every EMA; retain score/AP best and the latest epoch with hash records."""
# 模块说明：光度一致性阶段保留总分最佳、AP 最佳和最近一轮权重；仅退休已核对的额外轮快照。
import shutil
from support import save,sha
def preserve(out,history,best):
    ap=max(history,key=lambda r:(r['ap50'],r['score'],r['recall'],r['precision'],-r['epoch']))
    source=out/'epoch_weights'/f"epoch{ap['epoch']:03d}.pth"
    target=out/'best_ap.pth'
    if not target.exists() or sha(target)!=sha(source):
        tmp=target.with_suffix('.tmp');__import__('os').link(source,tmp);tmp.replace(target)
    save(out/'best_ap.json',dict(metrics=ap,weight_sha256=sha(target),path=str(target)))
    keep={r['epoch'] for r in history[-1:]}|{best['epoch'],ap['epoch']}
    for path in (out/'epoch_weights').glob('epoch[0-9][0-9][0-9].pth'):
        epoch=int(path.stem[5:])
        if epoch not in keep:
            assert path.resolve().parent==(out/'epoch_weights').resolve()
            import json
            record=json.loads(path.with_suffix('.json').read_text())
            assert sha(path)==record['sha256']
            path.unlink()
            save(path.with_suffix('.retired.json'),dict(epoch=epoch,sha256=record['sha256'],reason='outside registered recent1/score-best/AP-best retention; metrics and prediction cache retained'))
