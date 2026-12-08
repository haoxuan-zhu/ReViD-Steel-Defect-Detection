"""Pinned RF-DETR adapter; native pixels and existing source split remain authoritative."""
# 模块说明：集中解析相对路径、固定数据划分和 RF-DETR 配置；原训练服务器目录不是运行前提。
from pathlib import Path
import hashlib
import json
import os
import sys

ROOT = Path(__file__).resolve().parents[1]
RUN = Path(os.environ.get('STEEL_TRAIN_OUTPUT', str(ROOT/'runs/training'))).resolve()
SPLIT = ROOT/'splits'
DATA = Path(os.environ.get('STEEL_TRAIN_DATA', str(ROOT/'data/train'))).resolve()
MODEL_DIR = (ROOT/json.loads((ROOT/'configs/assets.json').read_text(encoding='utf-8'))['model_directory']).resolve()
CONFIG_PATH = Path(os.environ.get('STEEL_RF_CONFIG', str(ROOT/'configs/training.json')))
CONFIG = json.loads(CONFIG_PATH.read_text(encoding='utf-8'))
WEIGHT = Path(os.environ.get('STEEL_INITIAL_WEIGHTS', str(MODEL_DIR/CONFIG['initialization']['filename']))).resolve()
os.environ.setdefault('NPY_DISABLE_CPU_FEATURES', 'AVX512F,AVX512_SKX')
from common import ground_truths
from build_yolo_dataset import CLASSES, group_for_stem


def read(p):
    return json.loads(Path(p).read_text(encoding='utf-8'))


def save(p, obj):
    p = Path(p); p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + '.tmp')
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding='utf-8')
    os.replace(tmp, p)


def sha(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as f:
        for chunk in iter(lambda: f.read(8*1024*1024), b''):
            h.update(chunk)
    return h.hexdigest()


# 使用固定版本中的 legacy ViT-B 配置；推理不请求在线预训练权重。
def configs(output=None, devices=None):
    from rfdetr.config import RFDETRLargeDeprecatedConfig, TrainConfig
    model = RFDETRLargeDeprecatedConfig(**CONFIG['model'], pretrain_weights=None if os.environ.get('STEEL_INFERENCE')=='1' or 'robustness' in CONFIG else str(WEIGHT))
    # Legacy patch14 positions are explicitly interpolated to the2016/14 grid.
    assert model.positional_encoding_size == 144 and model.group_detr == 13
    kw = dict(CONFIG['train'], seed=CONFIG['seed'], dataset_dir=str(RUN / 'data'),
              output_dir=str(output or RUN / 'training'))
    kw['devices'] = CONFIG['train']['devices'] if devices is None else devices
    return model, TrainConfig(**kw)


# 逐项核对来源文件、标注和训练/验证组不相交；COCO 类别仍保留原九类顺序。
def prepare_data():
    train, val = read(SPLIT/'training_inputs.json'), read(SPLIT/'validation_inputs.json')
    assert len(train) == 2459 and len(val) == 640
    assert not {group_for_stem(r['source']) for r in train} & {group_for_stem(r['source']) for r in val}
    summary = {}
    for split, records in [('train', train), ('valid', val)]:
        names = [r['source'] for r in records]
        assert len(names) == len(set(names))
        gts, sizes = ground_truths(DATA, names)
        folder = RUN/'data'/split; folder.mkdir(parents=True, exist_ok=True)
        ids = {n: i+1 for i, n in enumerate(names)}
        data = dict(info={}, categories=[dict(id=i+1, name=c) for i,c in enumerate(CLASSES)],
                    images=[], annotations=[])
        for row in records:
            n = row['source']; image = DATA/(n+'.jpg')
            assert image.stat().st_size == row['image_bytes'] and sha(image) == row['image_sha256']
            assert sha(image.with_suffix('.xml')) == row['xml_sha256']
            link = folder/image.name
            if not link.exists(): link.symlink_to(image)
            assert link.resolve() == image.resolve()
            w,h = sizes[n]; data['images'].append(dict(id=ids[n],file_name=image.name,width=w,height=h))
        for g in gts:
            x,y,x2,y2 = g.bbox
            assert 0 <= x < x2 <= sizes[g.image_id][0] and 0 <= y < y2 <= sizes[g.image_id][1]
            data['annotations'].append(dict(id=len(data['annotations'])+1,image_id=ids[g.image_id],
                category_id=CLASSES.index(g.category)+1,bbox=[x,y,x2-x,y2-y],area=(x2-x)*(y2-y),iscrowd=0))
        save(folder/'_annotations.coco.json',data)
        summary[split] = dict(images=len(names),boxes=len(gts),eight_class_boxes=sum(g.category!='qilie' for g in gts),
                             annotation_sha256=sha(folder/'_annotations.coco.json'))
    assert summary['train']['boxes'] == 4606 and summary['valid']['eight_class_boxes'] == 1270
    save(RUN/'data_audit.json',dict(status='passed',group_overlap=0,splits=summary,
                                   test_used=False,all_input_hashes_match=True))


# 记录本次实际配置、初始化和源码身份，便于追踪；源码哈希可随注释变化。
def model_contract():
    mc,tc = configs()
    assert sha(WEIGHT)==CONFIG['initialization']['sha256']
    return dict(config=CONFIG,model=mc.model_dump(),train=tc.model_dump(),
                weight_sha256=sha(WEIGHT),config_sha256=sha(CONFIG_PATH),
                source_sha256={p.name:sha(p) for p in Path(__file__).parent.glob('*.py')})
