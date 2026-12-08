"""Predict raw images with the supplied detector and frozen postprocessing."""
# 模块说明：预测入口：按图片分配 GPU，统一合并为赛事 JSON；所有分片使用同一最终模型和冻结参数。
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent

def read(path):
    return json.loads(path.read_text(encoding='utf-8'))

# 输入为图片目录，输出为全量预测与运行记录；相同文件名或重复 stem 会导致歧义，需直接拒绝。
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--devices', default='auto', help='auto or visible CUDA indices, e.g. 0 or 0,1')
    parser.add_argument('--limit', type=int, help='Optional image limit for a functional check')
    parser.add_argument('--config',type=Path,default=ROOT/'configs/inference.json')
    parser.add_argument('--save-raw',action='store_true')
    parser.add_argument('--weights', type=Path, help='Explicit retrained weight; keep every frozen inference parameter unchanged')
    args = parser.parse_args()
    source = args.input.resolve()
    if not source.is_dir():
        parser.error('Input must be an existing directory')
    images = sorted(p.resolve() for p in source.rglob('*') if p.is_file() and p.suffix.lower() in ('.jpg', '.jpeg', '.png'))
    if args.limit is not None:
        if args.limit < 1: parser.error('--limit must be positive')
        images = images[:args.limit]
    if not images or len({p.name for p in images}) != len(images) or len({p.stem for p in images}) != len(images):
        parser.error('Images must be nonempty and have unique filenames and stems')
    import torch
    devices = list(range(torch.cuda.device_count())) if args.devices == 'auto' else [int(v) for v in args.devices.split(',')]
    if not devices or len(set(devices)) != len(devices) or any(v < 0 or v >= torch.cuda.device_count() for v in devices):
        parser.error('Requested CUDA devices are unavailable or duplicated')
    physical = os.environ.get('CUDA_VISIBLE_DEVICES', ','.join(str(i) for i in range(torch.cuda.device_count()))).split(',')
    assets = read(ROOT/'configs/assets.json')
    weight = (args.weights or ROOT/assets['model_directory']/'model.pth').resolve()
    recipe = read(args.config.resolve())
    with weight.open('rb') as handle:
        digest = hashlib.file_digest(handle, 'sha256').hexdigest()
    if args.weights is None and digest != recipe['checkpoint_sha256']:
        raise ValueError('The model file does not match the supplied inference recipe')
    if args.config.resolve() != (ROOT/'configs/inference.json').resolve() and digest != recipe['checkpoint_sha256']:
        raise ValueError('A separately selected inference configuration must match its model SHA256')
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    started = time.time()
    children = []
    try:
        for rank, device in enumerate(devices):
            shard = images[rank::len(devices)]
            if not shard: continue
            manifest = output/f'inputs.{rank}.json'
            manifest.write_text(json.dumps([str(p) for p in shard]), encoding='utf-8')
            env = dict(os.environ)
            for key in ('PYTHONPATH', 'STEEL_RF_CONFIG', 'STEEL_INITIAL_WEIGHTS', 'STEEL_TRAIN_OUTPUT', 'STEEL_TRAIN_DATA', 'STEEL_RF_ADMISSION'):
                env.pop(key, None)
            env.update(CUDA_VISIBLE_DEVICES=physical[device], STEEL_INFERENCE='1', STEEL_RF_CONFIG=str(ROOT/'configs/stabilize_training.json'), HF_HUB_OFFLINE='1',
                       TRANSFORMERS_OFFLINE='1', NPY_DISABLE_CPU_FEATURES='AVX512F,AVX512_SKX',
                       OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
            log = (output/f'worker.{rank}.log').open('w', encoding='utf-8')
            command = [sys.executable, '-u', str(ROOT/'src/infer_worker.py'), '--manifest', str(manifest),
                       '--output', str(output/f'shard.{rank}'), '--weights', str(weight), '--config',str(args.config.resolve())]
            if args.save_raw:command+=['--save-raw']
            if args.weights is not None:
                command += ['--expected-weight-sha256', digest]
            process = subprocess.Popen(command, cwd=output, env=env, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
            children.append((rank, process, log))
        while any(process.poll() is None for _, process, _ in children):
            if any(process.poll() not in (None, 0) for _, process, _ in children):
                raise RuntimeError(f'Inference worker failed; inspect logs in {output}')
            time.sleep(1)
        if any(process.returncode != 0 for _, process, _ in children):
            raise RuntimeError(f'Inference worker failed; inspect logs in {output}')
        predictions, processed, records = [], [], []
        for rank, _, _ in children:
            result = read(output/f'shard.{rank}'/'result.json')
            predictions.extend(result['predictions']); processed.extend(result['processed']); records.extend(result['inputs'])
        if sorted(processed) != sorted(p.name for p in images):
            raise ValueError('Processed input coverage does not match the input list')
        classes = recipe['classes']
        predictions.sort(key=lambda r: (Path(r['image_id']).stem, classes.index(r['category_name']), -r['score'],
                                        r['bbox'][0], r['bbox'][1], r['bbox'][2]-r['bbox'][0], r['bbox'][3]-r['bbox'][1]))
        (output/'submission.json').write_text(json.dumps(predictions, separators=(',', ':'), allow_nan=False), encoding='utf-8')
        report = dict(status='passed', images=len(images), predictions=len(predictions), devices=devices,
                      seconds=time.time()-started, processed=sorted(processed), inputs=sorted(records, key=lambda r:r['name']),
                      checkpoint_sha256=digest, fresh_inference=True, python=sys.version, torch=torch.__version__, cuda=torch.version.cuda)
        report.update(inference_config=recipe, inference_config_sha256=hashlib.sha256(args.config.read_bytes()).hexdigest(),raw_saved=args.save_raw,explicit_retrained_weight=args.weights is not None,
                      frozen_inference_parameters=True, original_reference_weight=digest==recipe['checkpoint_sha256'])
        (output/'run.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
        print(json.dumps({k:v for k,v in report.items() if k not in ('processed','inputs')}, ensure_ascii=False))
    finally:
        for _, process, log in children:
            if process.poll() is None:
                process.terminate()
                try: process.wait(timeout=30)
                except subprocess.TimeoutExpired: process.kill(); process.wait()
            log.close()

if __name__ == '__main__':
    main()
