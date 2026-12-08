"""Run a recorded training stage, including its data checks and checkpoint recovery."""
# 模块说明：训练入口：选择已记录的训练阶段，校验初始化、数据与设备，再启动对应实现。
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
STAGES = {
    'context': ('context_training.json', 'src/context/train.py', 'src/context/checkpoint_check.py'),
    'stabilize': ('stabilize_training.json', 'src/stabilize/train.py', 'src/stabilize/checkpoint_check.py'),
    'base': ('base_training.json', 'src/base_train.py', 'src/base_checkpoint_check.py'),
    'robust': ('training.json', 'src/train.py', 'src/checkpoint_check.py'),
    'contrastive': ('contrastive_training.json', 'src/contrastive/train.py', 'src/contrastive/checkpoint_check.py'),
    'denoising': ('denoising_training.json', 'src/denoising/train.py', 'src/denoising/checkpoint_check.py'),
}

def read(path):
    return json.loads(path.read_text(encoding='utf-8'))

def training_environment(stage):
    """Restore the CPU thread settings used by the original stage launchers."""
    env = dict(os.environ)
    for key in ('PYTHONPATH', 'STEEL_INFERENCE', 'STEEL_RF_ADMISSION', 'STEEL_CHECKPOINT_DIRECTORY','STEEL_TRAIN_MODE','STEEL_FIXED_STAGE'):
        env.pop(key, None)
    env.update(OMP_NUM_THREADS='4', OPENBLAS_NUM_THREADS='1')
    # 原基础阶段未显式设置MKL；其余阶段的原启动脚本均固定为1。
    if stage != 'base':
        env['MKL_NUM_THREADS'] = '1'
    return env

# 为多进程套接字选择较短的同盘临时目录，防止中文或较深输出路径触及系统长度限制。
def private_temporary(output, requested):
    candidates = [requested.resolve()] if requested else [output, *output.parents]
    for parent in candidates:
        if (parent.is_dir() and parent.stat().st_dev == output.stat().st_dev
                and len(os.fsencode(parent)) <= 40 and os.access(parent, os.W_OK | os.X_OK)):
            return tempfile.TemporaryDirectory(prefix='.steel-', dir=parent)
    raise ValueError('Set --tmp-dir to a writable directory on the output disk, at most 40 UTF-8 bytes long')

# 各训练阶段保持记录中的设备数与有效 batch=48；预测设备数由另一入口独立设置。
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode',choices=['fixed','complete'],default='fixed')
    parser.add_argument('--stage', choices=STAGES, default='denoising')
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--devices', help='Recorded devices: 4 for base/robust/context/stabilize; 1 for contrastive/denoising')
    parser.add_argument('--prepare-only', action='store_true')
    parser.add_argument('--admission', action='store_true', help='Short backward/validation/checkpoint check; no quality claim')
    parser.add_argument('--resume', type=Path)
    parser.add_argument('--initial-weights', type=Path, help='Previous-stage detector parameters for a new training chain')
    parser.add_argument('--tmp-dir', type=Path)
    parser.add_argument('--checkpoint-dir', type=Path, help='Optional separate checkpoint disk for contrastive/denoising stages')
    args = parser.parse_args()
    filename, entry, checker = STAGES[args.stage]
    config = read(ROOT/'configs'/filename)
    devices = (args.devices or ','.join(str(i) for i in range(config['train']['devices']))).split(',')
    if len(devices) != config['train']['devices'] or len(set(devices)) != len(devices) or not all(v.isdecimal() for v in devices):
        parser.error('Training requires the recorded stage GPU count; inference device count is independent')
    assert config['train']['batch_size'] * config['train']['grad_accum_steps'] * len(devices) == 48
    assets = read(ROOT/'configs/assets.json')
    weight = (args.initial_weights or ROOT/assets['model_directory']/config['initialization']['filename']).resolve()
    with weight.open('rb') as handle: digest = hashlib.file_digest(handle, 'sha256').hexdigest()
    if args.initial_weights:
        if args.stage == 'base': parser.error('Base training uses the supplied public initialization')
        config['initialization'].update(sha256=digest, type='Explicit preceding-stage detector parameters')
    elif digest != config['initialization']['sha256']:
        raise ValueError('Initialization parameters do not match the recorded training stage')
    if not args.data.is_dir(): parser.error('--data must name an existing directory')
    output = args.output.resolve()
    if args.resume:
        if not output.is_dir() or not args.resume.is_file(): parser.error('Resume requires an existing output and checkpoint')
    else:
        output.mkdir(parents=True, exist_ok=False)
    runtime = output/'runtime_config.json'
    if runtime.exists():
        if read(runtime) != config: raise ValueError('Resume must use the same configuration and initialization')
    else:
        runtime.write_text(json.dumps(config, indent=2), encoding='utf-8')
    env = training_environment(args.stage)
    env['STEEL_FIXED_STAGE'] = args.stage
    env['STEEL_TRAIN_MODE'] = args.mode
    if not args.prepare_only:
        import torch
        if any(int(v) >= torch.cuda.device_count() for v in devices): parser.error('A requested training GPU is unavailable')
        visible = os.environ.get('CUDA_VISIBLE_DEVICES', ','.join(str(i) for i in range(torch.cuda.device_count()))).split(',')
        physical = ','.join(visible[int(v)] for v in devices)
    else:
        physical = ''
    env.update(STEEL_TRAIN_DATA=str(args.data.resolve()), STEEL_TRAIN_OUTPUT=str(output),
               STEEL_RF_CONFIG=str(runtime), STEEL_INITIAL_WEIGHTS=str(weight), CUDA_VISIBLE_DEVICES=physical,
               NPY_DISABLE_CPU_FEATURES='AVX512F,AVX512_SKX', PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True',
               HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
    if args.checkpoint_dir:
        if args.stage not in ('contrastive','denoising'): parser.error('--checkpoint-dir applies to contrastive/denoising stages')
        checkpoint_dir = args.checkpoint_dir.resolve()
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        env['STEEL_CHECKPOINT_DIRECTORY'] = str(checkpoint_dir)
    with private_temporary(output, args.tmp_dir) as temporary:
        env.update(TMPDIR=temporary, TMP=temporary, TEMP=temporary)
        (output/'launch.json').write_text(json.dumps(dict(stage=args.stage,devices=devices,
            initialization_sha256=digest,temporary_directory=temporary,checkpoint_directory=env.get('STEEL_CHECKPOINT_DIRECTORY'),training_mode=args.mode,
            thread_environment={key:env.get(key) for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS')},
            functional_check=args.admission,resumed=bool(args.resume)),indent=2),encoding='utf-8')
        command = [sys.executable, str(ROOT/'fixed_training_worker.py')]
        if not args.resume:
            subprocess.run(command+['--prepare'], cwd=output, env=env, check=True)
        if args.prepare_only: return
        options = ['--admission'] if args.admission else []
        if args.resume: options += ['--resume', str(args.resume.resolve())]
        subprocess.run(command+options, cwd=output, env=env, check=True)
        if args.admission and not args.resume:
            subprocess.run([sys.executable,str(ROOT/checker)],cwd=output,env=env,check=True)

if __name__ == '__main__':
    main()
