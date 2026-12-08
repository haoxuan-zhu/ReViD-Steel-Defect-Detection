"""Read-only compatibility check before starting GPU work."""
# 模块说明：只读检查依赖版本、CUDA 可见设备和可选输出盘空间；不执行模型预测。
import argparse,importlib.metadata as metadata,json,platform,shutil,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parent
def main():
 p=argparse.ArgumentParser();p.add_argument('--requirements',type=Path,default=ROOT/'requirements.txt');p.add_argument('--devices',default='auto');p.add_argument('--training',action='store_true');p.add_argument('--stage',choices=['base','robust','contrastive','denoising','context','stabilize'],default='denoising');p.add_argument('--output-parent',type=Path);a=p.parse_args()
 errors=[];versions={}
 expected_python='3.11.13' if a.requirements.name=='requirements-prefix.txt' else '3.11.18'
 if platform.python_version()!=expected_python:errors.append(f'Python {expected_python} is required; found {platform.python_version()}')
 for line in a.requirements.read_text().splitlines():
  if '==' not in line:continue
  name,expected=line.strip().split('==')
  try:actual=metadata.version(name)
  except metadata.PackageNotFoundError:actual=None
  versions[name]=actual
  if actual!=expected:errors.append(f'{name}: expected {expected}; found {actual}')
 import torch
 devices=list(range(torch.cuda.device_count())) if a.devices=='auto' else [int(x) for x in a.devices.split(',')];gpus=[]
 if not devices:errors.append('No CUDA GPU is visible')
 if a.training and len(devices)!=(4 if a.stage in ('base','robust','context','stabilize') else 1):errors.append('Device count does not match the reference training stage')
 for index in devices:
  if index<0 or index>=torch.cuda.device_count():errors.append(f'CUDA device {index} is unavailable');continue
  prop=torch.cuda.get_device_properties(index)
  gpus.append(dict(index=index,name=prop.name,total_GiB=round(prop.total_memory/2**30,2),capability=[prop.major,prop.minor]))
 free=None
 if a.output_parent:
  parent=a.output_parent.resolve()
  if not parent.is_dir():errors.append('Output parent directory does not exist')
  else:
   free=shutil.disk_usage(parent).free
   if a.training and free<20*2**30:errors.append('Reserve at least 20 GiB for the full training output and checkpoint temporaries')
 result=dict(status='passed' if not errors else 'failed',python=platform.python_version(),cuda=torch.version.cuda,
  packages=versions,gpus=gpus,output_free_bytes=free,errors=errors)
 print(json.dumps(result,ensure_ascii=False,indent=2));raise SystemExit(bool(errors))
if __name__=='__main__':main()
