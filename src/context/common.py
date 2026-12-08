from pathlib import Path
import hashlib,json
def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))
def sha(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def save(path,obj):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n',encoding='utf-8',newline='\n');tmp.replace(path)
def ground_truths(image_dir, sources):
    from build_yolo_dataset import parse_voc
    from evaluate_detections import GroundTruth
    result, sizes = [], {}
    for sid in sources:
        w,h,objects,_ = parse_voc(image_dir/(sid+'.xml'))
        sizes[sid] = (w,h)
        for index, obj in enumerate(objects):
            a,b,c,d = obj.bbox
            box = (max(0,min(a,w)),max(0,min(b,h)),max(0,min(c,w)),max(0,min(d,h)))
            result.append(GroundTruth(f'{sid}|{obj.category}|{index}',sid,obj.category,
                                     box,min(box[2]-box[0],box[3]-box[1])))
    return result, sizes
