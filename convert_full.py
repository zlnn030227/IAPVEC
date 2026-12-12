import csv, json
from collections import defaultdict
from pathlib import Path
import numpy as np
import rasterio
from rasterio.features import shapes
from affine import Affine

root = Path('/mnt/d/data/IAPVec/AI4Boundaries')
out = root / 'IAPVec_full'
out.mkdir(exist_ok=True)
(out / 'annotations').mkdir(exist_ok=True)
lookup = {}
with (root / 'ai4boundaries_ftp_urls_orthophoto_split.csv').open(encoding='utf-8-sig', newline='') as f:
    for row in csv.DictReader(f): lookup[row['file_id']] = row['split']
report = {}
for split in ('train', 'val', 'test'):
    target = out / 'annotations' / (split + '.json')
    if target.exists():
        print(f'{target} already exists; refusing to overwrite', flush=True)
        continue
    coco = {'info': {'description': 'AI4Boundaries full dataset'}, 'licenses': [], 'images': [], 'annotations': [], 'categories': [{'id': 1, 'name': 'cropland_parcel', 'supercategory': 'agriculture'}]}
    skipped = []
    empty = holes = 0
    files = sorted((root / 'images' / split).glob('*.tif'))
    for ix, image_path in enumerate(files, 1):
        sample_id = image_path.name.removesuffix('_ortho_1m_512.tif')
        mask_path = root / 'masks' / split / (sample_id + '_ortholabel_1m_512.tif')
        if not mask_path.exists() or lookup.get(sample_id) != split:
            skipped.append({'id': sample_id, 'reason': 'mask missing or split mismatch'})
            continue
        with rasterio.open(image_path) as img, rasterio.open(mask_path) as src:
            if img.width != 512 or img.height != 512 or img.count != 3 or src.count != 4 or src.shape != img.shape or src.crs != img.crs or not src.transform.almost_equals(img.transform):
                skipped.append({'id': sample_id, 'reason': 'image/mask geometry mismatch'})
                continue
            ids = src.read(4)
            ids = np.where((ids > 0) & np.isfinite(ids), ids, 0).astype('int32')
            items = defaultdict(list)
            for geom, value in shapes(ids, mask=ids > 0, transform=Affine.identity(), connectivity=4):
                rings = geom['coordinates']
                holes += max(0, len(rings)-1)
                points = [float(n) for xy in rings[0][:-1] for n in xy]
                if len(points) >= 6: items[int(value)].append(points)
            iid = len(coco['images']) + 1
            if not items: empty += 1
            for label, polys in sorted(items.items()):
                ys, xs = np.nonzero(ids == label)
                if not len(xs): continue
                coco['annotations'].append({'id': len(coco['annotations'])+1, 'image_id': iid, 'category_id': 1, 'segmentation': polys, 'area': int(len(xs)), 'bbox': [int(xs.min()), int(ys.min()), int(xs.max()-xs.min()+1), int(ys.max()-ys.min()+1)], 'iscrowd': 0})
            coco['images'].append({'id': iid, 'file_name': image_path.name, 'width': 512, 'height': 512})
        if ix % 100 == 0: print(f'{split}: {ix}/{len(files)}', flush=True)
    temp = target.with_suffix('.json.tmp')
    with temp.open('w', encoding='utf-8') as f: json.dump(coco, f, ensure_ascii=False, separators=(',', ':'))
    temp.replace(target)
    report[split] = {'source_images': len(files), 'images': len(coco['images']), 'annotations': len(coco['annotations']), 'empty_images': empty, 'hole_rings': holes, 'skipped': skipped}
    print(f'{split} complete: {report[split]}', flush=True)
with (out / 'conversion_report.json').open('w', encoding='utf-8') as f: json.dump(report, f, ensure_ascii=False, indent=2)
print('Done:', out, flush=True)
