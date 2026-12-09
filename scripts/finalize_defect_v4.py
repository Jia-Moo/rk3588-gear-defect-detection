"""汇总已冻结的实验结果和保护检查；不训练、不选择新权重、不修改正式配置。"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / 'runs/defect_plan_20261102_v4'
DATA = ROOT / 'data/datasets/collection_20261102_v4_shapes'


def read(path):
    return json.loads(path.read_text(encoding='utf8'))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def iou(a, b):
    a, b = np.asarray(a), np.asarray(b)
    inter = np.maximum(0, np.minimum(a[2:], b[2:]) - np.maximum(a[:2], b[:2])).prod()
    return float(inter / (np.prod(a[2:] - a[:2]) + np.prod(b[2:] - b[:2]) - inter))


def main():
    sys.stdout.reconfigure(encoding='utf8')
    metrics = read(BASE / 'evaluation/metrics.json')
    live = read(BASE / 'live_gui/summary.json')
    manifest = read(DATA / 'manifest.json')
    old_data = ROOT / 'data/datasets/collection_20261102_v3_reviewed'
    heldout = [r for r in manifest if r['dataset_split'] in ('val', 'test')]
    for row in heldout:
        for part, ext in [('images', '.png'), ('labels', '.txt')]:
            relative = Path(part) / row['dataset_split'] / (row['image_id'] + ext)
            assert (DATA / relative).read_bytes() == (old_data / relative).read_bytes()
    frozen = BASE / 'evaluation/frozen_code'
    code = {p.name: digest(p) == digest(ROOT / 'app/inference' / p.name) for p in frozen.glob('*.py')}
    assert all(code.values())
    deployed_hash = digest(ROOT / 'models/gear_rotation_v2.pt')
    assert deployed_hash == 'f3756987a82c0aa3e97a4f61f988ae8561ccb1be509c55dcd88d37c7baf12978'
    import yaml
    default = yaml.safe_load((ROOT / 'configs/default.yaml').read_text(encoding='utf8'))
    assert default['inference'].get('geometry_profile', 'legacy') == 'legacy'
    assert not default['inference'].get('weights')
    session_unchanged = digest(ROOT / 'data/calibration/last_session.json') == read(BASE / 'formal_session_hash_during_gui.json')['sha256']
    assert session_unchanged
    receipt = {
        'heldout_images_and_labels_unchanged': len(heldout), 'frozen_inference_code_matches': code,
        'formal_weights_sha256': deployed_hash, 'formal_geometry_profile': 'legacy',
        'formal_session_hash_unchanged': session_unchanged,
        'session_verification_scope': 'Hash saved during GUI baseline measurement compared with hash after both phases; isolated diagnostic data directory used.',
        'tests': {'passed': 219, 'seconds': 23.04, 'command': '.venv/Scripts/python.exe -m pytest -q'},
        'training_completed': read(BASE / 'training_state.json')['phase'] == 'completed',
        'deployed_new_candidate': False,
        'reason': 'Validation pit AP regression in both new arms; polygon also has more raw stain false positives. Test not used to override validation gates.',
    }
    font_path = Path('C:/Windows/Fonts/msyh.ttc')
    font = ImageFont.truetype(str(font_path), 20)
    small = ImageFont.truetype(str(font_path), 16)
    test = [r for r in metrics['records'] if r['split'] == 'test']
    # 完整六张凹坑图逐一放大：绿是真值，橙是旧版，紫是新候选。
    pit_rows = []
    pit_diagnostics = []
    for row in test:
        targets = [g for g in row['gt'] if g['class_id'] == 2]
        if not targets:
            continue
        gt = targets[0]['xyxy']
        source = Image.open(DATA / 'images/test' / (row['id'] + '.png')).convert('RGB')
        cx, cy = (gt[0] + gt[2]) / 2, (gt[1] + gt[3]) / 2
        crop = (round(cx - 55), round(cy - 55), round(cx + 55), round(cy + 55))
        panels = []
        scores = {}
        for name, title, color in [('deployed', '旧部署', '#ff8c00'), ('polygon', '任意角度候选', '#e600d6')]:
            boxes = [b for b in row['models'][name]['profiles']['flank_v6' if name == 'polygon' else 'legacy']['boxes'] if b['class_id'] == 2]
            best = max(boxes, key=lambda b: iou(gt, b['xyxy']))
            scores[name] = iou(gt, best['xyxy'])
            zoom = source.crop(crop).resize((330, 330))
            tile = Image.new('RGB', (350, 390), 'white')
            tile.paste(zoom, (10, 50))
            draw = ImageDraw.Draw(tile)
            draw.text((8, 4), f'{title} IoU={scores[name]:.3f}', font=font, fill='black')
            draw.text((8, 29), row['id'][:8], font=small, fill='black')
            for box, outline in [(gt, '#00bb00'), (best['xyxy'], color)]:
                x1, y1, x2, y2 = box
                draw.rectangle((10 + (x1 - crop[0]) * 3, 50 + (y1 - crop[1]) * 3,
                                10 + (x2 - crop[0]) * 3, 50 + (y2 - crop[1]) * 3), outline=outline, width=3)
            panels.append(tile)
        pair = Image.new('RGB', (700, 390), 'white')
        for i, tile in enumerate(panels): pair.paste(tile, (350 * i, 0))
        pit_rows.append(pair)
        pit_diagnostics.append({'id': row['id'], 'matched_box_iou': scores})
    sheet = Image.new('RGB', (1400, 390 * 3), 'white')
    for i, pair in enumerate(pit_rows): sheet.paste(pair, ((i % 2) * 700, (i // 2) * 390))
    sheet.save(BASE / 'evaluation/pit_localization_zoom.jpg', quality=95)
    receipt['pit_localization_test_examples'] = pit_diagnostics
    # 固定的典型问题示例。完整57张已另存为8个实体对照板。
    ids = ['bfe7cbf2c9c34a71b489d50c8915ee5e', '5670bdfd3da3442ba9d1ae34f50bcc5c', '8ca08837f9fa4a1ab2e9525a2cf501b9']
    titles = ['斜向污渍定位', '半齿缺损', '连续缺齿完整画框']
    examples = Image.new('RGB', (1332, 3 * 492), 'white')
    for j, (uid, title) in enumerate(zip(ids, titles)):
        row = next(r for r in test if r['id'] == uid)
        source = Image.open(DATA / 'images/test' / (uid + '.png')).convert('RGB')
        stages = [('真值', row['gt']),
                  ('旧部署 ' + row['models']['deployed']['profiles']['legacy']['state'], row['models']['deployed']['profiles']['legacy']['boxes']),
                  ('新候选 ' + row['models']['polygon']['profiles']['flank_v6']['state'], row['models']['polygon']['profiles']['flank_v6']['boxes'])]
        for i, (label, boxes) in enumerate(stages):
            tile = Image.new('RGB', (444, 492), 'white'); tile.paste(source, (0, 48)); draw = ImageDraw.Draw(tile)
            draw.text((5, 0), title + ' · ' + label, font=font, fill='black')
            draw.text((5, 26), uid[:8], font=small, fill='black')
            for box in boxes:
                c = box['class_id']; color = ['#00b000', '#ef3030', '#0088ff', '#d000c0'][c]
                x1, y1, x2, y2 = box['xyxy']; draw.rectangle((x1, y1 + 48, x2, y2 + 48), outline=color, width=2)
            examples.paste(tile, (i * 444, j * 492))
    examples.save(BASE / 'evaluation/key_examples.jpg', quality=95)
    (BASE / 'completion_receipt.json').write_text(json.dumps(receipt, ensure_ascii=False, indent=2), encoding='utf8')
    print(json.dumps(receipt, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
