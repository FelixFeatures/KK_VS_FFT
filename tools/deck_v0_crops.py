"""Crop the plots of KKR_V0 from the saved outputs of 1_KK_analysis/01_loading_and_calibration.ipynb -> Plots/v0_*.png.
Cell indices: 27 = ROI / regions (58389), 34 = joint calibration, 38 = calibrated load (58400). Check them if the
notebook changes. Then: powershell -File tools/build_deck_v0.ps1"""
import base64, io, json
from pathlib import Path
from PIL import Image

R = Path(__file__).resolve().parents[1]
nb = json.loads((R / '1_KK_analysis/01_loading_and_calibration.ipynb').read_text(encoding='utf8'))


def img(cell):
    for o in nb['cells'][cell].get('outputs', []):
        if 'image/png' in o.get('data', {}):
            return Image.open(io.BytesIO(base64.b64decode(o['data']['image/png'])))
    raise ValueError(f'cell {cell}: no image output')


P = R / 'Plots'
img(27).crop((0, 38, 1742, 690)).save(P / 'v0_rotation_roi_58389.png')
img(27).crop((800, 178, 1232, 640)).save(P / 'v0_title_58389.png')
img(34).save(P / 'v0_calibration_plan1.png')
img(38).save(P / 'v0_calibrated_load_58400.png')
print('written:', *sorted(p.name for p in P.glob('v0_*.png')))
