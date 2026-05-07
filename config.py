import os
import urllib.request

# -----------------
# DATASET ROOTS
# Set DATA_ROOT and PROJECT_ROOT via environment variables, or edit directly below.
# -----------------
_DATA    = os.environ.get('DATA_ROOT',    '/path/to/data')
_PROJECT = os.environ.get('PROJECT_ROOT', '/path/to/project')

cifar_10_root  = os.path.join(_DATA, 'cifar10')
cifar_100_root = os.path.join(_DATA, 'cifar100')
cub_root       = _DATA
aircraft_root  = os.path.join(_DATA, 'fgvc-aircraft-2013b')
car_root       = _DATA
pets_root      = os.path.join(_DATA, 'oxford_pets')

# -----------------
# PRETRAINED WEIGHTS (auto-download if missing)
# -----------------
_PRETRAIN_URLS = {
    'dino_vitbase16_pretrain.pth':
        'https://dl.fbaipublicfiles.com/dino/dino_vitbase16_pretrain/dino_vitbase16_pretrain.pth',
    'dinov2_vitb14_reg4_pretrain.pth':
        'https://dl.fbaipublicfiles.com/dinov2/dinov2_vitb14/dinov2_vitb14_reg4_pretrain.pth',
}

def _ensure_pretrain(filename):
    path = os.path.join(_DATA, filename)
    if not os.path.exists(path):
        url = _PRETRAIN_URLS[filename]
        print(f'[config] Downloading {filename} ...')
        os.makedirs(_DATA, exist_ok=True)
        urllib.request.urlretrieve(url, path)
        print(f'[config] Saved to {path}')
    return path

dino_pretrain_path   = _ensure_pretrain('dino_vitbase16_pretrain.pth')
dinov2_pretrain_path = _ensure_pretrain('dinov2_vitb14_reg4_pretrain.pth')

# OSR Split dir
osr_split_dir = os.path.join(os.path.dirname(__file__), 'data', 'ssb_splits')

# -----------------
# OUTPUT PATH
# -----------------
exp_root = os.environ.get('EXP_ROOT', os.path.join(_PROJECT, 'dev_outputs'))
