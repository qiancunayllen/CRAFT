import os

try:
    from dotenv import load_dotenv
    load_dotenv(os.path.join(os.path.dirname(os.path.abspath(__file__)), '.env'))
except ImportError:
    pass

DATA_ROOT = os.environ.get('OCD_DATA_ROOT', './datasets')

cub_root           = os.path.join(DATA_ROOT, 'cub')
stanford_cars_root = os.path.join(DATA_ROOT, 'stanford_cars')
pets_root          = os.path.join(DATA_ROOT, 'oxford_pets')
food_101_root      = os.path.join(DATA_ROOT, 'food101')
inaturalist_root   = os.path.join(DATA_ROOT, 'iNaturalist')

osr_split_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data', 'ssb_splits')
