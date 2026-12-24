from pathlib import Path
import os

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get('ANIMELENS_DATA', ROOT / 'data')).resolve()
DATA.mkdir(parents=True, exist_ok=True)
MODELS = DATA / 'models'
DB = DATA / 'animelens.sqlite3'
CCIP_MODEL = 'ccip-caformer-24-randaug-pruned'
USER_AGENT = 'AnimeLens/0.1 (local academic character recognition project)'
