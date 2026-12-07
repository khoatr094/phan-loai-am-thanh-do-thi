import json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
PROFILE=json.loads((ROOT/'configs/beats.json').read_text(encoding='utf-8'))
def legacy_extensions_enabled():return False
