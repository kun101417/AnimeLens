"""Rebuild profiles from verified TRAIN records, preserving independent evaluation."""
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from backend.config import DATA
from backend.jobs import locked_stage
from backend.profiles import refresh_profiles

@locked_stage
def main():
    rows=[json.loads(line) for line in (DATA/'splits.jsonl').read_text(encoding='utf-8').splitlines() if line.strip()]
    print(json.dumps(refresh_profiles(rows)),flush=True)

if __name__=='__main__':main()
