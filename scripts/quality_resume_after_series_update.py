"""Restart once at a completed collection boundary to apply new series provenance."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT/"data"
STOP = DATA/"STOP_REQUESTED"
MARK = "series provenance update; automatic resume\n"


def read_status():
    try:
        return json.loads((DATA/"sample_quality_status.json").read_text(encoding="utf8"))
    except (OSError, ValueError):
        return {}


def process_alive(pid):
    # On Windows, a positive tasklist match avoids changing any process state.
    result=subprocess.run(["tasklist","/FI",f"PID eq {pid}","/FO","CSV","/NH"],
                          capture_output=True, text=True, errors="replace")
    return f'"{pid}"' in result.stdout


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--worker",type=int,required=True)
    args=p.parse_args()
    requested=False
    while process_alive(args.worker):
        if STOP.exists() and not requested:
            print("Existing user pause respected.",flush=True)
            return
        state=read_status()
        if state.get("pid")==args.worker and state.get("stage") in {
            "quality_clean","quality_extract","quality_select_features","quality_train_gpu",
            "quality_build_and_validate","quality_gallery_ready","quality_rounds_finished"
        } and not requested:
            try:
                with STOP.open("x",encoding="utf8") as out:out.write(MARK)
            except FileExistsError:
                return
            requested=True
            print("Collection boundary reached; requesting cooperative restart.",flush=True)
        time.sleep(2)
    if STOP.exists():
        if not requested or STOP.read_text(encoding="utf8")!=MARK:
            return
        STOP.unlink()
    elif read_status().get("state")=="paused":
        return
    if not requested:
        # A source failure can be resumed once by the revised collector.
        if read_status().get("state")!="failed":
            return
    print("Starting revised priority pipeline.",flush=True)
    subprocess.run([sys.executable,"-u",str(ROOT/"scripts"/"quality_upgrade.py"),"--batch-raw","10000"],
                   cwd=ROOT,check=True)


if __name__=="__main__":
    main()
