"""Return review evidence and new tests, without source replacement or environments."""
from pathlib import Path
import zipfile
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from backend.config import ROOT


def main():
    folder=ROOT/'handoff';folder.mkdir(exist_ok=True)
    required=[folder/'角色核对.csv',folder/'办公本报告.md']
    if any(not path.exists() for path in required):raise ValueError('Need the review CSV and office report before handoff')
    target=folder/'办公本结果.zip';temporary=folder/'办公本结果.tmp.zip'
    with zipfile.ZipFile(temporary,'w',zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(folder.iterdir()):
            if path.is_file() and path.suffix in {'.csv','.md','.txt','.json'}:archive.write(path,'handoff/'+path.name)
        for path in sorted((ROOT/'tests').glob('team_office_*.py')):archive.write(path,'tests/'+path.name)
        if (ROOT/'task.json').exists():archive.write(ROOT/'task.json','task.json')
    temporary.replace(target);print(str(target))


if __name__=='__main__':main()
