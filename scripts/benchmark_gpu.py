"""Select the fastest available DirectML adapter; re-run when moving to another PC."""
import json
import os
import sys
import time
from pathlib import Path
import numpy as np
from PIL import Image
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from backend.config import DATA
from backend.vision import extract,session

if __name__=='__main__':
    import onnxruntime as ort
    if 'DmlExecutionProvider' not in ort.get_available_providers():
        print('DirectML not installed; using the configured CPU/CUDA provider')
        raise SystemExit(0)
    im=Image.new('RGB',(384,384),(145,165,210));results=[]
    for device in range(2):
        os.environ['ANIMELENS_DML_DEVICE']=str(device);session.cache_clear()
        try:
            extract([im]);start=time.perf_counter()
            for _ in range(5):features=extract([im])
            if not np.isfinite(features).all():continue
            results.append({'device':device,'seconds':(time.perf_counter()-start)/5})
        except Exception as e:print(f'Adapter {device}: {type(e).__name__}',flush=True)
    if not results:raise RuntimeError('No usable DirectML adapter')
    best=min(results,key=lambda x:x['seconds'])
    settings={'dml_device':best['device'],'selection':'measured CCIP latency','benchmarks':results}
    (DATA/'runtime.json').write_text(json.dumps(settings,indent=2),encoding='utf-8')
    print(json.dumps(settings),flush=True)
