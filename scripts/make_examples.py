from pathlib import Path
import json
import shutil
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from backend.config import DATA
from backend.db import get_character
from backend.artifacts import snapshot_folder,write_json
from backend.vision import Gallery
from backend.jobs import locked_stage

@locked_stage
def main():
    gallery=Gallery();gallery.load()
    rows=json.loads((snapshot_folder('features',gallery.meta.get('feature_version','legacy'))/'records.json').read_text(encoding='utf-8'))
    examples=[];seen=set();folder=DATA/'examples';folder.mkdir(exist_ok=True)
    for row in rows:
        if row['split']!='test' or row['character_id'] in seen:continue
        character=get_character(row['character_id'])
        target=folder/Path(row['path']).name
        shutil.copyfile(DATA/row['path'],target)
        examples.append({'name':character.get('name_cn') or character['name'],
                         'url':'/examples/'+target.name,'character_id':row['character_id'],
                         'split':'test','post_url':row.get('post_url',''),'source':'Danbooru'})
        seen.add(row['character_id'])
        if len(examples)==4:break
    write_json(folder/'index.json',examples)
    print(f'{len(examples)} held-out examples ready')

if __name__=='__main__':main()
