"""Import the user's work list, preserving year and exact original title."""
from html.parser import HTMLParser
from pathlib import Path
import json
import sys
import hashlib
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend.config import DATA

class ScopeParser(HTMLParser):
    def __init__(self):
        super().__init__()
        self.kind = None
        self.parts = []
        self.year = ''
        self.rows = []

    def handle_starttag(self, tag, attrs):
        if tag == 'td':
            self.kind = dict(attrs).get('class')
            self.parts = []

    def handle_data(self, data):
        if self.kind:
            self.parts.append(data)

    def handle_endtag(self, tag):
        if tag == 'td':
            value = ''.join(self.parts).strip()
            if self.kind == 'intro':
                self.year = value
            if self.kind == 'cell' and value:
                self.rows.append({'id': hashlib.sha256(value.encode()).hexdigest()[:12],
                                  'title': value, 'year': self.year,
                                  'source': 'https://aaa1111sss.github.io/AnimeSeiDai-Reverse-Engineer/',
                                  'bangumi_id': None, 'status': 'pending'})
            self.kind = None

if __name__ == '__main__':
    p = ScopeParser()
    p.feed((DATA / 'source_page.html').read_text(encoding='utf-8'))
    rows = list({r['title']: r for r in p.rows}.values())
    (DATA / 'scope.json').write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps({'cells': len(p.rows), 'unique_titles': len(rows), 'first': rows[:2], 'last': rows[-2:]}, ensure_ascii=False))
