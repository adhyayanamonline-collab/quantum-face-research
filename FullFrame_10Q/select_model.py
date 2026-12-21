from pathlib import Path
import json,shutil
rows=json.loads(Path('refine.json').read_text())
assert len(rows)==4
chosen='refined.pt' if max(r['dice'] for r in rows[1:])>rows[0]['dice'] else 'stage1.pt'
print('Best validation Dice',chosen)
shutil.copyfile(chosen,'fullframe.pt')
