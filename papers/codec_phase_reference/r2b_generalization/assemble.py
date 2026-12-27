from pathlib import Path
import json,re
from audit import OUTPUT
data=json.loads(OUTPUT.read_text())
gap=data['B1_odd_minus_standard_known_db']
template='\n\n'.join(Path(k+'.md').read_text().strip() for k in ('summary','cross','findings','methods','reproduce'))
template=template.replace('{{gap}}',f"{gap['mean']:.2f} [{gap['ci95'][0]:.2f}, {gap['ci95'][1]:.2f}]")
text=re.sub(r'\{\{(\w+)\}\}',lambda m:Path('tables',m.group(1)+'.md').read_text().strip(),template)
assert '{{' not in text
Path('report.md').write_text(text+'\n')
