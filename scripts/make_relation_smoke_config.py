"""Create a separate 3-epoch CPU smoke recipe without changing experiment configs."""
import json
from pathlib import Path

config=json.loads(Path('configs/relation_v1.json').read_text())
config.update(size=128,epochs=3,warmup_epochs=1,relation_ramp_epochs=1,out='runs/relation_v1_smoke')
config['model']['base']=8
config['model']['relation'].update(dim=16,heads=2,ffn_dim=32,kernel_size=3)
path=Path('artifacts/relation_v1_validation/smoke_config.json')
path.parent.mkdir(parents=True,exist_ok=True)
path.write_text(json.dumps(config,indent=2)+'\n')
print(path)
