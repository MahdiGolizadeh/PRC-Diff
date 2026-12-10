"""Small YAML config loader with local ``_base_`` inheritance."""
from pathlib import Path
import yaml

def load_config(path):
    path = Path(path).resolve()
    data = yaml.safe_load(path.read_text()) or {}
    base = data.pop("_base_", None)
    if base:
        parent = load_config(path.parent / base)
        def merge(a,b):
            out=dict(a)
            for k,v in b.items(): out[k] = merge(out[k],v) if k in out and isinstance(out[k],dict) and isinstance(v,dict) else v
            return out
        data=merge(parent,data)
    return data
