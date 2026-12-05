"""General I/O and plotting helpers."""
import hashlib
from pathlib import Path
import matplotlib.pyplot as plt

def digest(path,algorithm='sha256'):
    h=hashlib.new(algorithm)
    with open(path,'rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''): h.update(chunk)
    return h.hexdigest()

def finish(state, name):
    state.FIG.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(state.FIG/f'{name}.png', dpi=160, bbox_inches='tight')
    plt.close()

def atomic_csv(frame, path, index=False):
    path=Path(path)
    tmp=path.with_name(path.name+'.part')
    frame.to_csv(tmp,index=index)
    tmp.replace(path)

def display(value):
    """CLI-friendly representation of former notebook displays."""
    if hasattr(value,'to_string'):
        print(value.to_string())
    else:
        print(value)
