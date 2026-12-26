"""Make numbered single-exposure prompts for fresh Luna subagents."""
import argparse
import hashlib
import json
from pathlib import Path
import random
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import calibration as cal

def cases(mode="arguments", selected=None):
    rows = [(c, s) for c in cal.panel(selected) for s in cal.TWOSIDES]
    random.Random(20261226).shuffle(rows)
    prefix = ("a" if mode=="arguments" else "v") if selected is None else ("b" if mode=="arguments" else "w")
    return {f"{prefix}{i:03d}": item for i,item in enumerate(rows,1)}

def export(folder, mode, selected=None):
    folder.mkdir(parents=True,exist_ok=True)
    for key,(case,side) in cases(mode,selected).items():
        text = case.render(side,mode)
        path = folder / key
        if path.exists() and path.read_text()!=text:
            raise ValueError(f"Prompt collision: {key}")
        path.write_text(text)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path)
    parser.add_argument("--mode",choices=("arguments","votes"),default="arguments")
    parser.add_argument("--selected",type=Path)
    args=parser.parse_args()
    export(args.folder,args.mode, json.loads(args.selected.read_text()) if args.selected else None)
