import os
from pathlib import Path
from dotenv import load_dotenv
ROOT=Path(__file__).resolve().parents[1]
load_dotenv(ROOT/'.env', override=False)
def env(k, d=''): return os.environ.get(k,d)
def csv(k): return [x.strip() for x in env(k).split(',') if x.strip()]
def path(p):
    p=ROOT/p; p.parent.mkdir(parents=True,exist_ok=True); return p
