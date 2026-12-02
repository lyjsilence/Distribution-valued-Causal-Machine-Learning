import argparse
from pathlib import Path
import numpy as np
from simulation.report import export

ROOT=Path(__file__).resolve().parent


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--mode',choices=('archive','train','check'),default='archive')
    parser.add_argument('--output',type=Path,default=ROOT/'outputs/paper')
    parser.add_argument('--cache',type=Path,default=ROOT/'outputs/models')
    parser.add_argument('--reps',type=int,default=100)
    parser.add_argument('--device',default='cuda')
    args=parser.parse_args()
    with np.load(ROOT/'reference/results.npz') as f:data={k:f[k] for k in f.files}
    if args.mode=='train':
        from simulation.run import train
        with np.load(ROOT/'reference/grid_truth.npz') as f:truth={k:f[k] for k in f.files}
        data=train(data,truth,args.cache,args.reps,args.device)
    elif args.mode=='check':
        from simulation.check import check
        check(args.cache,args.device)
    export(data,args.output)


if __name__=='__main__':main()
