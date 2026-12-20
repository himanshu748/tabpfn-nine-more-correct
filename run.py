"""Exact paired sign-test sensitivity from accuracy margins, no independence between models."""
from pathlib import Path
import csv,math
import argparse

def bounds(n,a,b):
    # Let x be correct in both. Intersection ranges from max(0,a+b-n) to min(a,b).
    for x in [min(a,b),max(0,a+b-n)]:
        wins,losses=b-x,a-x
        d=wins+losses
        prob=min(1,2*sum(math.comb(d,i) for i in range(min(wins,losses)+1))/2**d)
        yield wins,losses,prob

if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('--file',default=Path(__file__).with_name('bench.csv'))
    rows=list(csv.DictReader(open(cli.parse_args().file)))
    for base in rows:
        if base['mode']!='off' or not base['accuracy']:continue
        for alt in rows:
            if alt['mode']=='off' or any(base[k]!=alt[k] for k in ['dataset','seed','train_rows','test_rows']):continue
            n=int(base['test_rows'])
            a,b=[round(n*float(r['accuracy'])) for r in [base,alt]]
            assert all(abs(float(r['accuracy'])*n-k)<1e-6 for r,k in [(base,a),(alt,b)])
            print(base['dataset'],alt['mode'],a,b,'extra correct',b-a)
            for w,l,p in bounds(n,a,b):print(f'  gains {w} losses {l} exact p={p:.6f}')
            print('Balanced accuracy change',round(float(alt['balanced_accuracy'])-float(base['balanced_accuracy']),6))
