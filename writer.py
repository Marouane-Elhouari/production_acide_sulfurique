import pandas as pd 
import csv

from tqdm import tqdm
from lecture_donnes_acide_sulfirique import attempt, interf, list_tags, list_tags, preflight, sim
DATA = "data.csv"
samples = pd.read_csv(DATA).to_dict(orient='records')
with open (DATA ,  'a' ,  newline = "") as f :
    writer = None 
    if writer is None :
        for samp in tqdm(range(len(samples))) :
            x = samples[samp]
            res = attempt(interf, sim, x)[1]
            row = {'sample_id' : i  , **x , **res}
            writer = csv.DictWriter(f , fieldnames = list (row.keys()))
            writer.writeheader()

import argparse 
ap = argparse.ArgumentParser()
ap.add_argument("--list", action = "store_true")
ap.add_argument("--test", action = "store_true")
ap.add_argument('--n' , type = int , default = 4500)
args = ap.parse_args()
if args.list :
    print(list_tags(sim))
    exit()
if args.test : 
    print(preflight(interf, sim))
    exit()
    
    