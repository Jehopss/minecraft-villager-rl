# pilih.py SEED : dua desa dengan mulut gua terbanyak + dua desa dengan tebing terbanyak di dunia itu, format x,z;x,z
import sys
from pathlib import Path
import pandas as pd
s = pd.read_csv(Path(__file__).parent / f'data/skor_{sys.argv[1]}.txt', header=None, names=['seed', 'x', 'z', 'mulut', 'tebing', 'biome'])
g = s.nlargest(2, 'mulut')
t = s.drop(g.index).nlargest(2, 'tebing')
print(';'.join(f'{x},{z}' for x, z in pd.concat([g, t])[['x', 'z']].values))
