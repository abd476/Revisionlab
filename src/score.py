"""Inspect the local model's raw style score. Uncalibrated."""
import json
from pathlib import Path
import sys
from sklearn.feature_extraction.text import TfidfVectorizer
from scipy.special import expit
import numpy as np

def score(text):
    m=json.loads(Path('models/style.json').read_text())
    v=TfidfVectorizer(analyzer='char_wb', ngram_range=(3,5), vocabulary=m['terms'])
    v.idf_=np.array(m['idf'])
    return float(expit((v.transform([text]) @ np.array(m['coef']))[0]+m['bias']))

if __name__=='__main__':
    print(score(' '.join(sys.argv[1:])))
