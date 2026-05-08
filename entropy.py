import math
from collections import Counter
 
# ── DATASET ─────────────────────────────────────────────────
dataset = [
    {'Outlook':'Sunny',    'Temperature':'Hot',  'Humidity':'High',   'Wind':'Weak',   'Play':'No'},
    {'Outlook':'Sunny',    'Temperature':'Hot',  'Humidity':'High',   'Wind':'Strong', 'Play':'No'},
    {'Outlook':'Overcast', 'Temperature':'Hot',  'Humidity':'High',   'Wind':'Weak',   'Play':'Yes'},
    {'Outlook':'Rain',     'Temperature':'Mild', 'Humidity':'High',   'Wind':'Weak',   'Play':'Yes'},
    {'Outlook':'Rain',     'Temperature':'Cool', 'Humidity':'Normal', 'Wind':'Weak',   'Play':'Yes'},
    {'Outlook':'Rain',     'Temperature':'Cool', 'Humidity':'Normal', 'Wind':'Strong', 'Play':'No'},
    {'Outlook':'Overcast', 'Temperature':'Cool', 'Humidity':'Normal', 'Wind':'Strong', 'Play':'Yes'},
    {'Outlook':'Sunny',    'Temperature':'Mild', 'Humidity':'High',   'Wind':'Weak',   'Play':'No'},
    {'Outlook':'Sunny',    'Temperature':'Cool', 'Humidity':'Normal', 'Wind':'Weak',   'Play':'Yes'},
    {'Outlook':'Rain',     'Temperature':'Mild', 'Humidity':'Normal', 'Wind':'Weak',   'Play':'Yes'},
    {'Outlook':'Sunny',    'Temperature':'Mild', 'Humidity':'Normal', 'Wind':'Strong', 'Play':'Yes'},
    {'Outlook':'Overcast', 'Temperature':'Mild', 'Humidity':'High',   'Wind':'Strong', 'Play':'Yes'},
    {'Outlook':'Overcast', 'Temperature':'Hot',  'Humidity':'Normal', 'Wind':'Weak',   'Play':'Yes'},
    {'Outlook':'Rain',     'Temperature':'Mild', 'Humidity':'High',   'Wind':'Strong', 'Play':'No'},
]
 
TARGET = 'Play'   # classification label
 
# ── FUNCTION 1: ENTROPY ─────────────────────────────────────
def entropy(data, target=TARGET):
    '''
    Calculate Shannon entropy for a dataset.
    H(S) = - sum( p_i * log2(p_i) )  for each class i
    '''
    n = len(data)
    if n == 0:
        return 0.0
    counts = Counter(row[target] for row in data)
    h = 0.0
    for count in counts.values():
        p = count / n          # probability of this class
        if p > 0:
            h -= p * math.log2(p)
    return h
 
# ── FUNCTION 2: INFORMATION GAIN ────────────────────────────
def information_gain(data, feature, target=TARGET):
    '''
    IG(S, A) = H(S) - sum_v [ |Sv|/|S| * H(Sv) ]
    where Sv is the subset where feature A has value v.
    '''
    total     = len(data)
    H_S       = entropy(data, target)
    values    = set(row[feature] for row in data)
    weighted  = 0.0
 
    print(f'\n  Feature: {feature}')
    print(f'  H(S) = {H_S:.4f}')
    for val in sorted(values):
        subset    = [row for row in data if row[feature] == val]
        H_sv      = entropy(subset, target)
        weight    = len(subset) / total
        contrib   = weight * H_sv
        weighted += contrib
        print(f'    {val:10s}: |Sv|={len(subset):2d}  H={H_sv:.4f}  weight={weight:.4f}  contrib={contrib:.4f}')
 
    ig = H_S - weighted
    print(f'  Weighted entropy = {weighted:.4f}')
    print(f'  IG({feature}) = {H_S:.4f} - {weighted:.4f} = {ig:.4f}')
    return ig
 
# ── MAIN: COMPUTE IG FOR ALL FEATURES ───────────────────────
features = ['Outlook', 'Temperature', 'Humidity', 'Wind']
 
print('=' * 55)
print('  ENTROPY AND INFORMATION GAIN – Play Tennis Dataset')
print('=' * 55)
print(f'\nTotal dataset size : {len(dataset)}')
print(f'Total entropy H(S) : {entropy(dataset):.4f}')
 
gains = {}
for feat in features:
    gains[feat] = information_gain(dataset, feat)
 
# ── SUMMARY ─────────────────────────────────────────────────
print('\n' + '=' * 55)
print('  SUMMARY')
print('=' * 55)
for feat, ig in sorted(gains.items(), key=lambda x: -x[1]):
    marker = '  <-- BEST SPLIT (Root Node)' if ig == max(gains.values()) else ''
    print(f'  IG({feat:<12s}) = {ig:.4f}{marker}')
 
best = max(gains, key=gains.get)
print(f'\n  => Best feature to split on: {best}')
