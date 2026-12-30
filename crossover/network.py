"""PS 165 FE 톨보이용 2웨이 네트워크의 예상 특성 계산.

kit_curve.json: 포칼 기술 시트의 0도 음압과 임피던스 곡선을 읽어 낸 값(키트 전체).
우퍼와 트위터를 따로 잰 자료가 없어서, 아래 '가정' 값은 측정 후 바꿔야 한다.
실행: python3 network.py  ->  result.json
"""
import json, os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
# 부품값: mH, uF, ohm
P = dict(L1=0.82, C1=10, R1=3.3, C2=15, C3=3.9, L2=0.22, C4=22, R2=4.7, R3=6.8)
# 고음 조절(J1): (R2, R3)로 나타낸 세 위치. 밝게는 R2를 건너뛰고, 중간은 R2만, 부드럽게는 R2와 R3
OPEN = 1e6
SWITCH = dict(bright=(1e-3, OPEN), mid=(P["R2"], OPEN), soft=(P["R2"], P["R3"]))
MID = {**P, "R3": OPEN}
# 앰프 출력 저항(ohm). 6V6 푸시풀의 4옴 단자를 1옴으로 가정, 반도체 앰프는 0.05 정도
AMP = 1.0
ORDER = ["L1", "C1", "R1", "C2", "C3", "L2", "C4", "R2", "R3"]

f = np.geomspace(100, 20000, 140); s = 2j * np.pi * f
db = lambda x: 20 * np.log10(np.abs(x))
par = lambda *a: 1 / sum(1 / x for x in a)

k = json.load(open(os.path.join(HERE, "kit_curve.json")))
kf, ks = np.array(k["f"]), np.array(k["spl"])
smooth = np.array([np.average(ks, weights=np.exp(-(np.log2(kf / q) / .45) ** 2)) for q in f])

def z_woofer(le):
    fs, qms, mms, bl = 62, 7, 15.2e-3, 5.4
    res, cm = bl**2 / (2 * np.pi * fs * mms / qms), mms / bl**2
    lc = 1 / ((2 * np.pi * fs) ** 2 * cm)
    return 3.3 + s * le + par(res * np.ones_like(s), s * lc, 1 / (s * cm))

def low(p, le, dcr=.2):
    load = par(z_woofer(le), 1 / (s * p["C1"] * 1e-6), p["R1"] + 1 / (s * p["C2"] * 1e-6))
    z = load + s * p["L1"] * 1e-3 + dcr
    return load / z, z

def high(p, re, fst):
    x = 1j * (f / fst - fst / f)
    zt = re + 3 / (1 + 1.6 * x) + s * 2e-5
    pad = par(zt, p["R3"] * np.ones_like(s)); load = p["R2"] + pad
    a = 1 / (s * p["C4"] * 1e-6) + load; b = par(s * p["L2"] * 1e-3 + .25, a)
    z = 1 / (s * p["C3"] * 1e-6) + b
    return b / z * pad / a, z

# 우퍼 자체 음압: 1.9 kHz까지는 시트 곡선에서 키트 네트워크를 뺀 값, 그 위는 평탄하다고 가정
kit = dict(L1=.39, C1=9.7, R1=1e6, C2=1e-3)
raw = smooth - db(low(kit, .12e-3)[0]); i = np.argmin(abs(f - 1900)); raw[f > 1900] = raw[i]

def woofer(bump):
    x = s / (2 * np.pi * 7000); b = s / (2 * np.pi * 775)
    r = raw + bump * np.exp(-(np.log2(f / 4300) / .35) ** 2)
    return 10 ** (r / 20) / (1 + 1.2 * x + x * x) * (.6 + b) / (1 + b) * np.exp(-s * .020 / 343)

def tweeter(level, fst):
    x = s / (2 * np.pi * fst); return 10 ** (level / 20) * x * x / (x * x + x / .8 + 1)

# 가정: le 우퍼 코일, bump 4 kHz대 봉우리, re/fst/level 트위터 저항/공진/감도
def run(p=MID, le=.12e-3, bump=0, re=3.7, fst=1500, level=91):
    lw, zw = low(p, le); ht, zt = high(p, re, fst)
    return woofer(bump) * lw, tweeter(level, fst) * ht, par(zw, zt), ht

# 앰프를 거친 음압. 4옴 부하에 2.83 V가 걸리는 음량 기준
def amp(z, ro=AMP):
    return z / (z + ro) * (4 + ro) / 4

if __name__ == "__main__":
    W, T, zc, H = run(); Z = np.abs(zc); null = db(W + T) - db(W - T); solid = db((W + T) * amp(zc, .05))
    W, T = W * amp(zc), T * amp(zc); Y = db(W + T); at = lambda q: np.argmin(abs(f - q))
    rng = np.random.default_rng(3); many = []; zmin = []
    for _ in range(300):
        q = {n: MID[n] * (1 + rng.normal(0, .03)) for n in ORDER}
        a, b, z, _h = run(q, rng.uniform(.1, .35) * 1e-3, rng.uniform(0, 5), rng.uniform(3.3, 4.2), rng.uniform(1100, 2000), rng.uniform(89, 93))
        many.append(db((a + b) * amp(z, rng.uniform(.4, 1.8)))); zmin.append(np.abs(z).min())
    lo, hi = np.quantile(many, [.1, .9], axis=0)
    pos = {}; b = (f > 5000) & (f < 12000); band = (f > 250) & (f < 10000)
    for n, (r2, r3) in SWITCH.items():
        w, t, z, _ = run({**P, "R2": r2, "R3": r3}); t = t * amp(z); y = db(w * amp(z) + t)
        pos[n] = dict(sum=y.tolist(), treble=round(float(np.mean(db(t)[b] - db(T)[b])), 1), zmin=round(float(np.abs(z).min()), 2), range=[round(float(y[band].min()), 1), round(float(y[band].max()), 1)])
    x = (f > 1800) & (f < 4500)
    out = dict(parts=P, f=f.tolist(), woofer=db(W).tolist(), tweeter=db(T).tolist(), sum=Y.tolist(), lo=lo.tolist(), hi=hi.tolist(), z=Z.tolist(), pos=pos,
               zmin=[round(float(Z.min()), 2), round(float(min(zmin)), 2)], cross=round(float(f[x][np.argmin(abs(db(W) - db(T))[x])])),
               null=round(float(null[x].max())), solid=solid.tolist(), tweeter_at_1k=round(float(db(H)[at(1000)])))
    json.dump(out, open(os.path.join(HERE, "result.json"), "w"))
    print({n: out[n] for n in ("zmin", "cross", "null", "tweeter_at_1k")})
    print({n: {a: b for a, b in v.items() if a != "sum"} for n, v in pos.items()})
    print("250-10k: tube %.1f..%.1f dB, solid state %.1f..%.1f, band %.1f..%.1f" % (Y[band].min(), Y[band].max(), solid[band].min(), solid[band].max(), lo[band].min(), hi[band].max()))
    print("Z max %.1f" % Z.max())
