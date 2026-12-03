"""テスト用の人工データを tests/data/ に作る（実測データではない。ファイル名は TEST_ で始める）。

python tests/make_test_data.py
"""
import os
import numpy as np
import pandas as pd

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
os.makedirs(OUT, exist_ok=True)
rng = np.random.default_rng(0)
E = np.round(np.linspace(292.0, 280.0, 241), 4)  # 0.05 eV 刻み、降順（XPS ソフトの典型）


def gauss(c, w, a):
    return a * np.exp(-((E - c) / w) ** 2)


def detailed(name, amp, noise=0.0, bg0=1200.0):
    bg = bg0 + 30 * (E - 280)
    p1, p2 = gauss(284.8, 0.7, amp), gauss(282.0, 0.5, amp / 3)
    spec = bg + p1 + p2 + (rng.normal(0, noise, E.size) if noise else 0)
    df = pd.DataFrame({"Binding Energy": E, "Spectrum": spec, "Composite sp": bg + p1 + p2,
                       "Background": bg, "[1/1]": bg + p1, "[2/1]": bg + p2})
    df.to_csv(os.path.join(OUT, name), index=False)
    return df


def write(name, text):
    with open(os.path.join(OUT, name), "w", encoding="utf-8", newline="") as f:
        f.write(text)


# 正常
detailed("TEST_normal_A.csv", 4000)
detailed("TEST_normal_B.csv", 9000)
# ノイズが多い（SN 比が低い）
detailed("TEST_noisy.csv", 600, noise=150)
# 理論値が既知：ピーク高さ 1000、BG 一定 200（正規化後の最大 1・最小 0 を照合）
known = pd.DataFrame({"Binding Energy": E, "Spectrum": 200 + gauss(285.0, 0.8, 1000)})
known.to_csv(os.path.join(OUT, "TEST_known.csv"), index=False)
# ヘッダーなし 2 列
write("TEST_headerless.csv", "".join(f"{e},{v:.1f}\n" for e, v in zip(E, 200 + gauss(285, 0.8, 1000))))
# 途中に欠損・文字・末尾空行
df = detailed("TEST_missing.csv", 4000)
lines = open(os.path.join(OUT, "TEST_missing.csv"), encoding="utf-8").read().splitlines()
lines[50] = lines[50].split(",")[0] + ",abc," + ",".join(lines[50].split(",")[2:])
lines[51] = lines[51].split(",")[0] + ",," + ",".join(lines[51].split(",")[2:])
write("TEST_missing.csv", "\n".join(lines) + "\n,,,,,\n,,,,,\n")
# 異常値（1 点だけ極端に大きい）：検出対象ではない（閾値を置かない方針）ことの確認用
spk = known.copy(); spk.loc[120, "Spectrum"] = 1e7
spk.to_csv(os.path.join(OUT, "TEST_spike.csv"), index=False)
# 点数不足
write("TEST_one_point.csv", "Binding Energy,Spectrum\n285.0,100\n")
# 実験値の列名がない（Background が実験値と誤認されていたケース）
write("TEST_no_spectrum.csv", "Binding Energy,Background,[1/1],Composite sp\n"
      + "".join(f"{e},{1200:.1f},{1200 + g:.1f},{1200 + g:.1f}\n" for e, g in zip(E, gauss(285, 0.8, 1000))))
# 全点が負（差スペクトル）
pd.DataFrame({"Binding Energy": E, "Spectrum": -100 - gauss(284.8, 0.7, 50)}).to_csv(
    os.path.join(OUT, "TEST_negative.csv"), index=False)
# タブ区切り（読めない）
write("TEST_tab.csv", "Binding Energy\tSpectrum\n" + "".join(f"{e}\t{v:.1f}\n" for e, v in zip(E, 200 + gauss(285, 0.8, 1000))))
# 運動エネルギー列・重複・向きの反転
ke = np.round(np.linspace(1201.6, 1213.6, 241), 4); ke[100] = ke[99]
ke2 = ke.copy(); ke2[150:] = ke2[150:][::-1]
pd.DataFrame({"Kinetic Energy": ke2, "Counts": 200 + gauss(285, 0.8, 1000)}).to_csv(
    os.path.join(OUT, "TEST_kinetic_dup.csv"), index=False)
# 合計曲線らしい列と Residual 列
pd.DataFrame({"Binding Energy": E, "Spectrum": 200 + gauss(285, 0.8, 1000), "Background": np.full(E.size, 200.0),
              "Peak 1": 200 + gauss(285, 0.8, 1000), "Peak Sum": 200 + gauss(285, 0.8, 1000),
              "Residual": np.zeros(E.size)}).to_csv(os.path.join(OUT, "TEST_peaksum.csv"), index=False)
# すべて同じ値（正規化でゼロ除算になりうる）
pd.DataFrame({"Binding Energy": E, "Spectrum": np.full(E.size, 500.0)}).to_csv(
    os.path.join(OUT, "TEST_flat.csv"), index=False)
# 空ファイル
write("TEST_empty.csv", "")
print("written to", OUT)
# 先頭にメタデータ行がある広範囲スペクトル（装置ソフト出力のサーベイ形式を模したもの）
E2 = np.round(np.arange(1200, -10, -0.8), 4)
I2 = 2000 + 15 * E2 + 40000 * np.exp(-((E2 - 531.6) / 1.2) ** 2)
write("TEST_survey_meta.csv", "Full\r\n \r\nSur1\r\n1\r\n" + "".join(f"{e:.4f},{v:.4f}\r\n" for e, v in zip(E2, I2)) + "\r\n\r\n")
