"""app.py の解析ロジック部分（読み込み・Data Check）の単体テスト。

app.py のうち「解析ロジック」の区間だけを取り出して実行するため、Streamlit は不要。
    python tests/make_test_data.py && python tests/test_qc.py
"""
import hashlib
import io
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
SRC = open(os.path.join(HERE, "..", "app.py"), encoding="utf-8").read()
A = SRC.index("# ===== 解析ロジック（UI非依存")
B = SRC.index("# ===== 解析ロジックここまで =====")
NS = {"io": io, "hashlib": hashlib, "np": np, "pd": pd}
exec(SRC[A:B], NS)
parse, evaluate, worst = NS["parse_xps_csv_core"], NS["evaluate_file"], NS["worst_status"]

results = []


def check(name, cond, info=""):
    results.append((name, bool(cond), info))


def load(name):
    with open(os.path.join(DATA, name), "rb") as f:
        return parse(f.read())


def status_of(items, item):
    return next((it["status"] for it in items if it["item"] == item), None)


# --- 正常データ ---
d = load("TEST_normal_A.csv"); it = evaluate(d)
check("正常: 総合 PASS", worst([x["status"] for x in it]) == "PASS", it)
check("正常: 列の割り当て", d["meta"]["assign"]["spectrum"] == "Spectrum"
      and d["meta"]["assign"]["background"] == "Background"
      and d["meta"]["assign"]["components"] == ["[1/1]", "[2/1]"]
      and d["meta"]["assign"]["composite"] == "Composite sp")
raw = pd.read_csv(os.path.join(DATA, "TEST_normal_A.csv"))
check("正常: 値が元 CSV と一致（変更なし）", np.array_equal(d["spectrum"], raw["Spectrum"].to_numpy(float))
      and np.array_equal(d["energy"], raw["Binding Energy"].to_numpy(float)))

# --- ノイズ（判定対象外であることの確認） ---
it = evaluate(load("TEST_noisy.csv"))
check("ノイズ: 閾値を置かないので PASS のまま", worst([x["status"] for x in it]) == "PASS")

# --- 理論値既知 ---
d = load("TEST_known.csv")
check("理論値: 最大 1200・最小 200", abs(np.nanmax(d["spectrum"]) - 1200) < 1e-9 and abs(np.nanmin(d["spectrum"]) - 200) < 1e-6)

# --- ヘッダーなし ---
d = load("TEST_headerless.csv"); it = evaluate(d)
check("ヘッダーなし: 全 241 点を読む", d["meta"]["n_rows"] == 241 and len(d["energy"]) == 241, d["meta"]["n_rows"])
check("ヘッダーなし: 1点目が 292.0 eV", d["energy"][0] == 292.0)
check("ヘッダーなし: 読み込み CAUTION", status_of(it, "読み込み") == "CAUTION")

# --- 欠損 ---
d = load("TEST_missing.csv"); it = evaluate(d)
st_nan = status_of(it, "欠損・数値でないセル")
det = next(x["detail"] for x in it if x["item"] == "欠損・数値でないセル")
check("欠損: WARNING", st_nan == "WARNING", det)
check("欠損: 行番号 50, 51 を示す", "50" in det and "51" in det, det)
check("欠損: 末尾の空行は先頭・末尾として区別", "先頭・末尾" in det, det)
check("欠損: 補間していない（NaN のまま）", np.isnan(d["spectrum"][49]) and np.isnan(d["spectrum"][50]))

# --- 異常値（スパイク）：検出しない方針 ---
d = load("TEST_spike.csv")
check("スパイク: 値を除去・変更しない", d["spectrum"][120] == 1e7)

# --- 点数不足 ---
it = evaluate(load("TEST_one_point.csv"))
check("1点: 有効点数 FAIL", status_of(it, "有効点数") == "FAIL")

# --- 実験値の列名がない ---
d = load("TEST_no_spectrum.csv"); it = evaluate(d)
check("実験値列なし: Background を実験値にしない", d["spectrum"] is None and d["background"] is not None)
check("実験値列なし: 列の割り当て WARNING", status_of(it, "列の割り当て") == "WARNING")

# --- 全点が負 ---
d = load("TEST_negative.csv"); it = evaluate(d)
check("負の強度: 読み込めて PASS", worst([x["status"] for x in it]) == "PASS" and np.all(d["spectrum"] < 0))

# --- タブ区切り ---
it = evaluate(load("TEST_tab.csv"))
check("タブ区切り: 読み込み FAIL と理由", status_of(it, "読み込み") == "FAIL" and "区切り" in it[0]["detail"])

# --- 運動エネルギー・重複・反転 ---
it = evaluate(load("TEST_kinetic_dup.csv"))
det = next(x["detail"] for x in it if x["item"] == "エネルギー軸")
check("KE・重複・反転: WARNING", status_of(it, "エネルギー軸") == "WARNING", det)
check("KE・重複・反転: 3 つとも指摘", all(k in det for k in ("運動エネルギー", "重複", "向き")), det)

# --- 合計曲線・Residual ---
d = load("TEST_peaksum.csv"); it = evaluate(d)
check("Peak Sum: WARNING", status_of(it, "列の割り当て") == "WARNING")
check("Residual: 使用しない列", "Residual" in d["meta"]["unused"])

# --- 一定値 ---
it = evaluate(load("TEST_flat.csv"))
check("一定値: 読み込み PASS（正規化は画面側で係数 1）", worst([x["status"] for x in it]) == "PASS")

# --- 空ファイル ---
d = load("TEST_empty.csv"); it = evaluate(d)
check("空ファイル: 例外を出さず FAIL", d["meta"]["error"] is not None and status_of(it, "読み込み") == "FAIL")

# --- 表示範囲 ---
it = evaluate(load("TEST_normal_A.csv"), 300.0, 310.0)
check("範囲外: 表示範囲内の点数 WARNING", status_of(it, "表示範囲内の点数") == "WARNING")

# --- 先頭にメタデータ行（サーベイ形式） ---
d = load("TEST_survey_meta.csv"); it = evaluate(d)
check("メタデータ行: 4 行を読み飛ばす", len(d["meta"]["skipped_lines"]) == 4, d["meta"]["skipped_lines"])
check("メタデータ行: 1点目が 1200 eV・全 1513 点", d["energy"][0] == 1200.0 and np.isfinite(d["energy"]).sum() == 1513,
      (d["energy"][:2], np.isfinite(d["energy"]).sum()))
check("メタデータ行: 読み込み CAUTION、総合は FAIL でない", status_of(it, "読み込み") == "CAUTION"
      and worst([x["status"] for x in it]) in ("PASS", "CAUTION"), [(x["item"], x["status"]) for x in it])

# --- 判定の集約 ---
check("集約: FAIL は他の PASS で相殺されない", worst(["PASS", "PASS", "FAIL"]) == "FAIL")
check("集約: 項目なしは PASS にしない", worst([]) == "NOT EVALUATED")

ok = sum(r[1] for r in results)
for name, passed, info in results:
    print(("OK  " if passed else "NG  ") + name + ("" if passed else f"  -> {info}"))
print(f"\n{ok}/{len(results)} passed")
sys.exit(0 if ok == len(results) else 1)
