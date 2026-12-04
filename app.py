import streamlit as st
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator
from collections import OrderedDict
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import io
import os
import hashlib
import json
import platform
import subprocess
from datetime import datetime, timezone, timedelta
from importlib import metadata as _ilmd

# ===== ページ設定 =====
st.set_page_config(page_title="XPS Maker", page_icon="⚡", layout="wide")

# ===== パスワード認証 =====
def check_password():
    if st.session_state.get("authenticated"):
        return True
    try:
        pwd = st.secrets.get("password", "")
    except Exception:
        pwd = ""
    st.title("⚡ XPS Maker")
    entered = st.text_input("パスワードを入力してください", type="password")
    if st.button("ログイン"):
        if entered == pwd:
            st.session_state["authenticated"] = True
            st.rerun()
        else:
            st.error("パスワードが違います")
    return False

if not check_password():
    st.stop()

st.markdown("""
<style>
html, body, [class*="css"] { font-family: Arial, sans-serif !important; }
</style>
""", unsafe_allow_html=True)

st.title("XPS Maker")
st.caption("複数スペクトル重ね合わせ・バックグラウンド・ピーク成分・論文用TIFF出力")

# ===== 24色パレット（6系統 × 4色） =====
PALETTE_24 = OrderedDict([
    ("赤・ピンク系", [
        ("#b71c1c", "Dark Red"),    ("#e53935", "Bright Red"),
        ("#ef9a9a", "Light Red"),   ("#f06292", "Pink"),
    ]),
    ("橙・黄系", [
        ("#e64a19", "Dark Orange"), ("#ff7043", "Orange"),
        ("#ffa726", "Amber"),       ("#ffca28", "Yellow"),
    ]),
    ("緑系", [
        ("#2e7d32", "Dark Green"),  ("#43a047", "Green"),
        ("#00897b", "Teal"),        ("#26c6da", "Cyan"),
    ]),
    ("青系", [
        ("#1565c0", "Dark Blue"),   ("#1976d2", "Blue"),
        ("#1e88e5", "Medium Blue"), ("#42a5f5", "Sky Blue"),
    ]),
    ("紫系", [
        ("#6a1b9a", "Dark Purple"), ("#8e24aa", "Purple"),
        ("#ba68c8", "Violet"),      ("#ce93d8", "Lavender"),
    ]),
    ("茶・グレー系", [
        ("#5d4037", "Brown"),       ("#8d6e63", "Medium Brown"),
        ("#616161", "Dark Gray"),   ("#000000", "Black"),
    ]),
])
ALL_COLORS = [h for fam in PALETTE_24.values() for h, _ in fam]

COMPONENT_COLORS = [
    "#e53935", "#1e88e5", "#43a047", "#ffa726",
    "#8e24aa", "#00897b", "#f06292", "#5d4037",
]

# ===== ラベル入力（書式ボタン付き） =====
def label_input(key: str, default: str = "") -> str:
    val_key = f"_val_{key}"
    ver_key = f"_ver_{key}"
    if val_key not in st.session_state:
        st.session_state[val_key] = default
    if ver_key not in st.session_state:
        st.session_state[ver_key] = 0
    inp_key = f"_inp_{key}_v{st.session_state[ver_key]}"
    inp = st.text_input("ラベル", value=st.session_state[val_key], key=inp_key)
    st.session_state[val_key] = inp
    c1, c2, c3 = st.columns(3)

    def _add_italic(vk=val_key, vr=ver_key):
        st.session_state[vk] = st.session_state[vk] + r"$\it{TEXT}$"
        st.session_state[vr] += 1

    def _add_sub(vk=val_key, vr=ver_key):
        st.session_state[vk] = st.session_state[vk] + r"$_{N}$"
        st.session_state[vr] += 1

    def _add_sup(vk=val_key, vr=ver_key):
        st.session_state[vk] = st.session_state[vk] + r"$^{N}$"
        st.session_state[vr] += 1

    c1.button("＋italic", key=f"_bi_{key}", on_click=_add_italic)
    c2.button("＋下付き", key=f"_bs_{key}", on_click=_add_sub)
    c3.button("＋上付き", key=f"_bp_{key}", on_click=_add_sup)
    return st.session_state[val_key]

# ===== カラーポップアップ =====
def color_picker_popover(key: str, default_hex: str):
    if key not in st.session_state:
        st.session_state[key] = default_hex
    current = st.session_state[key]
    st.markdown(
        f'<div style="background:{current};height:28px;border-radius:5px;'
        f'border:1px solid #ccc;margin-bottom:4px"></div>',
        unsafe_allow_html=True,
    )
    with st.popover("🎨 色を変更"):
        for family, colors in PALETTE_24.items():
            st.caption(family)
            cols = st.columns(len(colors))
            for j, (hex_c, name) in enumerate(colors):
                with cols[j]:
                    selected = (hex_c == current)
                    st.markdown(
                        f'<div style="background:{hex_c};height:24px;border-radius:3px;'
                        f'border:{"3px solid #333" if selected else "1px solid #ccc"};'
                        f'margin-bottom:2px"></div>',
                        unsafe_allow_html=True,
                    )
                    def _cb(k=key, h=hex_c):
                        st.session_state[k] = h
                    st.button("✓" if selected else " ",
                             key=f"{key}_{family}_{j}", help=name,
                             on_click=_cb)
    return st.session_state[key]

# ===== CSV 読み込み =====
# ===== 解析ロジック（UI非依存。tests/ からこの範囲だけを読み込んで検査する） =====
APP_VERSION = "2026.11.27"
STATUS_RANK = {"PASS": 0, "CAUTION": 1, "WARNING": 2, "FAIL": 3}
_SPEC_EXACT = ("spectrum", "intensity", "counts", "cps")

CRIT_READ   = "読めない=FAIL／文字コードの読み飛ばし・先頭行の読み飛ばし・ヘッダーなしと判断=CAUTION"
CRIT_ASSIGN = "列名で特定=PASS／推定で割り当て・合計曲線らしい成分列=WARNING／強度列なし=FAIL"
CRIT_VALID  = "エネルギーと強度がともに数値の点が2点未満=FAIL"
CRIT_NAN    = "途中の行の欠損=WARNING（補間せず線が途切れる）／先頭・末尾の行のみ=CAUTION"
CRIT_AXIS   = "運動エネルギーらしい列名・同じエネルギーの重複・増減の向きの反転=WARNING"
CRIT_RANGE  = "表示範囲内に点がない=WARNING（図に描かれない）"
FIT_NOTE    = ("このアプリはピーク分離を行わず、CSV にはフィットパラメータや計数統計が含まれないため、"
               "フィットの良否（R²、χ² など）は評価しません。")


def _is_number(s) -> bool:
    try:
        float(str(s).strip())
        return True
    except ValueError:
        return False


def parse_xps_csv_core(file_bytes: bytes) -> dict:
    """CSV を読み、列の役割の割り当てと読み込み時の情報（meta）を返す。数値は変更しない。"""
    meta = {
        "sha256": hashlib.sha256(file_bytes).hexdigest(),
        "size_bytes": len(file_bytes),
        "decode_errors": file_bytes.decode("utf-8", errors="replace").count("\ufffd"),
        "headerless": False, "skipped_lines": [], "n_columns": 0, "n_rows": 0, "columns": [],
        "assign": {}, "spectrum_source": None, "unused": [], "error": None,
    }
    result = {"energy": None, "spectrum": None, "composite": None, "background": None,
              "components": [], "component_names": [], "meta": meta}
    content = file_bytes.decode("utf-8", errors="ignore").lstrip("\ufeff")
    # 先頭のメタデータ行（例：装置ソフトが出力する "Full" "Sur1" など）を読み飛ばす。
    # 最初に「カンマ区切りで先頭2つが数値の行」をデータの始まりとし、
    # その直前の行が2列以上の文字列ならヘッダー行として使う。
    lines = content.splitlines()

    def _numeric_row(line):
        f = [x.strip() for x in line.split(",")]
        return len(f) >= 2 and _is_number(f[0]) and _is_number(f[1])

    first = next((k for k, ln in enumerate(lines) if _numeric_row(ln)), None)
    if first is not None and first > 0:
        prev = lines[first - 1]
        has_header = len(prev.split(",")) >= 2 and not _numeric_row(prev)
        start = first - 1 if has_header else first
        if start > 0:
            meta["skipped_lines"] = [ln.strip() for ln in lines[:start]]
            content = "\n".join(lines[start:])
    try:
        df = pd.read_csv(io.StringIO(content))
        # 1行目がすべて数値ならヘッダーなしの CSV とみなし、1行目もデータとして読み直す
        if df.shape[1] >= 2 and all(_is_number(c) for c in df.columns):
            df = pd.read_csv(io.StringIO(content), header=None)
            df.columns = [f"列{k + 1}" for k in range(df.shape[1])]
            meta["headerless"] = True
    except Exception as e:
        meta["error"] = f"{type(e).__name__}: {e}"
        return result

    cols = [str(c) for c in df.columns]
    df.columns = cols
    meta.update(columns=cols, n_columns=len(cols), n_rows=int(len(df)))

    def num(c):
        return pd.to_numeric(df[c], errors="coerce").to_numpy(dtype=float)

    energy_col = next((c for c in cols if "energy" in c.lower() or "binding" in c.lower()), cols[0])
    result["energy"] = num(energy_col)
    spec_col = comp_col = bg_col = None
    comp_cols = []
    for col in cols:
        if col == energy_col:
            continue
        cl = col.lower()
        if "composite" in cl or "envelope" in cl:
            comp_col = col
        elif cl in _SPEC_EXACT:
            spec_col = col
        elif "spectrum" in cl or cl == "intensity":
            if spec_col is None:
                spec_col = col
        elif "background" in cl or "bg" in cl or "backgr" in cl:
            bg_col = col
        elif col.startswith("[") or "component" in cl or "peak" in cl:
            comp_cols.append(col)

    source = "name" if spec_col is not None else None
    if spec_col is None:
        used = {energy_col, comp_col, bg_col, *comp_cols}
        cand = [c for c in cols if c not in used and "resid" not in c.lower()]
        if cand:
            spec_col = cand[0]
            source = "simple2" if len(cols) == 2 else "fallback"
        elif len(cols) == 2:
            # 2列形式で2列目の名前が別の役割に見える場合も、実験値として描く（警告付き）
            spec_col = cols[1] if cols[0] == energy_col else cols[0]
            source = "fallback_role"
            if comp_col == spec_col:
                comp_col = None
            if bg_col == spec_col:
                bg_col = None
            comp_cols = [c for c in comp_cols if c != spec_col]
        else:
            source = "none"

    if spec_col is not None:
        result["spectrum"] = num(spec_col)
    if comp_col is not None:
        result["composite"] = num(comp_col)
    if bg_col is not None:
        result["background"] = num(bg_col)
    result["components"] = [num(c) for c in comp_cols]
    result["component_names"] = list(comp_cols)
    assigned = {energy_col, spec_col, comp_col, bg_col, *comp_cols}
    meta.update(
        assign={"energy": energy_col, "spectrum": spec_col, "composite": comp_col,
                "background": bg_col, "components": list(comp_cols)},
        spectrum_source=source,
        unused=[c for c in cols if c not in assigned],
    )
    return result


def _rows_text(idx, limit=10) -> str:
    idx = [int(k) + 1 for k in idx]
    s = ", ".join(str(k) for k in idx[:limit])
    return s + (f" ほか {len(idx) - limit} 行" if len(idx) > limit else "")


def worst_status(statuses):
    ranked = [s for s in statuses if s in STATUS_RANK]
    if not ranked:
        return "NOT EVALUATED"
    return max(ranked, key=lambda s: STATUS_RANK[s])


def evaluate_file(d: dict, x_lo=None, x_hi=None) -> list:
    """入力データの品質チェック。データは変更せず、判定と根拠だけを返す。
    行番号は「データ行」（ヘッダー行を除き 1 から数える。完全な空行は数えない）。"""
    m = d["meta"]
    items = []

    def add(item, status, value, criterion, detail=""):
        items.append({"item": item, "status": status, "value": value,
                      "criterion": criterion, "detail": detail})

    # 1. 読み込み
    if m["error"]:
        add("読み込み", "FAIL", "読み込めない", CRIT_READ, m["error"])
        return items
    if m["n_columns"] < 2:
        add("読み込み", "FAIL", f"{m['n_columns']} 列", CRIT_READ,
            "列が1つしか読めません。区切り文字がカンマ以外（タブ・セミコロンなど）の可能性があります。")
        return items
    status, notes = "PASS", []
    if m["decode_errors"]:
        status = "CAUTION"
        notes.append(f"UTF-8 として読めない文字 {m['decode_errors']} 個を読み飛ばしました（列名が文字化けしている可能性）")
    if m.get("skipped_lines"):
        status = "CAUTION"
        shown = "／".join(x if x else "（空行）" for x in m["skipped_lines"][:6])
        notes.append(f"先頭の {len(m['skipped_lines'])} 行をデータ以外の行として読み飛ばしました：{shown}")
    if m["headerless"]:
        status = "CAUTION"
        notes.append("1行目が数値のためヘッダーなしと判断し、1行目もデータとして読みました")
    add("読み込み", status, f"{m['n_rows']} 行 × {m['n_columns']} 列", CRIT_READ, "；".join(notes))

    # 2. 列の割り当て
    a, src = m["assign"], m["spectrum_source"]
    notes = []
    if src in ("name", "simple2"):
        status = "PASS"
    elif src in ("fallback", "fallback_role"):
        status = "WARNING"
        notes.append(f"実験値の列を列名から特定できず、列「{a['spectrum']}」を実験値として使用しました")
    elif a["composite"] is not None:
        status = "WARNING"
        notes.append("実験値の列がないため、Composite を基準に描画します")
    else:
        status = "FAIL"
        notes.append("強度の列が見つかりません")
    sums = [c for c in a["components"] if "sum" in c.lower() or "total" in c.lower()]
    if sums:
        status = worst_status([status, "WARNING"])
        notes.append("成分として扱った列「" + "」「".join(sums) + "」は合計曲線の可能性があります")
    if m["unused"]:
        notes.append("使用しない列：" + "、".join(m["unused"]))
    add("列の割り当て", status,
        f"エネルギー={a['energy']}／実験値={a['spectrum'] or 'なし'}", CRIT_ASSIGN, "；".join(notes))
    if status == "FAIL":
        return items

    E = d["energy"]
    R = d["spectrum"] if d["spectrum"] is not None else d["composite"]
    valid = np.isfinite(E) & np.isfinite(R)
    n_valid = int(valid.sum())

    # 3. 有効点数
    add("有効点数", "FAIL" if n_valid < 2 else "PASS", f"{n_valid} / {len(E)} 点", CRIT_VALID,
        "" if n_valid >= 2 else "数値として読める点が足りません（区切り文字・小数点・桁区切りの記号を確認してください）")
    if n_valid < 2:
        return items

    # 4. 欠損・数値でないセル
    bad = np.flatnonzero(~valid)
    first, last = np.flatnonzero(valid)[[0, -1]]
    edge = [k for k in bad if k < first or k > last]
    inner = [k for k in bad if first < k < last]
    other = []
    for name, arr in (("Composite", d["composite"]), ("Background", d["background"]),
                      *zip(d["component_names"], d["components"])):
        if arr is None or arr is R:
            continue
        miss = np.flatnonzero(valid & ~np.isfinite(arr))
        if miss.size:
            other.append(f"列「{name}」の欠損：データ行 {_rows_text(miss)}")
    notes = []
    if inner:
        notes.append(f"途中の欠損：データ行 {_rows_text(inner)}")
    if edge:
        notes.append(f"先頭・末尾の数値でない行（除外）：データ行 {_rows_text(edge)}")
    notes += other
    status = "WARNING" if (inner or other) else ("CAUTION" if edge else "PASS")
    add("欠損・数値でないセル", status, f"{len(bad)} 行", CRIT_NAN, "；".join(notes))

    # 5. エネルギー軸
    idx = np.flatnonzero(valid)
    Ev = E[valid]
    notes, status = [], "PASS"
    en = str(a["energy"]).lower()
    if "kinetic" in en or en.strip() in ("ke", "k.e."):
        status = "WARNING"
        notes.append("運動エネルギーの列の可能性があります（横軸のラベルは Binding Energy のまま）")
    vals, counts = np.unique(Ev, return_counts=True)
    dup = vals[counts > 1]
    if dup.size:
        status = "WARNING"
        rows = idx[np.isin(Ev, dup)]
        notes.append(f"同じエネルギーが {dup.size} 種類重複（例 {dup[0]:g} eV）：データ行 {_rows_text(rows)}")
    s = np.sign(np.diff(Ev))
    nz = np.flatnonzero(s != 0)
    if nz.size and np.unique(s[nz]).size > 1:
        status = "WARNING"
        flips = [int(idx[nz[k] + 1]) for k in range(1, nz.size) if s[nz[k]] != s[nz[k - 1]]]
        notes.append(f"エネルギーの増減の向きが途中で変わります：データ行 {_rows_text(flips)}")
    add("エネルギー軸", status, f"{Ev.min():g}–{Ev.max():g} eV", CRIT_AXIS, "；".join(notes))

    # 6. 表示範囲
    if x_lo is not None and x_hi is not None:
        n_in = int(np.sum((Ev >= x_lo) & (Ev <= x_hi)))
        add("表示範囲内の点数", "PASS" if n_in > 0 else "WARNING", f"{n_in} 点（{x_lo:g}–{x_hi:g} eV）",
            CRIT_RANGE, "" if n_in > 0 else "このファイルは図に描かれません")
    else:
        add("表示範囲内の点数", "PASS", f"{n_valid} 点（範囲は自動）", CRIT_RANGE)
    return items
# ===== 解析ロジックここまで =====


_parse_xps_csv = st.cache_data(show_spinner=False)(parse_xps_csv_core)


def _keep_widget_value(value_key: str, widget_key: str) -> None:
    """入力欄の値を保存用のキーに写す。ファイル削除などで入力欄がもう無い場合は何もしない。"""
    try:
        v = st.session_state.get(widget_key)
    except Exception:
        return
    if v is None:
        return
    try:
        st.session_state[value_key] = float(v)
    except (TypeError, ValueError):
        pass


@st.cache_resource(show_spinner=False)
def _git_commit() -> str:
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, timeout=5,
                             cwd=os.path.dirname(os.path.abspath(__file__)))
        return out.stdout.strip() or "unknown"
    except Exception:
        return "unknown"


@st.cache_resource(show_spinner=False)
def _lib_versions() -> dict:
    vers = {}
    for pkg in ("streamlit", "numpy", "pandas", "matplotlib", "plotly"):
        try:
            vers[pkg] = _ilmd.version(pkg)
        except Exception:
            vers[pkg] = "unknown"
    return vers


def read_xps_csv(file_bytes: bytes):
    try:
        return _parse_xps_csv(file_bytes)
    except Exception as e:
        st.warning(f"CSV 読み込みエラー: {e}")
        return None

# ===== サイドバー =====
st.sidebar.header("📂 XPS データ (CSV)")
xps_files = st.sidebar.file_uploader(
    "CSVファイルをアップロード",
    type=["csv"], accept_multiple_files=True,
)

# ファイルを1回だけ読み、ファイルごとのID（ファイル名＋内容のハッシュ）を作る。
# ラベル・色・順番・オフセットなどの設定はこのIDに紐づける（ファイルの削除・追加で取り違えないため）
_parsed, _fids = [], []
_comp_counts = {}
_max_intensities = {}
_min_intensities = {}
if xps_files:
    _all_e = []
    _seen = {}
    for _idx, _f in enumerate(xps_files):
        _d = _parse_xps_csv(_f.getvalue())
        _base = f"{_f.name}|{_d['meta']['sha256'][:12]}"
        _seen[_base] = _seen.get(_base, 0) + 1
        _fids.append(_base if _seen[_base] == 1 else f"{_base}#{_seen[_base]}")
        _parsed.append(_d)
        _comp_counts[_idx] = len(_d["components"])
        if _d["energy"] is not None:
            _all_e.append(_d["energy"])
        _ref0 = _d["spectrum"] if _d["spectrum"] is not None else _d["composite"]
        if _ref0 is not None and np.any(np.isfinite(_ref0)):
            _max_intensities[_idx] = float(np.nanmax(_ref0))
            _min_intensities[_idx] = float(np.nanmin(_ref0))
    _all_e = np.concatenate(_all_e) if _all_e else np.array([])
    _all_e = _all_e[np.isfinite(_all_e)]
    if _all_e.size:
        st.session_state["auto_xlim"] = (float(_all_e.min()), float(_all_e.max()))

    # ファイルセットが変わった時だけ自動オフセットを計算してリセット
    _files_id = tuple(_fids)
    if st.session_state.get("_loaded_files_id") != _files_id:
        # 各スペクトルが重ならないよう自動オフセットを計算
        _ranges = [_max_intensities.get(i, 1000.0) - _min_intensities.get(i, 0.0)
                   for i in range(len(xps_files))]
        _gap = max(float(np.mean(_ranges)) * 0.1, 10.0) if _ranges else 100.0
        _auto = {}
        _top = 0.0
        for _idx in range(len(xps_files)):
            _mn = _min_intensities.get(_idx, 0.0)
            _mx = _max_intensities.get(_idx, 1000.0)
            _auto[_idx] = max(0.0, _top - _mn + _gap) if _idx > 0 else 0.0
            _top = _auto[_idx] + _mx
        st.session_state["_auto_offsets"] = {_fids[k]: float(v) for k, v in _auto.items()}
        # オフセットは正規化あり／なしで単位が違うため別々に保持する
        #   _offv_raw_<ID> : 強度そのまま（自動で重ならない位置に配置）
        #   _offv_norm_<ID>: 正規化時の微調整（0 = 等間隔）
        for _idx, _fid in enumerate(_fids):
            st.session_state[f"_offv_raw_{_fid}"]  = float(_auto[_idx])
            st.session_state[f"_offv_norm_{_fid}"] = 0.0
        st.session_state["_loaded_files_id"] = _files_id

_auto_lo, _auto_hi = st.session_state.get("auto_xlim", (0.0, 1200.0))

# 強度そのまま表示するときの Y 位置スライダーの範囲（データの大きさに合わせる）
_raw_total = float(sum(v for v in _max_intensities.values() if np.isfinite(v))) if _max_intensities else 0.0
_raw_off_hi = max(500000.0, float(np.ceil(2.0 * _raw_total / 1e5) * 1e5))
_raw_off_lo = -_raw_off_hi / 5.0

st.sidebar.header("⚙️ グラフ設定")
reverse_x     = st.sidebar.checkbox("X軸を反転（Binding Energy）", value=True)
show_spectrum   = st.sidebar.checkbox("スペクトル（実験値）を表示", value=True)
show_composite  = st.sidebar.checkbox("コンポジットスペクトルを表示", value=True)
show_background = st.sidebar.checkbox("バックグラウンドを表示", value=True)
show_components = st.sidebar.checkbox("ピーク成分を表示", value=True)
fill_components = st.sidebar.checkbox("ピーク成分を塗りつぶす", value=True) if show_components else False
normalize     = st.sidebar.checkbox(
    "強度を正規化（最小=0・最大=1）", value=False,
    help="各スペクトルを表示範囲内の最小値=0・最大値=1 にそろえ、等間隔で積み上げます。"
         "係数は表示範囲で決まるため、範囲を変えると変わります（「適用中の処理」に表示）。")
show_legend   = st.sidebar.checkbox("凡例を表示", value=True)
global_offset = st.sidebar.slider(
    "オフセット間隔（倍率）", 0.0, 3.0, 1.0, step=0.05,
    help="1.0 で、最も高いピークの頂点が 1 つ上のスペクトルの下端にちょうど接します。") if normalize else None

x_range_auto = st.sidebar.checkbox("X軸範囲を自動設定", value=True)
if not x_range_auto:
    x_min_xps = st.sidebar.number_input("X軸 最小 (eV)", value=_auto_lo)
    x_max_xps = st.sidebar.number_input("X軸 最大 (eV)", value=_auto_hi)
else:
    x_min_xps = None
    x_max_xps = None

st.sidebar.subheader("目盛り設定")
major_tick = st.sidebar.number_input("主目盛り間隔 (eV)", min_value=1.0, max_value=200.0, value=5.0, step=1.0)
show_minor = st.sidebar.checkbox("副目盛りを表示", value=True)
minor_tick = st.sidebar.number_input("副目盛り間隔 (eV)", min_value=0.5, max_value=50.0, value=1.0, step=0.5) if show_minor else None

st.sidebar.subheader("サンプルラベル（グラフ内）")
show_side_labels = st.sidebar.checkbox("グラフ内にラベルを表示", value=False)
if show_side_labels:
    label_side     = st.sidebar.radio("ラベル位置", ["左", "右"], horizontal=True)
    label_fontsize = st.sidebar.slider("ラベル文字サイズ", 5, 24, 11)
    label_offset_x = st.sidebar.slider("横オフセット (eV)", -5.0, 5.0, 0.5, step=0.1)
    label_offset_y = st.sidebar.slider("縦オフセット（パターン高さ比）", -0.3, 1.0, 0.15, step=0.01)
else:
    label_side, label_fontsize, label_offset_x, label_offset_y = "右", 11, 0.5, 0.15

st.sidebar.subheader("バックグラウンド・成分の表示")
bg_color  = st.sidebar.color_picker("バックグラウンドの色", value="#808080")
bg_alpha  = st.sidebar.slider("バックグラウンド透明度", 0.1, 1.0, 0.5, step=0.05)
comp_alpha = st.sidebar.slider("ピーク成分透明度", 0.1, 1.0, 0.6, step=0.05) if show_components else 0.6
show_comp_labels = st.sidebar.checkbox("成分名をピーク上に表示", value=False) if show_components else False
comp_label_fontsize = st.sidebar.slider("成分ラベルサイズ", 5, 16, 9) if show_comp_labels else 9

st.sidebar.header("📐 図サイズ・出力")
fig_width  = st.sidebar.slider("図の幅 (inch)", 4.0, 20.0, 8.0, step=0.5)
fig_height = st.sidebar.slider("図の高さ (inch)", 3.0, 20.0, 6.0, step=0.5)
dpi_export = st.sidebar.selectbox("出力 DPI", [300, 600], index=0)
font_size  = st.sidebar.slider("フォントサイズ", 8, 20, 14)
line_width = st.sidebar.slider("線の太さ（スペクトル）", 0.5, 4.0, 1.5, step=0.1)
comp_line_width = st.sidebar.slider("線の太さ（成分・バックグラウンド）", 0.2, 3.0, 0.8, step=0.1)
bg_line_width = comp_line_width * 1.25

# ===== メインエリア =====
if xps_files:
    show_panel = st.toggle("⚙️ パターン設定パネルを表示", value=True)
    if show_panel:
        col_graph, col_settings = st.columns([7, 3])
    else:
        col_graph = st.container()
        col_settings = None

    orders, visibles, labels, colors_sel = [], [], [], []
    sort_idx = []

    if show_panel and col_settings is not None:
        with col_settings:
            with st.container(height=700):
                st.markdown("#### XPS スペクトル")
                for i, f in enumerate(xps_files):
                    fid = _fids[i]
                    default_name = os.path.splitext(f.name)[0]
                    default_hex  = "#000000"
                    with st.expander(f"**{i+1}. {default_name}**", expanded=True):
                        order   = st.number_input("表示順", value=i+1, min_value=1, max_value=50, key=f"ord_{fid}")
                        visible = st.checkbox("表示する", value=True, key=f"vis_{fid}")
                        label   = label_input(key=f"lbl_{fid}", default=default_name)
                        chosen_color = color_picker_popover(f"xps_color_{fid}", default_hex)

                        # 個別オフセット（値は _offv_* に保持し、ウィジェットは毎回そこから復元する）
                        if normalize:
                            vkey, wkey = f"_offv_norm_{fid}", f"w_off_norm_{fid}"
                            def _keep_norm(vk=vkey, wk=wkey):
                                _keep_widget_value(vk, wk)
                            st.session_state[wkey] = float(min(15.0, max(-5.0, st.session_state.get(vkey, 0.0))))
                            st.slider("オフセット調整", min_value=-5.0, max_value=15.0,
                                      step=0.05, key=wkey, on_change=_keep_norm)
                        else:
                            vkey = f"_offv_raw_{fid}"
                            skey, nkey = f"w_off_raw_{fid}", f"w_offnum_raw_{fid}"
                            def _keep_raw(vk=vkey, wk=skey):
                                _keep_widget_value(vk, wk)
                            def _keep_raw_num(vk=vkey, wk=nkey):
                                _keep_widget_value(vk, wk)
                            _cur = float(st.session_state.get(vkey, 0.0))
                            st.session_state[skey] = float(min(_raw_off_hi, max(_raw_off_lo, _cur)))
                            st.session_state[nkey] = _cur
                            col_sl, col_ni = st.columns([3, 2])
                            with col_sl:
                                st.slider("Y位置（絶対値）", min_value=_raw_off_lo, max_value=_raw_off_hi,
                                          step=100.0, key=skey, on_change=_keep_raw)
                            with col_ni:
                                st.number_input("数値入力", step=100.0, key=nkey, on_change=_keep_raw_num)

                        # 成分の色設定
                        n_comps = _comp_counts.get(i, 0)
                        if n_comps > 0 and show_components:
                            st.markdown("**ピーク成分の色**")
                            st.caption("同じグループ番号の成分は同色になります（ダブレット対応）")
                            groups = []
                            _period = max(1, n_comps // 2)
                            for j in range(n_comps):
                                gkey = f"comp_group_{fid}_{j}"
                                if gkey not in st.session_state:
                                    st.session_state[gkey] = (j % _period) + 1
                                g = st.number_input(
                                    f"成分 {j+1} グループ",
                                    min_value=1, max_value=20,
                                    key=gkey,
                                )
                                groups.append(g)
                            unique_groups = sorted(set(groups))
                            st.markdown("**グループの色**")
                            for g in unique_groups:
                                gcolor_key = f"group_color_{fid}_{g}"
                                g_idx = unique_groups.index(g)
                                default_comp_color = COMPONENT_COLORS[g_idx % len(COMPONENT_COLORS)]
                                st.caption(f"グループ {g}")
                                color_picker_popover(gcolor_key, default_comp_color)

                    orders.append(order)
                    visibles.append(visible)
                    labels.append(label)
                    colors_sel.append(chosen_color)

                sort_idx = sorted(range(len(xps_files)), key=lambda i: orders[i])
    else:
        for i, f in enumerate(xps_files):
            orders.append(i + 1)
            visibles.append(st.session_state.get(f"vis_{_fids[i]}", True))
            labels.append(st.session_state.get(f"_val_lbl_{_fids[i]}", os.path.splitext(f.name)[0]))
            colors_sel.append(st.session_state.get(f"xps_color_{_fids[i]}", "#000000"))
        sort_idx = list(range(len(xps_files)))

    # 現在のオフセット値（正規化あり／なしで別の値を使う）
    _off_prefix = "_offv_norm_" if normalize else "_offv_raw_"
    extra_offsets = [float(st.session_state.get(f"{_off_prefix}{_fids[i]}", 0.0)) for i in range(len(xps_files))]

    # ===== データ（事前に読み込んだもの） =====
    def load_data(i):
        return _parsed[i]

    def _drawable(d):
        return d is not None and d["energy"] is not None and \
            (d["spectrum"] is not None or d.get("composite") is not None)

    # ===== X軸範囲の決定 =====
    def get_xlim():
        if x_min_xps is not None:
            return x_min_xps, x_max_xps
        all_e = [load_data(i)["energy"] for i in sort_idx if visibles[i] and _drawable(load_data(i))]
        all_e = np.concatenate(all_e) if all_e else np.array([])
        all_e = all_e[np.isfinite(all_e)]
        if not all_e.size:
            return 0.0, 1200.0
        return float(all_e.min()), float(all_e.max())

    xlim_lo, xlim_hi = get_xlim()

    # 表示範囲に対して目盛りが多すぎる（ラベルが重なる）場合は、間隔を自動で広げる
    def _nice_step(span, max_ticks):
        k = 0
        while True:
            for m in (1, 2, 5):
                step = m * 10 ** k
                if span / step <= max_ticks:
                    return float(step)
            k += 1

    _span = abs(xlim_hi - xlim_lo)
    major_eff, minor_eff, tick_note = major_tick, minor_tick, ""
    if _span > 0 and _span / major_tick > 25:
        major_eff = max(major_tick, _nice_step(_span, 12))
        tick_note = f"主目盛り {major_tick:g} → {major_eff:g} eV"
    if show_minor and minor_tick and _span > 0 and _span / minor_tick > 150:
        minor_eff = max(minor_tick, major_eff / 5)
        tick_note += ("、" if tick_note else "") + f"副目盛り {minor_tick:g} → {minor_eff:g} eV"
    if tick_note:
        st.sidebar.caption(f"⚠️ 表示範囲（{_span:g} eV）に対して目盛りが細かすぎるため、自動で広げています：{tick_note}")

    # ===== 成分色取得ヘルパー =====
    def get_comp_color(file_idx, comp_idx):
        g         = st.session_state.get(f"comp_group_{_fids[file_idx]}_{comp_idx}", comp_idx + 1)
        gcolor_key = f"group_color_{_fids[file_idx]}_{g}"
        return st.session_state.get(gcolor_key, COMPONENT_COLORS[(g - 1) % len(COMPONENT_COLORS)])

    # ===== 描画の準備（範囲の切り出し・正規化・縦位置）：プレビューと出力で共通 =====
    def prepare_curve(i, cumulative_y):
        """元データは変更せず、描画用のコピーを返す。描けない場合は None。"""
        d = load_data(i)
        if not _drawable(d):
            return None, cumulative_y
        energy   = d["energy"]
        spectrum = d["spectrum"].copy() if d["spectrum"] is not None else None
        comp_sp  = d["composite"].copy() if d.get("composite") is not None else None
        n_total  = int(len(energy))
        if x_min_xps is not None:
            mask = (energy >= x_min_xps) & (energy <= x_max_xps)
            energy   = energy[mask]
            if spectrum is not None:
                spectrum = spectrum[mask]
            if comp_sp is not None:
                comp_sp  = comp_sp[mask]
            bkg   = d["background"][mask] if d["background"] is not None else None
            comps = [c[mask] for c in d["components"]]
        else:
            bkg   = d["background"]
            comps = d["components"]

        ref = spectrum if spectrum is not None else comp_sp
        if ref is None or not np.any(np.isfinite(ref)):
            return None, cumulative_y

        extra_off = extra_offsets[i]
        ref_lo, ref_hi = float(np.nanmin(ref)), float(np.nanmax(ref))
        norm = None
        if normalize:
            # 表示範囲内の最小=0・最大=1 にそろえる（バックグラウンドの高さで隙間ができないように）
            scale    = (ref_hi - ref_lo) if ref_hi > ref_lo else 1.0
            if spectrum is not None:
                spectrum = (spectrum - ref_lo) / scale
            if comp_sp is not None:
                comp_sp  = (comp_sp - ref_lo) / scale
            bkg      = (bkg - ref_lo) / scale if bkg is not None else None
            comps    = [(c - ref_lo) / scale for c in comps]
            norm     = {"lo": ref_lo, "hi": ref_hi, "scale": scale,
                        "stack_position": cumulative_y, "adjust": extra_off}
            y_base   = cumulative_y + extra_off
            cumulative_y += (global_offset if global_offset is not None else 1.0)
            label_y  = y_base + label_offset_y
        else:
            y_base = extra_off
            label_y  = y_base + ref_lo + label_offset_y * (ref_hi - ref_lo)

        return {
            "energy": energy, "spectrum": spectrum, "comp_sp": comp_sp, "bkg": bkg,
            "comps": comps, "cnames": d["component_names"], "y_base": y_base, "label_y": label_y,
            "norm": norm, "n_total": n_total,
            "n_in_range": int(np.sum(np.isfinite(energy) & np.isfinite(ref))),
            "ref_name": "実験値" if d["spectrum"] is not None else "Composite",
        }, cumulative_y

    # ===== matplotlib 図（TIFF/PNG 出力用）=====
    def build_figure():
        plt.rcParams.update({
            "font.family":      "sans-serif",
            "font.sans-serif":  ["Arial", "Liberation Sans", "DejaVu Sans"],
            "font.size":        font_size,
            "mathtext.fontset": "custom",
            "mathtext.it":      "DejaVu Sans:italic",
            "mathtext.rm":      "DejaVu Sans",
        })
        fig, ax = plt.subplots(figsize=(fig_width, fig_height))

        cumulative_y = 0.0
        side_labels  = []
        n_drawn      = 0

        for i in sort_idx:
            if not visibles[i]:
                continue
            c, cumulative_y = prepare_curve(i, cumulative_y)
            if c is None:
                continue
            n_drawn += 1
            energy, spectrum, comp_sp, bkg = c["energy"], c["spectrum"], c["comp_sp"], c["bkg"]
            comps, cnames, y_base, label_y = c["comps"], c["cnames"], c["y_base"], c["label_y"]

            side_labels.append((label_y, colors_sel[i], labels[i]))

            if show_spectrum and spectrum is not None:
                ax.plot(energy, spectrum + y_base, color=colors_sel[i], linewidth=line_width,
                        label=labels[i], zorder=3)

            if show_composite and comp_sp is not None:
                ax.plot(energy, comp_sp + y_base, color="#000000", linewidth=line_width,
                        label=None, zorder=4)

            if show_background and bkg is not None:
                ax.plot(energy, bkg + y_base, color=bg_color,
                        linestyle="--", linewidth=bg_line_width, alpha=bg_alpha, zorder=2)

            if show_components and comps:
                for j, comp in enumerate(comps):
                    cc = get_comp_color(i, j)
                    y_comp = comp + y_base
                    # 塗りの下端はプレビューと同じくバックグラウンド線（BG の表示/非表示によらない）
                    base_line = (bkg + y_base) if bkg is not None else np.full_like(comp, y_base)
                    if fill_components:
                        ax.fill_between(energy, base_line, y_comp,
                                        color=cc, alpha=comp_alpha, zorder=1)
                    ax.plot(energy, y_comp, color=cc, linewidth=comp_line_width, alpha=0.8, zorder=2)
                    if show_comp_labels:
                        cname = cnames[j] if j < len(cnames) else f"Comp {j+1}"
                        pk = int(np.argmax(comp))
                        ax.text(energy[pk], float(y_comp[pk]), cname,
                                color=cc, fontsize=comp_label_fontsize,
                                ha="center", va="bottom", zorder=5,
                                bbox=dict(fc="white", ec="none", alpha=0.7, pad=1))

        # サンプルラベル
        if show_side_labels:
            if reverse_x:
                left_x  = xlim_hi - label_offset_x
                right_x = xlim_lo + label_offset_x
            else:
                left_x  = xlim_lo + label_offset_x
                right_x = xlim_hi - label_offset_x
            x_pos = left_x if label_side == "左" else right_x
            ha    = "left"  if label_side == "左" else "right"
            for y_c, col, txt in side_labels:
                ax.text(x_pos, y_c, txt, color=col, fontsize=label_fontsize,
                        ha=ha, va="center",
                        bbox=dict(fc="white", ec="none", alpha=0.6, pad=1))

        # 軸
        if reverse_x:
            ax.set_xlim(xlim_hi, xlim_lo)
        else:
            ax.set_xlim(xlim_lo, xlim_hi)

        ax.xaxis.set_major_locator(MultipleLocator(major_eff))
        ax.tick_params(which="major", axis="x", length=5, direction="in")
        if show_minor and minor_tick:
            ax.xaxis.set_minor_locator(MultipleLocator(minor_eff))
            ax.tick_params(which="minor", axis="x", length=2.5, direction="in")

        ax.set_xlabel("Binding Energy (eV)")
        ax.set_ylabel("Intensity (a.u.)", labelpad=2)
        ax.set_yticks([])
        if show_legend and ax.get_legend_handles_labels()[0]:
            ax.legend(loc="upper left", frameon=False)
        fig.tight_layout()
        return fig, n_drawn

    # ===== 作図条件の記録（再現用） =====
    def _jsonable(o):
        if isinstance(o, dict):
            return {str(k): _jsonable(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)):
            return [_jsonable(v) for v in o]
        if isinstance(o, (np.floating, float)):
            return float(o) if np.isfinite(o) else None
        if isinstance(o, np.integer):
            return int(o)
        if isinstance(o, np.bool_):
            return bool(o)
        return o

    def build_conditions(now, tiff_name, proc):
        comp_style = {}
        for i, fid in enumerate(_fids):
            n = _comp_counts.get(i, 0)
            if n:
                groups = [st.session_state.get(f"comp_group_{fid}_{j}", j + 1) for j in range(n)]
                comp_style[xps_files[i].name] = {
                    "groups": groups,
                    "group_colors": {str(g): get_comp_color(i, j) for j, g in enumerate(groups)},
                }
        return {
            "app": {"name": "XPS Maker", "version": APP_VERSION, "git_commit": _git_commit(),
                    "python": platform.python_version(), "libraries": _lib_versions()},
            "created_at": now.isoformat(),
            "output": {"tiff_file": tiff_name, "dpi": dpi_export,
                       "figure_size_inch": [fig_width, fig_height]},
            "data_check": {"overall": qc_overall, "fit_quality": "NOT EVALUATED",
                           "fit_quality_reason": FIT_NOTE, "items": qc_rows},
            "inputs": [{
                "file_name": xps_files[i].name,
                "sha256": _parsed[i]["meta"]["sha256"],
                "size_bytes": _parsed[i]["meta"]["size_bytes"],
                "rows_read": _parsed[i]["meta"]["n_rows"],
                "headerless": _parsed[i]["meta"]["headerless"],
                "skipped_leading_lines": _parsed[i]["meta"].get("skipped_lines", []),
                "column_assignment": _parsed[i]["meta"]["assign"],
                "spectrum_column_source": _parsed[i]["meta"]["spectrum_source"],
                "unused_columns": _parsed[i]["meta"]["unused"],
            } for i in range(len(xps_files))],
            "processing": {
                "x_range": {"mode": "auto" if x_min_xps is None else "manual",
                            "min_eV": xlim_lo, "max_eV": xlim_hi},
                "normalize": normalize, "stack_interval": global_offset,
                "missing_values": "not interpolated (gaps in lines)",
                "smoothing": None, "background_subtraction": None,
                "files": proc,
            },
            "settings": {
                "reverse_x": reverse_x, "show_spectrum": show_spectrum, "show_composite": show_composite,
                "show_background": show_background, "show_components": show_components,
                "fill_components": fill_components, "show_legend": show_legend,
                "major_tick_eV": major_tick, "show_minor": show_minor, "minor_tick_eV": minor_tick,
                "major_tick_eV_applied": major_eff, "minor_tick_eV_applied": minor_eff,
                "side_labels": {"show": show_side_labels, "side": label_side, "fontsize": label_fontsize,
                                "offset_x_eV": label_offset_x, "offset_y": label_offset_y},
                "background_style": {"color": bg_color, "alpha": bg_alpha, "line_width": bg_line_width},
                "component_style": {"alpha": comp_alpha, "line_width": comp_line_width,
                                    "show_labels": show_comp_labels, "label_fontsize": comp_label_fontsize,
                                    "per_file": comp_style},
                "font_size": font_size, "line_width": line_width,
            },
        }

    # ===== Plotly プレビュー =====
    def build_plotly_figure():
        pfig = make_subplots(rows=1, cols=1)
        cumulative_y = 0.0
        n_drawn      = 0

        for i in sort_idx:
            if not visibles[i]:
                continue
            c, cumulative_y = prepare_curve(i, cumulative_y)
            if c is None:
                continue
            n_drawn += 1
            energy, spectrum, comp_sp, bkg = c["energy"], c["spectrum"], c["comp_sp"], c["bkg"]
            comps, cnames, y_base, label_y = c["comps"], c["cnames"], c["y_base"], c["label_y"]

            if show_spectrum and spectrum is not None:
                pfig.add_trace(go.Scatter(
                    x=energy, y=spectrum + y_base, name=labels[i],
                    line=dict(color=colors_sel[i], width=line_width),
                    mode="lines", showlegend=show_legend,
                ))

            if show_composite and comp_sp is not None:
                pfig.add_trace(go.Scatter(
                    x=energy, y=comp_sp + y_base,
                    line=dict(color="#000000", width=line_width),
                    mode="lines", showlegend=False,
                ))

            if show_background and bkg is not None:
                pfig.add_trace(go.Scatter(
                    x=energy, y=bkg + y_base,
                    line=dict(color=bg_color, width=bg_line_width, dash="dash"),
                    mode="lines", opacity=bg_alpha, showlegend=False,
                ))

            if show_components and comps:
                for j, comp in enumerate(comps):
                    cc = get_comp_color(i, j)
                    y_comp = comp + y_base
                    cname  = cnames[j] if j < len(cnames) else f"Comp {j+1}"
                    if fill_components:
                        base_vals = (bkg + y_base).tolist() if bkg is not None else [y_base] * len(comp)
                        pfig.add_trace(go.Scatter(
                            x=np.concatenate([energy, energy[::-1]]).tolist(),
                            y=np.concatenate([y_comp, np.array(base_vals)[::-1]]).tolist(),
                            fill="toself", fillcolor=cc,
                            line=dict(color=cc, width=0),
                            opacity=comp_alpha, showlegend=False,
                            name=f"{labels[i]} {cname}",
                        ))
                    pfig.add_trace(go.Scatter(
                        x=energy, y=y_comp,
                        line=dict(color=cc, width=comp_line_width),
                        mode="lines", opacity=0.8, showlegend=False,
                    ))
                    if show_comp_labels:
                        pk = int(np.argmax(comp))
                        pfig.add_trace(go.Scatter(
                            x=[float(energy[pk])], y=[float(y_comp[pk])],
                            mode="text", text=[cname],
                            textposition="top center",
                            textfont=dict(color=cc, size=comp_label_fontsize, family="Arial"),
                            showlegend=False, hoverinfo="skip",
                        ))

            if show_side_labels:
                y_label = label_y
                if reverse_x:
                    left_x  = xlim_hi - label_offset_x
                    right_x = xlim_lo + label_offset_x
                else:
                    left_x  = xlim_lo + label_offset_x
                    right_x = xlim_hi - label_offset_x
                x_pos = left_x  if label_side == "左" else right_x
                tpos  = "middle right" if label_side == "左" else "middle left"
                pfig.add_trace(go.Scatter(
                    x=[x_pos], y=[y_label], mode="text",
                    text=[labels[i]], textposition=tpos,
                    textfont=dict(color=colors_sel[i], size=label_fontsize, family="Arial"),
                    showlegend=False, hoverinfo="skip",
                ))

        x_range = [xlim_hi, xlim_lo] if reverse_x else [xlim_lo, xlim_hi]
        minor_cfg = dict(ticks="inside", dtick=minor_eff, showgrid=False) if (show_minor and minor_tick) else {}
        pfig.update_xaxes(
            range=x_range, dtick=major_eff, ticks="inside",
            showline=True, linecolor="black", mirror=False,
            showgrid=False, zeroline=False,
            tickfont=dict(color="black", size=font_size),
            title_text="Binding Energy (eV)",
            title_font=dict(color="black", size=font_size),
            minor=minor_cfg,
        )
        pfig.update_yaxes(
            showticklabels=False, showline=True, linecolor="black",
            showgrid=False, zeroline=False,
            title_text="Intensity (a.u.)",
            title_font=dict(color="black", size=font_size),
            title_standoff=5,
        )
        pfig.update_layout(
            dragmode="zoom",
            font=dict(family="Arial", size=font_size, color="black"),
            height=int(fig_height * 85),
            plot_bgcolor="white", paper_bgcolor="white",
            showlegend=show_legend,
            legend=dict(x=1.0, y=1.0, xanchor="right", yanchor="top",
                        font=dict(color="black")),
            margin=dict(l=60, r=60, t=30, b=60),
        )
        return pfig

    # ===== Data Check（入力データの品質）と適用中の処理 =====
    _xr = (x_min_xps, x_max_xps) if x_min_xps is not None else (None, None)
    qc_rows = []
    for i in range(len(xps_files)):
        for it in evaluate_file(_parsed[i], *_xr):
            qc_rows.append({"file": xps_files[i].name, **it})
    qc_overall = worst_status([r["status"] for r in qc_rows])

    def collect_processing():
        rows, cum = [], 0.0
        auto = st.session_state.get("_auto_offsets", {})
        for rank, i in enumerate(sort_idx):
            f, fid = xps_files[i], _fids[i]
            row = {"order": rank + 1, "file": f.name, "label": labels[i], "visible": bool(visibles[i]),
                   "color": colors_sel[i]}
            if not visibles[i]:
                row["note"] = "非表示"
                rows.append(row)
                continue
            c, cum = prepare_curve(i, cum)
            if c is None:
                row["note"] = "描ける点がない（Data Check を参照）"
                rows.append(row)
                continue
            row.update(points_used=c["n_in_range"], points_total=c["n_total"], reference=c["ref_name"])
            if c["norm"] is not None:
                n = c["norm"]
                row["normalization"] = {"applied": True, "formula": "y' = (y - lo) / (hi - lo)",
                                        "lo": n["lo"], "hi": n["hi"], "scale": n["scale"]}
                row["vertical_position"] = {"value": c["y_base"], "stack_position": n["stack_position"],
                                            "adjust": n["adjust"], "unit": "正規化後の強度"}
            else:
                a_off = auto.get(fid)
                src = "自動配置（アップロード時）" if a_off is not None and abs(a_off - c["y_base"]) < 1e-9 else "手動で変更"
                row["normalization"] = {"applied": False}
                row["vertical_position"] = {"value": c["y_base"], "source": src, "unit": "強度（元データの単位）"}
            rows.append(row)
        return rows

    _ICON = {"PASS": "✅", "CAUTION": "🟡", "WARNING": "🟠", "FAIL": "🔴", "NOT EVALUATED": "⚪"}
    _cnt = {k: sum(r["status"] == k for r in qc_rows) for k in ("FAIL", "WARNING", "CAUTION")}
    _summary = "、".join(f"{k} {n}件" for k, n in _cnt.items() if n) or "指摘なし"

    # ===== 描画 =====
    with col_graph:
        with st.expander(f"{_ICON[qc_overall]} Data Check（入力データ）：{qc_overall}　{_summary}",
                         expanded=(qc_overall == "FAIL")):
            st.caption("入力ファイルの読み込み状態だけを判定します。データの修正・除外・補間は行いません。"
                       "総合判定は最も悪い項目に合わせます。行番号はヘッダーを除いたデータ行（1 から）です。")
            st.dataframe(
                pd.DataFrame(qc_rows).rename(columns={
                    "file": "ファイル", "item": "項目", "status": "判定", "value": "値",
                    "criterion": "判定基準", "detail": "詳細"}),
                hide_index=True, width="stretch")
            st.markdown(f"**フィット品質：NOT EVALUATED** — {FIT_NOTE}")
            st.markdown("**列の割り当て**")
            st.dataframe(pd.DataFrame([{
                "ファイル": xps_files[i].name,
                "エネルギー": _parsed[i]["meta"]["assign"].get("energy"),
                "実験値": _parsed[i]["meta"]["assign"].get("spectrum"),
                "Composite": _parsed[i]["meta"]["assign"].get("composite"),
                "Background": _parsed[i]["meta"]["assign"].get("background"),
                "成分": "、".join(_parsed[i]["meta"]["assign"].get("components") or []),
                "使用しない列": "、".join(_parsed[i]["meta"]["unused"]),
            } for i in range(len(xps_files))]).fillna(""), hide_index=True, width="stretch")

        _proc = collect_processing()
        with st.expander("🧾 適用中の処理", expanded=False):
            if x_min_xps is None:
                st.markdown(f"- 表示範囲：自動（{xlim_lo:g}–{xlim_hi:g} eV、全点）")
            else:
                st.markdown(f"- 表示範囲：手動 {x_min_xps:g}–{x_max_xps:g} eV（範囲外の点は描かない。データは削除しない）")
            if normalize:
                st.markdown(f"- 正規化：あり。各スペクトルを表示範囲内の{'実験値（なければ Composite）'}の最小=0・最大=1 に線形変換し、"
                            f"BG・成分も同じ係数で変換。積み上げ間隔 {global_offset:g}")
            else:
                st.markdown("- 正規化：なし（強度は元データのまま。縦位置を足すだけ）")
            if tick_note:
                st.markdown(f"- 目盛り間隔：表示範囲が広いため自動で変更（{tick_note}）")
            st.markdown("- 欠損・数値でない点：補間せず、線を途切れさせて描画")
            st.markdown("- スムージング・バックグラウンド差し引き・点の削除・単位変換：行っていない")
            _tbl = []
            for r in _proc:
                if "normalization" not in r:
                    _tbl.append({"順": r["order"], "ファイル": r["file"], "状態": r.get("note", "")})
                    continue
                nrm, vp = r["normalization"], r["vertical_position"]
                _tbl.append({
                    "順": r["order"], "ファイル": r["file"], "状態": "描画",
                    "使用点数／読込行数": f"{r['points_used']} / {r['points_total']}",
                    "基準の列": r["reference"],
                    "正規化": (f"lo={nrm['lo']:.6g}, hi={nrm['hi']:.6g}" if nrm["applied"] else "なし"),
                    "縦位置": (f"{vp['value']:.6g}（段 {vp['stack_position']:g} + 調整 {vp['adjust']:g}）"
                              if nrm["applied"] else f"{vp['value']:.6g}（{vp['source']}）"),
                })
            st.dataframe(pd.DataFrame(_tbl).fillna(""), hide_index=True, width="stretch")

        st.caption("ドラッグで範囲ズーム ／ ダブルクリックでリセット")
        pfig = build_plotly_figure()
        st.plotly_chart(pfig, width="stretch", config={
            "scrollZoom": True,
            "modeBarButtonsToAdd": ["drawrect"],
            "modeBarButtonsToRemove": ["lasso2d", "select2d"],
            "displaylogo": False,
        })

        # 現在の設定のフィンガープリント（出力図に影響する設定をすべて含める）
        _comp_style = tuple(sorted(
            (k, str(v)) for k, v in st.session_state.items()
            if isinstance(k, str) and k.startswith(("comp_group_", "group_color_"))
        ))
        _current_fp = hash((
            _files_id,
            tuple(extra_offsets), tuple(sort_idx),
            normalize, global_offset,
            x_min_xps, x_max_xps, reverse_x,
            show_spectrum, show_composite, show_background, show_components, fill_components,
            show_legend, tuple(labels), tuple(colors_sel), tuple(visibles),
            major_tick, show_minor, minor_tick, major_eff, minor_eff,
            show_side_labels, label_side, label_fontsize, label_offset_x, label_offset_y,
            bg_color, bg_alpha, comp_alpha, show_comp_labels, comp_label_fontsize,
            fig_width, fig_height, dpi_export, font_size,
            line_width, comp_line_width,
            _comp_style,
        ))

        if st.button(f"📊 出力画像を生成 ({dpi_export} DPI)"):
            fig, _n_drawn = build_figure()
            if _n_drawn == 0:
                plt.close(fig)
                st.error("描けるスペクトルがないため、画像を作りませんでした。表示範囲（最小 < 最大か、データのある範囲か）"
                         "と、Data Check の判定を確認してください。")
                st.stop()
            _now = datetime.now(timezone(timedelta(hours=9)))
            _stamp = _now.strftime("%Y%m%d_%H%M%S")
            tiff_buf = io.BytesIO()
            fig.savefig(tiff_buf, format="tiff", dpi=dpi_export, bbox_inches="tight",
                        pil_kwargs={"compression": "tiff_lzw"})
            png_buf = io.BytesIO()
            fig.savefig(png_buf, format="png", dpi=96, bbox_inches="tight")
            plt.close(fig)
            st.session_state["tiff_bytes"]    = tiff_buf.getvalue()
            st.session_state["preview_bytes"] = png_buf.getvalue()
            st.session_state["tiff_dpi"]      = dpi_export
            st.session_state["export_fp"]     = _current_fp
            st.session_state["export_id"]     = st.session_state.get("export_id", 0) + 1
            st.session_state["export_stamp"]  = _stamp
            st.session_state["export_qc"]     = qc_overall
            st.session_state["conditions_json"] = json.dumps(
                _jsonable(build_conditions(_now, f"xps_result_{_stamp}.tiff", _proc)),
                ensure_ascii=False, indent=2)

        if "tiff_bytes" in st.session_state:
            if st.session_state.get("export_fp") != _current_fp:
                st.warning("⚠️ 設定が変更されています。最新の状態で出力するには「出力画像を生成」を再度押してください。")

            with st.expander("📄 出力画像プレビュー（論文用 matplotlib）", expanded=False):
                st.image(st.session_state["preview_bytes"])

            if st.session_state.get("export_qc") in ("WARNING", "FAIL"):
                st.warning(f"この画像は Data Check が {st.session_state['export_qc']} の状態で作成されました。"
                           "内容を確認してから使ってください（判定は作図条件 JSON にも記録されます）。")
            _stamp = st.session_state.get("export_stamp", "")
            c_dl1, c_dl2 = st.columns(2)
            with c_dl1:
                st.download_button(
                    f"📥 TIFF として保存 ({st.session_state['tiff_dpi']} DPI)",
                    data=st.session_state["tiff_bytes"],
                    file_name=f"xps_result_{_stamp}.tiff",
                    mime="image/tiff",
                    # 生成のたびに別のボタンとして描画し、前回の画像が残らないようにする
                    key=f"dl_tiff_{st.session_state.get('export_id', 0)}",
                )
            with c_dl2:
                st.download_button(
                    "🧾 作図条件（JSON）を保存",
                    data=st.session_state.get("conditions_json", "{}").encode("utf-8"),
                    file_name=f"xps_result_{_stamp}_conditions.json",
                    mime="application/json",
                    key=f"dl_json_{st.session_state.get('export_id', 0)}",
                    help="入力ファイル（SHA-256）、列の割り当て、Data Check、適用した処理、全設定、"
                         "アプリとライブラリのバージョン、作成日時を記録します。",
                )

else:
    st.info("サイドバーから XPS データファイル（.csv）をアップロードしてください。")
    st.markdown("""
    **対応 CSV フォーマット:**
    - シンプル形式: `Energy, Intensity`（2列。ヘッダーなしも可）
    - 詳細形式: `Binding Energy, Spectrum, Background, [Component1], [Component2], ...`
    """)
