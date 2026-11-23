# ---
# jupyter:
#   jupytext:
#     formats: py:percent
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # 第3章 実習　汎関数を変えてみる
#
# 上から順に `Shift + Enter` で実行します。どのセルもそのまま動きます。
#
# まずは実行して結果を見てから、等値面や汎関数のリストを書き換えてもう一度動かしてみましょう。

# %% cellView="form"
# @title 準備　実行するだけでよい。Colab では最初の1回に30秒ほどかかる
import sys, subprocess
if "google.colab" in sys.modules:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "pyscf", "py3Dmol"], check=True)

import plotly.graph_objects as go
import py3Dmol
from pyscf import gto, scf, dft
from pyscf.tools import cubegen

HARTREE_KCAL = 627.51
WATER = "O 0 0 0.117; H 0 0.757 -0.469; H 0 -0.757 -0.469"
POS, NEG, ACCENT = "#eb6834", "#2a78d6", "#13a06c"
XC_ALIAS = {"lda": "svwn"}


def show_water_density(iso=0.03):
    """水の電子密度を3Dで表示し、面の内側にある電子の数を計算する。"""
    mol = gto.M(atom=WATER, basis="def2-svp", verbose=0)
    mf = dft.RKS(mol, xc="b3lyp").run()
    dm = mf.make_rdm1()
    rho = dft.numint.eval_rho(mol, mol.eval_gto("GTOval", mf.grids.coords), dm)
    inside = float(mf.grids.weights[rho > iso] @ rho[rho > iso])
    print(f"等値面 {iso}: この面の内側にいる電子 {inside:.1f} 個 / 10 個")

    cubegen.density(mol, "density.cube", dm, nx=60, ny=60, nz=60)
    text = open("density.cube").read()
    view = py3Dmol.view(width=480, height=340)
    view.addModel(text, "cube")
    view.setStyle({"stick": {"radius": 0.12}, "sphere": {"scale": 0.25}})
    view.addVolumetricData(text, "cube", {"isoval": iso, "color": NEG, "opacity": 0.5})
    view.zoomTo()
    view.show()


def _energy(atom, spin, xc):
    m = gto.M(atom=atom, basis="def2-tzvp", spin=spin, verbose=0)
    xc_key = XC_ALIAS.get(xc.lower(), xc)
    if xc_key.lower() == "hf":
        mf = scf.UHF(m) if spin else scf.RHF(m)
    else:
        mf = dft.UKS(m, xc=xc_key) if spin else dft.RKS(m, xc=xc_key)
    return mf.kernel()


def plot_water_atomization(functionals):
    """汎関数ごとに水の原子化エネルギーを計算して棒グラフで比べる。"""
    vals = []
    for name in functionals:
        ae = (_energy("O 0 0 0", 2, name) + 2 * _energy("H 0 0 0", 1, name) - _energy(WATER, 0, name)) * HARTREE_KCAL
        vals.append(ae)
        print(f"{name:8s}: {ae:6.1f} kcal/mol")
    print("実験値  :  233.0 kcal/mol")

    colors = ["#9a9994" if f.lower() == "hf" else NEG for f in functionals]
    fig = go.Figure(go.Bar(y=functionals, x=vals, orientation="h", marker_color=colors,
                           text=[f"{v:.1f}" for v in vals], textposition="outside"))
    fig.add_vline(x=233.0, line_dash="dash", line_color=POS, annotation_text="実験値 233")
    fig.update_layout(template="simple_white", height=max(240, 48 * len(functionals) + 80),
                      margin=dict(l=80, r=60, t=40, b=45), title="水の原子化エネルギー / kcal/mol",
                      xaxis=dict(range=[0, max(vals + [250]) * 1.12], title="エネルギー / kcal/mol"))
    fig.show()


def _methane(z0, up):
    s = 1 if up else -1
    h = [(0, 0, s * 1.09), (1.028, 0, -s * 0.363), (-0.514, 0.890, -s * 0.363), (-0.514, -0.890, -s * 0.363)]
    return [("C", (0, 0, z0))] + [("H", (x, y, z0 + z)) for x, y, z in h]


def _xyz(atoms):
    return f"{len(atoms)}\n\n" + "\n".join(f"{el} {p[0]:.3f} {p[1]:.3f} {p[2]:.3f}" for el, p in atoms)


def compare_methane_dimer(distance=3.8):
    """メタン2分子の相互作用エネルギーを B3LYP と ωB97X-V で比べる。"""
    a = _methane(0, False)
    b = _methane(distance, True)
    view = py3Dmol.view(width=440, height=280)
    view.addModel(_xyz(a + b), "xyz")
    view.setStyle({"sphere": {"scale": 0.9}})
    view.zoomTo()
    view.rotate(90, "x")
    view.show()

    def dimer_e(geom, xc):
        mf = dft.RKS(gto.M(atom=geom, basis="def2-tzvp", verbose=0), xc=xc)
        mf.nlcgrids.level = 1
        return mf.kernel()

    names, vals = ["B3LYP", "ωB97X-V"], []
    for xc in ["b3lyp", "wb97x_v"]:
        e = (dimer_e(a + b, xc) - 2 * dimer_e(a, xc)) * HARTREE_KCAL
        vals.append(e)
        print(f"{xc:8s}: {e:+.2f} kcal/mol")

    colors = ["#9a9994" if v >= 0 else POS for v in vals]
    fig = go.Figure(go.Bar(x=names, y=vals, marker_color=colors,
                           text=[f"{v:+.2f} kcal/mol" for v in vals], textposition="outside"))
    fig.add_hline(y=0, line_color="#17171a", line_width=1)
    lo, hi = min(vals + [-0.6]) * 1.4, max(vals + [0.6]) * 1.4
    fig.update_layout(template="simple_white", height=280, margin=dict(l=55, r=20, t=40, b=40),
                      title=f"メタン2分子の相互作用エネルギー：距離 {distance} Å、負なら引力",
                      yaxis=dict(range=[lo, hi], title="kcal/mol"))
    fig.show()


print("準備完了")

# %% [markdown]
# ## 実習1　電子密度を見る
#
# DFT で水を計算し、電子密度を表示します。
#
# 試してみよう：`iso` を `0.3` や `0.003` に変えて、雲の大きさと内側の電子数がどう変わるか見てみましょう。

# %%
iso = 0.03  # ← 0.3 や 0.003 に変えてみよう
show_water_density(iso)

# %% [markdown]
# ## 実習2　ヤコブのはしごを上りながら、結合の強さを比べる
#
# 水を酸素原子1個と水素原子2個にばらばらにするエネルギー、原子化エネルギーを汎関数ごとに計算します。地面の HF から4段目の B3LYP まで一気に比べてみましょう。
#
# 試してみよう：リストに `"pbe0"` や `"wb97x_v"` を足して再実行してみましょう。

# %%
functionals = ["hf", "lda", "pbe", "r2scan", "b3lyp"]
plot_water_atomization(functionals)

# %% [markdown]
# ## 実習3　分散力を含む汎関数と比べる
#
# メタン2分子を近づけ、離れた2分子よりエネルギーが低くなるかを調べます。負の値なら引き合っています。ωB97X-V の計算には1分ほどかかります。
#
# 試してみよう：`distance` を `3.4` や `5.0` に変えると、近すぎるときの反発や遠くの弱まりが見えます。

# %%
distance = 3.8  # 炭素同士の距離、単位は Å
compare_methane_dimer(distance)

# %% [markdown]
# B3LYP は正の値でメタン同士が引き合いませんが、分散力を内蔵する ωB97X-V は負の値になり引き合います。
#
# ## 確認問題
#
# 1. DFT で、波動関数の代わりに主に扱う量は何ですか。
# 2. 実習2で、HF の原子化エネルギーが実験より大きく小さくなったのはなぜですか。
# 3. B3LYP で分子同士の弱い相互作用を調べるとき、何を足しますか。
