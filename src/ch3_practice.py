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
# # 第3章: 汎関数
#
# 上から順に `Shift + Enter` で実行します。

# %% cellView="form"
# @title 準備: 実行するだけ。
import sys, subprocess
if "google.colab" in sys.modules:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "pyscf", "dftd4", "py3Dmol"], check=True)

import plotly.graph_objects as go
import py3Dmol
from dftd4.pyscf import DFTD4Dispersion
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
    print(f"等値面 {iso}: この面の内側にいる電子 10 個中 {inside:.1f} 個")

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
                      margin=dict(l=80, r=60, t=40, b=45), title="水の原子化エネルギー (kcal/mol)",
                      xaxis=dict(range=[0, max(vals + [250]) * 1.12], title="エネルギー (kcal/mol)"))
    fig.show()


def _methane(z0, up):
    s = 1 if up else -1
    h = [(0, 0, s * 1.09), (1.028, 0, -s * 0.363), (-0.514, 0.890, -s * 0.363), (-0.514, -0.890, -s * 0.363)]
    return [("C", (0, 0, z0))] + [("H", (x, y, z0 + z)) for x, y, z in h]


def _xyz(atoms):
    return f"{len(atoms)}\n\n" + "\n".join(f"{el} {p[0]:.3f} {p[1]:.3f} {p[2]:.3f}" for el, p in atoms)


def compare_methane_dimer(distance=3.8):
    """メタン2分子の相互作用エネルギーを B3LYP・B3LYP-D4・ωB97X-V で比べる。"""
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

    def d4_e(geom):
        return float(DFTD4Dispersion(gto.M(atom=geom, verbose=0), xc="b3lyp").kernel()[0])

    e_b3lyp = (dimer_e(a + b, "b3lyp") - 2 * dimer_e(a, "b3lyp")) * HARTREE_KCAL
    e_b3lyp_d4 = e_b3lyp + (d4_e(a + b) - 2 * d4_e(a)) * HARTREE_KCAL
    e_wb97xv = (dimer_e(a + b, "wb97x_v") - 2 * dimer_e(a, "wb97x_v")) * HARTREE_KCAL

    names = ["B3LYP", "B3LYP-D4", "ωB97X-V"]
    vals = [e_b3lyp, e_b3lyp_d4, e_wb97xv]
    for name, v in zip(names, vals):
        print(f"{name:8s}: {v:+.2f} kcal/mol")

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
# ## 実習1: 水の電子密度（3D）
#
# 電子密度と、等値面の内側の電子数を表示します。
#
# 試してみよう：`iso` を `0.3` や `0.003` に変えて、雲の大きさと内側の電子数がどう変わるか見てみましょう。

# %%
iso = 0.03
show_water_density(iso)

# %% [markdown]
# ## 実習2: 汎関数と原子化エネルギー
#
# 水の原子化エネルギーを HF から B3LYP まで比べます。
#
# 試してみよう：リストに `"pbe0"` や `"wb97x_v"` を足して再実行してみましょう。

# %%
functionals = ["hf", "lda", "pbe", "r2scan", "b3lyp"]
plot_water_atomization(functionals)

# %% [markdown]
# ## 実習3: 分散力とメタン二量体
#
# B3LYP と、分散力を含む B3LYP-D4・ωB97X-V を比べます（約1分、負なら引力）。
#
# 試してみよう：`distance` を `3.4` や `5.0` に変えると、近すぎるときの反発や遠くの弱まりが見えます。

# %%
distance = 3.8  # 炭素間の距離 (Å)
compare_methane_dimer(distance)

# %% [markdown]
# ---
# ## リンク
#
# | 解説ページ | Colab |
# | --- | --- |
# | [第1章 量子化学計算](https://youthesame.github.io/quantum-chemistry-tutorial/ch1_intro.html) | [Colab で開く](https://colab.research.google.com/github/youthesame/quantum-chemistry-tutorial/blob/main/dist/ch1_practice.ipynb) |
# | [第2章 基底関数](https://youthesame.github.io/quantum-chemistry-tutorial/ch2_basis.html) | [Colab で開く](https://colab.research.google.com/github/youthesame/quantum-chemistry-tutorial/blob/main/dist/ch2_practice.ipynb) |
# | [第3章 汎関数](https://youthesame.github.io/quantum-chemistry-tutorial/ch3_functional.html) | [Colab で開く](https://colab.research.google.com/github/youthesame/quantum-chemistry-tutorial/blob/main/dist/ch3_practice.ipynb) |
# | [第4章 構造最適化と振動](https://youthesame.github.io/quantum-chemistry-tutorial/ch4_optimization.html) | [Colab で開く](https://colab.research.google.com/github/youthesame/quantum-chemistry-tutorial/blob/main/dist/ch4_practice.ipynb) |
# | [第5章 分子軌道と光の吸収](https://youthesame.github.io/quantum-chemistry-tutorial/ch5_orbital.html) | [Colab で開く](https://colab.research.google.com/github/youthesame/quantum-chemistry-tutorial/blob/main/dist/ch5_practice.ipynb) |
