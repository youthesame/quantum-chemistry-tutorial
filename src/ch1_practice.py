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
# # 第1章: 量子化学計算
#
# 上から順に `Shift + Enter` で実行します。

# %% cellView="form"
# @title 準備: 実行するだけ。
import sys, subprocess
if "google.colab" in sys.modules:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "pyscf", "py3Dmol"], check=True)

import plotly.graph_objects as go
import py3Dmol
from pyscf import gto, scf, dft
from pyscf.tools import cubegen

HARTREE_KCAL = 627.51
HARTREE_EV = 27.2114
WATER = "O 0 0 0.117; H 0 0.757 -0.469; H 0 -0.757 -0.469"
POS, NEG, ACCENT = "#eb6834", "#2a78d6", "#13a06c"


def show_orbital(mol, mo, iso=0.05):
    """分子軌道を3Dで表示する。橙は波動関数が正、青は負の領域。"""
    cubegen.orbital(mol, "orbital.cube", mo, nx=60, ny=60, nz=60)
    text = open("orbital.cube").read()
    view = py3Dmol.view(width=480, height=340)
    view.addModel(text, "cube")
    view.setStyle({"stick": {"radius": 0.12}, "sphere": {"scale": 0.25}})
    view.addVolumetricData(text, "cube", {"isoval": iso, "color": POS, "opacity": 0.85})
    view.addVolumetricData(text, "cube", {"isoval": -iso, "color": NEG, "opacity": 0.85})
    view.zoomTo()
    view.show()


def plot_h2_curve(distances):
    """H₂ の結合距離ごとのエネルギーを計算し、ポテンシャル曲線を描く。"""
    rs = sorted(distances)
    energies = []
    for r in rs:
        mol = gto.M(atom=f"H 0 0 0; H 0 0 {r}", basis="def2-svp", verbose=0)
        energies.append(dft.RKS(mol, xc="b3lyp").kernel())
    emin = min(energies)
    rel = [(e - emin) * HARTREE_KCAL for e in energies]
    best_r = rs[energies.index(emin)]

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=rs, y=rel, mode="lines+markers", line=dict(color=NEG, width=3), marker=dict(size=8)))
    fig.add_trace(go.Scatter(x=[best_r], y=[0], mode="markers+text", text=[f"最小 {best_r} Å"],
                             textposition="top center", marker=dict(color=POS, size=12), showlegend=False))
    fig.update_layout(template="simple_white", height=340, margin=dict(l=55, r=20, t=40, b=45), showlegend=False,
                      title="H₂ のポテンシャルエネルギー曲線：実験値 0.741 Å",
                      xaxis_title="原子核の間の距離 / Å", yaxis_title="相対エネルギー / kcal/mol")
    fig.show()


def run_water_scf():
    """水の SCF 計算を実行し、エネルギーが収束する様子をグラフで描く。"""
    mol = gto.M(atom=WATER, basis="def2-svp", verbose=0)
    mf = scf.RHF(mol)
    mf.init_guess = "hcore"
    history = []
    mf.callback = lambda env: history.append(env["e_tot"])
    mf.kernel()

    steps = list(range(1, len(history) + 1))
    fig = go.Figure(go.Scatter(x=steps, y=history, mode="lines+markers", line=dict(color=NEG, width=3), marker=dict(size=8)))
    fig.update_layout(template="simple_white", height=320, margin=dict(l=70, r=20, t=40, b=45),
                      title=f"水の SCF 収束：{len(history)} 回で収束",
                      xaxis_title="反復回数", yaxis_title="全エネルギー / Hartree")
    fig.show()
    return mol, mf


def show_water_orbital(water_result, orbital=4):
    """水の占有軌道の準位一覧を表示し、選んだ軌道を3Dで描く。"""
    mol, mf = water_result
    names = {0: "酸素の 1s", 4: "HOMO"}
    for i, (e, occ) in enumerate(zip(mf.mo_energy, mf.mo_occ)):
        if occ > 0:
            mark = " ← 表示中" if i == orbital else ""
            label = f"　{names[i]}" if i in names else ""
            print(f"軌道 {i}: {e * HARTREE_EV:7.1f} eV　電子 {int(occ)} 個{label}{mark}")
    iso = 0.1 if orbital == 0 else 0.05
    show_orbital(mol, mf.mo_coeff[:, orbital], iso=iso)


print("準備完了")

# %% [markdown]
# ## 実習1: H₂を計算
#
# 座標・基底関数・汎関数の3つを決めて実行します。
#
# 試してみよう：`r = 0.5` や `r = 2.0` に書き換えて再実行し、エネルギーがどう変わるか見てみましょう。

# %%
r = 0.74  # 水素原子間の距離 (Å)

mol = gto.M(atom=f"H 0 0 0; H 0 0 {r}", basis="def2-svp", verbose=0)
e = dft.RKS(mol, xc="b3lyp").kernel()
print(f"距離 {r} Å のエネルギー: {e:.6f} Hartree")

# %% [markdown]
# ## 実習2: ポテンシャルエネルギー曲線
#
# 距離ごとのエネルギーから、最も安定な結合距離を探します。
#
# 試してみよう：`distances` に `0.4` や `3.0` を足して、近すぎるときの反発と遠くの平坦さを見てみましょう。

# %%
distances = [0.5, 0.6, 0.7, 0.74, 0.8, 0.9, 1.0, 1.2, 1.5, 2.0]
plot_h2_curve(distances)

# %% [markdown]
# ## 実習3: 水のSCF収束
#
# 反復計算でエネルギーが収束する様子を見ます。

# %%
water = run_water_scf()

# %% [markdown]
# ## 実習4: 水の分子軌道（3D）
#
# 電子10個が入る軌道 0〜4 を表示します（ドラッグで回転）。
#
# 試してみよう：`orbital = 0` に変えると、酸素の 1s 軌道がほぼそのまま残った内殻の軌道が見えます。`1`〜`3` も見てみましょう。

# %%
orbital = 4  # 0: 酸素 1s 〜 4: HOMO
show_water_orbital(water, orbital)

# %% [markdown]
# ---
# ## リンク
#
# - [教材トップ（GitHub Pages）](https://youthesame.github.io/quantum-chemistry-tutorial/)
#
# | 解説ページ | Colab |
# | --- | --- |
# | [第1章 量子化学計算](https://youthesame.github.io/quantum-chemistry-tutorial/ch1_intro.html) | [Colab で開く](https://colab.research.google.com/github/youthesame/quantum-chemistry-tutorial/blob/main/dist/ch1_practice.ipynb) |
# | [第2章 基底関数](https://youthesame.github.io/quantum-chemistry-tutorial/ch2_basis.html) | [Colab で開く](https://colab.research.google.com/github/youthesame/quantum-chemistry-tutorial/blob/main/dist/ch2_practice.ipynb) |
# | [第3章 汎関数](https://youthesame.github.io/quantum-chemistry-tutorial/ch3_functional.html) | [Colab で開く](https://colab.research.google.com/github/youthesame/quantum-chemistry-tutorial/blob/main/dist/ch3_practice.ipynb) |
# | [第4章 構造最適化と振動](https://youthesame.github.io/quantum-chemistry-tutorial/ch4_optimization.html) | [Colab で開く](https://colab.research.google.com/github/youthesame/quantum-chemistry-tutorial/blob/main/dist/ch4_practice.ipynb) |
# | [第5章 分子軌道と光の吸収](https://youthesame.github.io/quantum-chemistry-tutorial/ch5_orbital.html) | [Colab で開く](https://colab.research.google.com/github/youthesame/quantum-chemistry-tutorial/blob/main/dist/ch5_practice.ipynb) |
