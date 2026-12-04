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
# # 第5章: 分子軌道と光の吸収
#
# 上から順に `Shift + Enter` で実行します。

# %% cellView="form"
# @title 準備: 実行するだけ。
import sys, subprocess
if "google.colab" in sys.modules:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "pyscf", "py3Dmol"], check=True)

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import py3Dmol
from pyscf import gto, dft, tdscf
from pyscf.tools import cubegen

HARTREE_EV = 27.2114
POS, NEG, ACCENT = "#eb6834", "#2a78d6", "#13a06c"
NAMES = {1: "エチレン", 2: "ブタジエン", 3: "ヘキサトリエン", 4: "オクタテトラエン"}
EXP_NM = {2: 217, 3: 258, 4: 290}


def _name(n):
    return NAMES.get(n, f"二重結合 {n} 個")


def _polyene(n):
    atoms, cc, ch = [], 1.40, 1.09
    for i in range(2 * n):
        x, y = i * cc * np.cos(np.radians(30)), (i % 2) * cc * np.sin(np.radians(30))
        up = 1 if i % 2 else -1
        atoms += [("C", (x, y, 0.0)), ("H", (x, y + up * ch, 0.0))]
        if i in (0, 2 * n - 1):
            side = -1 if i == 0 else 1
            atoms.append(("H", (x + side * ch * np.cos(np.radians(30)), y - up * ch * np.sin(np.radians(30)), 0.0)))
    return gto.M(atom=atoms, basis="def2-svp", verbose=0)


def _show_orbital(mol, mo, iso=0.04):
    cubegen.orbital(mol, "orbital.cube", mo, nx=60, ny=60, nz=60)
    text = open("orbital.cube").read()
    view = py3Dmol.view(width=480, height=280)
    view.addModel(text, "cube")
    view.setStyle({"stick": {"radius": 0.12}, "sphere": {"scale": 0.25}})
    view.addVolumetricData(text, "cube", {"isoval": iso, "color": POS, "opacity": 0.85})
    view.addVolumetricData(text, "cube", {"isoval": -iso, "color": NEG, "opacity": 0.85})
    view.zoomTo()
    view.rotate(-60, "x")
    view.show()


def compare_polyenes(chains):
    """二重結合の数が異なるポリエンを計算し、HOMO・LUMO と吸収波長をグラフで比べる。"""
    results = {}
    labels, homos, lumos, nms = [], [], [], []
    for n in chains:
        mol = _polyene(n)
        mf = dft.RKS(mol, xc="b3lyp")
        mf.grids.level = 1
        mf.run()
        i = mol.nelectron // 2 - 1
        homo, lumo = float(mf.mo_energy[i] * HARTREE_EV), float(mf.mo_energy[i + 1] * HARTREE_EV)

        td = tdscf.TDA(mf)
        td.nstates = 2
        td.kernel()
        k = int(np.argmax(td.oscillator_strength()))
        ev = float(td.e[k] * HARTREE_EV)
        nm = 1239.84 / ev

        results[n] = (mol, mf)
        labels.append(f"{n} 個")
        homos.append(homo)
        lumos.append(lumo)
        nms.append(nm)
        exp_str = f"　実験 {EXP_NM[n]} nm" if n in EXP_NM else ""
        print(f"{_name(n):10s}: ギャップ {lumo - homo:.2f} eV　吸収 {nm:.0f} nm{exp_str}")

    fig = make_subplots(rows=1, cols=2, subplot_titles=["HOMO と LUMO の準位 / eV", "吸収する光の波長 / nm"])
    fig.add_trace(go.Scatter(x=labels, y=lumos, name="LUMO", mode="lines+markers", line=dict(color=POS, width=3), marker=dict(size=9)), row=1, col=1)
    fig.add_trace(go.Scatter(x=labels, y=homos, name="HOMO", mode="lines+markers", line=dict(color=NEG, width=3), marker=dict(size=9)), row=1, col=1)
    fig.add_trace(go.Bar(x=labels, y=nms, name="計算", marker_color=ACCENT, text=[f"{w:.0f}" for w in nms], textposition="outside"), row=1, col=2)
    fig.add_hline(y=380, line_dash="dash", line_color="#7b2fbe", annotation_text="380 nm 可視光", row=1, col=2)
    fig.update_yaxes(range=[0, max(nms + [420]) * 1.15], row=1, col=2)
    fig.update_layout(template="simple_white", height=340, margin=dict(l=50, r=20, t=50, b=40), showlegend=True)
    fig.show()
    return results


def show_homo_lumo(result):
    """選んだポリエンの HOMO と LUMO を3Dで並べて表示する。"""
    mol, mf = result
    i = mol.nelectron // 2 - 1
    print("HOMO")
    _show_orbital(mol, mf.mo_coeff[:, i])
    print("LUMO：HOMO より節が1つ多い")
    _show_orbital(mol, mf.mo_coeff[:, i + 1])


print("準備完了")

# %% [markdown]
# ## 実習1: 共役の長さと吸収波長
#
# 二重結合の数が違うポリエンの HOMO–LUMO ギャップと吸収波長を比べます。
#
# 試してみよう：`chains = [1, 2, 3, 4]` でエチレンを足したり、`5` を足して可視光 380 nm に近づく様子を見てみましょう。

# %%
chains = [2, 3, 4]
results = compare_polyenes(chains)

# %% [markdown]
# ## 実習2: HOMOとLUMO（3D）
#
# 選んだポリエンの HOMO と LUMO を表示します。
#
# 試してみよう：`n = 2` や `n = 4` に変えて、鎖の長さと節の数を見比べてみましょう。

# %%
n = 3  # 2: ブタジエン、3: ヘキサトリエン、4: オクタテトラエン
show_homo_lumo(results[n])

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
