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
# # 第2章: 基底関数
#
# 上から順に `Shift + Enter` で実行します。

# %% cellView="form"
# @title 準備: 実行するだけ。
import sys, subprocess
if "google.colab" in sys.modules:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "pyscf", "geometric", "py3Dmol"], check=True)

import io, time
from contextlib import redirect_stderr
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import py3Dmol
from pyscf import gto, dft
from pyscf.tools import cubegen
from pyscf.geomopt.geometric_solver import optimize

HARTREE_KCAL = 627.51
HARTREE_EV = 27.2114
WATER = "O 0 0 0.117; H 0 0.757 -0.469; H 0 -0.757 -0.469"
POS, NEG, ACCENT = "#eb6834", "#2a78d6", "#13a06c"


def show_orbital(mol, mo, iso=0.05):
    """分子軌道を3Dで表示する。橙は波動関数が正、青は負の領域。"""
    cubegen.orbital(mol, "orbital.cube", mo, nx=60, ny=60, nz=60)
    text = open("orbital.cube").read()
    view = py3Dmol.view(width=440, height=300)
    view.addModel(text, "cube")
    view.setStyle({"stick": {"radius": 0.12}, "sphere": {"scale": 0.25}})
    view.addVolumetricData(text, "cube", {"isoval": iso, "color": POS, "opacity": 0.85})
    view.addVolumetricData(text, "cube", {"isoval": -iso, "color": NEG, "opacity": 0.85})
    view.zoomTo()
    view.show()


def show_basis_summary(mol):
    """酸素と水素に割り当てられた基底関数の内訳を表示する。"""
    labels = mol.ao_labels()
    n_o = sum("O" in lb for lb in labels)
    n_h = (mol.nao - n_o) // 2
    print(f"合計 {mol.nao} 個：酸素 {n_o} 個、水素 {n_h} 個 × 2")
    print("酸素の関数:", ", ".join(lb.split()[-1] for lb in labels if "O" in lb))
    print("水素の関数:", ", ".join(lb.split()[-1] for lb in labels if lb.startswith("1 H")))


def show_homo_lumo(mol, mf):
    """HOMO と LUMO のエネルギーと3Dの形を順に並べて表示する。"""
    homo = mol.nelectron // 2 - 1
    lumo = homo + 1
    print(f"HOMO: {mf.mo_energy[homo] * HARTREE_EV:.2f} eV　酸素の非共有電子対")
    show_orbital(mol, mf.mo_coeff[:, homo])
    print(f"LUMO: {mf.mo_energy[lumo] * HARTREE_EV:.2f} eV　O–H の反結合性軌道")
    show_orbital(mol, mf.mo_coeff[:, lumo])


def _bond_angle(mol, i, j, k):
    x = mol.atom_coords(unit="Angstrom")
    a, b = x[i] - x[j], x[k] - x[j]
    return float(np.degrees(np.arccos(a @ b / np.linalg.norm(a) / np.linalg.norm(b))))


def plot_water_angles():
    """分極関数の有無で水の最適結合角を計算し、実験値と比べる。"""
    def opt_angle(basis):
        mol = gto.M(atom="O 0 0 0; H 0 0.76 0.59; H 0 -0.76 0.59", basis=basis, verbose=0)
        with redirect_stderr(io.StringIO()):
            mol_eq = optimize(dft.RKS(mol, xc="b3lyp"))
        return _bond_angle(mol_eq, 1, 0, 2)

    max_l = {"H": 0, "O": 1}
    nopol = {el: [s for s in gto.basis.load("def2-svp", el) if s[0] <= lmax] for el, lmax in max_l.items()}
    a_sv = opt_angle(nopol)
    a_svp = opt_angle("def2-svp")
    a_exp = 104.5

    names = ["分極関数なし def2-SV", "分極関数あり def2-SVP", "実験値"]
    vals = [a_sv, a_svp, a_exp]
    colors = ["#9a9994", POS, "#17171a"]
    fig = go.Figure(go.Bar(y=names, x=vals, orientation="h", marker_color=colors,
                           text=[f"{v:.1f}°" for v in vals], textposition="outside"))
    fig.update_layout(template="simple_white", height=250, margin=dict(l=160, r=50, t=40, b=40),
                      title="分極関数の有無による水の結合角", xaxis=dict(range=[95, 114], title="結合角 / °"))
    fig.show()


def compare_hcn_hnc(bases):
    """HCN と HNC のエネルギー差と計算時間を基底関数ごとに比べる。"""
    mols = {
        "HCN": "H 0 0 -1.066; C 0 0 0; N 0 0 1.153",
        "HNC": "H 0 0 -0.995; N 0 0 0; C 0 0 1.169",
    }
    naos, secs, diffs = [], [], []
    for basis in bases:
        t0 = time.perf_counter()
        e = {}
        for name, atom in mols.items():
            mol = gto.M(atom=atom, basis=basis, verbose=0)
            e[name] = dft.RKS(mol, xc="b3lyp").kernel()
        dt = time.perf_counter() - t0
        diff = (e["HNC"] - e["HCN"]) * HARTREE_KCAL
        naos.append(mol.nao)
        secs.append(dt)
        diffs.append(diff)
        print(f"{basis:10s}: 基底関数 {mol.nao:3d} 個、時間 {dt:4.1f} 秒、差 {diff:.1f} kcal/mol")

    fig = make_subplots(rows=1, cols=2, subplot_titles=["計算時間 / 秒", "HNC − HCN のエネルギー差 / kcal/mol"])
    fig.add_trace(go.Bar(x=bases, y=secs, marker_color=POS, text=[f"{s:.1f}s" for s in secs], textposition="outside"), row=1, col=1)
    fig.add_trace(go.Bar(x=bases, y=diffs, marker_color=NEG, text=[f"{d:.1f}" for d in diffs], textposition="outside"), row=1, col=2)
    fig.add_hline(y=15.0, line_dash="dash", line_color="#17171a", annotation_text="実験 約 15", row=1, col=2)
    fig.update_yaxes(range=[0, max(secs) * 1.25], row=1, col=1)
    fig.update_yaxes(range=[0, max(diffs + [18]) * 1.2], row=1, col=2)
    fig.update_layout(template="simple_white", height=320, margin=dict(l=45, r=20, t=50, b=40), showlegend=False)
    fig.show()


print("準備完了")

# %% [markdown]
# ## 実習1: 水分子の基底関数
#
# 基底関数の内訳とエネルギーを確認します。
#
# 試してみよう：`basis` を `"sto-3g"` や `"def2-tzvp"` に変えて、関数の数とエネルギーの変化を見てみましょう。

# %%
basis = "def2-svp"

mol = gto.M(atom=WATER, basis=basis, verbose=0)
mf = dft.RKS(mol, xc="b3lyp").run()
print(f"{basis}: エネルギー {mf.e_tot:.6f} Hartree")
show_basis_summary(mol)

# %% [markdown]
# 酸素の `2px`・`3px` が split valence、酸素の `3d` と水素の `2p` が分極関数です。
#
# ## 実習2: HOMOとLUMO（3D）
#
# 上で計算した水の HOMO と LUMO を表示します。

# %%
show_homo_lumo(mol, mf)

# %% [markdown]
# ## 実習3: 分極関数と水の結合角
#
# 分極関数なしの `def2-SV` とありの `def2-SVP` を実験値（104.5°）と比べます。

# %%
plot_water_angles()

# %% [markdown]
# ## 実習4: 基底関数の大きさと計算時間
#
# HCN と HNC のエネルギー差と計算時間を比べます。

# %%
compare_hcn_hnc(["def2-svp", "def2-tzvp", "def2-qzvp"])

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
