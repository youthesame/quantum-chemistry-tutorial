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
# # 第4章: 構造最適化と振動
#
# 上から順に `Shift + Enter` で実行します。

# %% cellView="form"
# @title 準備: 実行するだけ。
import sys, subprocess
if "google.colab" in sys.modules:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "pyscf", "geometric", "py3Dmol"], check=True)

import io
from contextlib import redirect_stderr
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import py3Dmol
from pyscf import gto, dft
from pyscf.geomopt.geometric_solver import optimize
from pyscf.hessian import thermo

HARTREE_KCAL = 627.51
POS, NEG, ACCENT = "#eb6834", "#2a78d6", "#13a06c"


def _angle(m, i, j, k):
    x = m.atom_coords(unit="Angstrom")
    a, b = x[i] - x[j], x[k] - x[j]
    return float(np.degrees(np.arccos(a @ b / np.linalg.norm(a) / np.linalg.norm(b))))


def show_vibration(mol, mode, amplitude=1.0):
    """分子の振動をアニメーションで表示する。"""
    xyz = mol.atom_coords(unit="Angstrom")
    lines = [f"{mol.atom_symbol(i)} {x:.4f} {y:.4f} {z:.4f} {dx:.4f} {dy:.4f} {dz:.4f}"
             for i, ((x, y, z), (dx, dy, dz)) in enumerate(zip(xyz, mode))]
    view = py3Dmol.view(width=420, height=300)
    view.addModel(f"{mol.natm}\n\n" + "\n".join(lines), "xyz")
    view.setStyle({"stick": {"radius": 0.13}, "sphere": {"scale": 0.28}})
    view.vibrate(16, amplitude, True)
    view.animate({"loop": "backAndForth", "interval": 40})
    view.zoomTo()
    view.show()


def optimize_water(start_angle=150, start_r=1.14):
    """指定した角度から水分子を構造最適化し、エネルギーと角度の変化を描く。"""
    half = np.radians(start_angle / 2)
    y, z = start_r * np.sin(half), start_r * np.cos(half)
    start = gto.M(atom=f"O 0 0 0; H 0 {y:.4f} {z:.4f}; H 0 {-y:.4f} {z:.4f}", basis="def2-svp", verbose=0)

    steps = []
    with redirect_stderr(io.StringIO()):
        water = optimize(dft.RKS(start, xc="b3lyp"), callback=lambda env: steps.append((env["energy"], _angle(env["mol"], 1, 0, 2))))

    xs = list(range(1, len(steps) + 1))
    rel = [(e - steps[-1][0]) * HARTREE_KCAL for e, _ in steps]
    angs = [a for _, a in steps]
    print(f"{len(steps)} ステップで収束：最終の角度 {angs[-1]:.1f}°")

    fig = make_subplots(rows=1, cols=2, subplot_titles=["相対エネルギー / kcal/mol", "H–O–H の角度 / °"])
    fig.add_trace(go.Scatter(x=xs, y=rel, mode="lines+markers", line=dict(color=POS, width=3), marker=dict(size=8)), row=1, col=1)
    fig.add_trace(go.Scatter(x=xs, y=angs, mode="lines+markers", line=dict(color=NEG, width=3), marker=dict(size=8)), row=1, col=2)
    fig.update_xaxes(title_text="ステップ", dtick=1)
    fig.update_layout(template="simple_white", height=300, margin=dict(l=50, r=20, t=45, b=45), showlegend=False)
    fig.show()
    return water


def calc_vibrations(mol, compare_exp=True):
    """振動数を計算し、虚数の振動数の個数と一覧を表示する。"""
    mf = dft.RKS(mol, xc="b3lyp").run()
    res = thermo.harmonic_analysis(mol, mf.Hessian().kernel())
    freq = np.array([f.real if abs(f.imag) < 1e-6 else -f.imag for f in np.atleast_1d(res["freq_wavenumber"])])
    modes = res["norm_mode"]
    n_imag = int(np.sum(freq < 0))

    if compare_exp and len(freq) == 3:
        for i, (name, f, exp) in enumerate(zip(["変角", "対称伸縮", "逆対称伸縮"], freq, [1595, 3657, 3756])):
            print(f"mode {i} {name:4s}: 計算 {f:7,.0f} cm⁻¹　× 0.96 = {f * 0.96:7,.0f} cm⁻¹　実験 {exp:,} cm⁻¹")
    else:
        labels = [f"{-f:,.0f}i cm⁻¹" if f < 0 else f"{f:,.0f} cm⁻¹" for f in freq]
        print("振動数:", ", ".join(labels))
    print(f"虚数の振動数: {n_imag} 個 → {'谷底です' if n_imag == 0 else '谷底ではありません'}")
    return freq, modes


def check_linear_water():
    """H–O–H を 180° にした水の振動数を計算し、虚数モードをアニメーション表示する。"""
    linear = gto.M(atom="O 0 0 0; H 0 0 0.967; H 0 0 -0.967", basis="def2-svp", verbose=0)
    freq, modes = calc_vibrations(linear, compare_exp=False)
    show_vibration(linear, modes[0])


print("準備完了")

# %% [markdown]
# ## 実習1: 水の構造最適化
#
# ゆがんだ構造から安定な結合角へ収束する様子を見ます。
#
# 試してみよう：`start_angle` を `80` や `120` に変えても、同じ 103° 付近の谷底に着くことを確かめましょう。

# %%
water = optimize_water(start_angle=150)

# %% [markdown]
# ## 実習2: 振動数の計算とアニメーション
#
# 最適化した水の振動数を計算します（0.96 倍して実験値と比較）。

# %%
freq, modes = calc_vibrations(water)

# %% [markdown]
# 試してみよう：`mode` を `1` や `2` に変えると、対称伸縮・逆対称伸縮も見られます。

# %%
mode = 0  # 0: 変角、1: 対称伸縮、2: 逆対称伸縮
show_vibration(water, modes[mode])

# %% [markdown]
# ## 実習3: 直線型の水と虚数振動数
#
# 180° の水は不安定（峠）なので、折れ曲がる向きの虚数振動数が出ます。

# %%
check_linear_water()

# %% [markdown]
# ---
# ## リンク
#
# [教材トップ（GitHub Pages）](https://youthesame.github.io/quantum-chemistry-tutorial/)
#
# | 解説ページ | Colab |
# | --- | --- |
# | [第1章 量子化学計算](https://youthesame.github.io/quantum-chemistry-tutorial/ch1_intro.html) | [Colab で開く](https://colab.research.google.com/github/youthesame/quantum-chemistry-tutorial/blob/main/dist/ch1_practice.ipynb) |
# | [第2章 基底関数](https://youthesame.github.io/quantum-chemistry-tutorial/ch2_basis.html) | [Colab で開く](https://colab.research.google.com/github/youthesame/quantum-chemistry-tutorial/blob/main/dist/ch2_practice.ipynb) |
# | [第3章 汎関数](https://youthesame.github.io/quantum-chemistry-tutorial/ch3_functional.html) | [Colab で開く](https://colab.research.google.com/github/youthesame/quantum-chemistry-tutorial/blob/main/dist/ch3_practice.ipynb) |
# | [第4章 構造最適化と振動](https://youthesame.github.io/quantum-chemistry-tutorial/ch4_optimization.html) | [Colab で開く](https://colab.research.google.com/github/youthesame/quantum-chemistry-tutorial/blob/main/dist/ch4_practice.ipynb) |
# | [第5章 分子軌道と光の吸収](https://youthesame.github.io/quantum-chemistry-tutorial/ch5_orbital.html) | [Colab で開く](https://colab.research.google.com/github/youthesame/quantum-chemistry-tutorial/blob/main/dist/ch5_practice.ipynb) |
