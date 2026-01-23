#!/usr/bin/env python3
"""Generate stacked area chart: X=PPL, Y=proportion of each species at that PPL."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import subprocess
from pathlib import Path

plt.rcParams['font.family'] = 'sans-serif'
plt.style.use('seaborn-v0_8-whitegrid')

# 运行评估获取各物种数据
def run_eval_and_collect():
    """收集三个物种的评估数据"""
    all_data = []
    
    species_files = [
        ("data/inference/Ciconia boyciana.csv", "Oriental Stork"),
        ("data/inference/Grus leucogeranus.csv", "Siberian Crane"),
        ("data/inference/Platalea minor.csv", "Black-faced Spoonbill"),
    ]
    
    for data_file, species_name in species_files:
        csv_file = f"memory_eval_{species_name.replace(' ', '_').lower()}.csv"
        
        # 运行评估命令
        cmd = [
            "/home/liuxh/miniconda3/envs/migration/bin/python",
            "scripts/evaluate_memory.py",
            "--model-dir", "results/v2/final_model",
            "--data-path", data_file,
            "--no-resample",
            "--compute-memory-gain",
            "--min-window-size", "4",
            "--output", csv_file,
        ]
        
        print(f"Evaluating {species_name}...")
        result = subprocess.run(cmd, capture_output=True, text=True)
        
        if Path(csv_file).exists():
            df = pd.read_csv(csv_file)
            df['species'] = species_name
            all_data.append(df)
    
    return pd.concat(all_data, ignore_index=True) if all_data else None


def create_stacked_area_chart(df):
    """创建堆叠面积图"""
    
    # 使用 ppl_long 作为指标 (长上下文困惑度)
    ppl_col = 'ppl_long'
    
    # 定义 PPL 区间
    ppl_min, ppl_max = df[ppl_col].min(), df[ppl_col].max()
    bins = np.linspace(1, 15, 15)  # PPL 从 1 到 15，分成 14 个区间
    bin_labels = [f'{bins[i]:.0f}-{bins[i+1]:.0f}' for i in range(len(bins)-1)]
    bin_centers = [(bins[i] + bins[i+1]) / 2 for i in range(len(bins)-1)]
    
    # 为每个物种计算各区间的鸟数
    species_list = ['Oriental Stork', 'Siberian Crane', 'Black-faced Spoonbill']
    colors = ['#3498DB', '#E74C3C', '#2ECC71']
    
    histograms = {}
    for species in species_list:
        species_data = df[df['species'] == species][ppl_col]
        hist, _ = np.histogram(species_data, bins=bins)
        histograms[species] = hist
    
    # 计算各区间的总数和占比
    total_per_bin = np.zeros(len(bins) - 1)
    for species in species_list:
        total_per_bin += histograms[species]
    
    # 避免除零
    total_per_bin = np.where(total_per_bin == 0, 1, total_per_bin)
    
    # 转为百分比
    percentages = {}
    for species in species_list:
        percentages[species] = histograms[species] / total_per_bin * 100
    
    # ========== 绘制堆叠面积图 ==========
    fig, ax = plt.subplots(figsize=(12, 6))
    
    x = np.array(bin_centers)
    
    # 堆叠面积
    y_bottom = np.zeros(len(x))
    
    for species, color in zip(species_list, colors):
        y = percentages[species]
        ax.fill_between(x, y_bottom, y_bottom + y, alpha=0.8, label=species, color=color)
        y_bottom = y_bottom + y
    
    ax.set_xlabel('Perplexity (PPL_long)', fontsize=14)
    ax.set_ylabel('Species Proportion (%)', fontsize=14)
    ax.set_title('Species Distribution across Perplexity Ranges', fontsize=16, fontweight='bold')
    ax.legend(loc='upper right', fontsize=11)
    ax.set_xlim(1, 15)
    ax.set_ylim(0, 105)
    
    # 添加网格
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('results/ppl_species_stacked_area.png', dpi=150, bbox_inches='tight')
    plt.savefig('results/ppl_species_stacked_area.pdf', bbox_inches='tight')
    print("\nSaved: results/ppl_species_stacked_area.png")
    print("Saved: results/ppl_species_stacked_area.pdf")
    
    plt.show()


if __name__ == "__main__":
    # 如果已有合并数据则直接读取
    combined_csv = "results/all_species_memory_gain.csv"
    
    if Path(combined_csv).exists():
        print(f"Loading existing data from {combined_csv}")
        df = pd.read_csv(combined_csv)
    else:
        # 收集所有物种数据
        df = run_eval_and_collect()
        if df is not None:
            df.to_csv(combined_csv, index=False)
            print(f"Saved combined data to {combined_csv}")
    
    if df is not None and not df.empty:
        print(f"\nTotal birds: {len(df)}")
        print(f"Species: {df['species'].value_counts().to_dict()}")
        create_stacked_area_chart(df)
    else:
        print("No data available!")
