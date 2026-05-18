# -*- coding: utf-8 -*-
# trabalho 2 - algoritmos geneticos 2025
# analise completa de parametros do ga na funcao de rastrigin (2d)
# parametros testados: population_size, mutation_probability, elit_ratio,
#                      crossover_probability, crossover_type, selection_type

import numpy as np
import math
from geneticalgorithm2 import geneticalgorithm2 as ga
from geneticalgorithm2 import Population_initializer
import matplotlib.pyplot as plt
import pandas as pd

# funcao objetivo: rastrigin 2d
def f(X):
    dim = len(X)
    OF = 0
    for i in range(dim):
        OF += (X[i] ** 2) - 10 * math.cos(2 * math.pi * X[i]) + 10
    return OF

# limites do espaco de busca
varbound = np.array([[-5.12, 5.12]] * 2)

# parametros base (usados quando um parametro nao esta sendo variado)
BASE = {
    'max_num_iteration':       50, # numero maximo de geracoes auementado pra facilitar a visualizacao das curvas de convergencia
    'population_size':         50, 
    'mutation_probability':    0.01, # ajustado de 0.001 para valor mais comum na literatura
    'elit_ratio':              0.1,  # valor padrao recomendado pela literatura (10% da populacao)
    'crossover_probability':   0.5,  # valor padrao recomendado pela literatura (50% de chance de crossover)
    'parents_portion':         0.3,  # ajustado de 0.8 para evitar conflito com elit_ratio
    'crossover_type':          'uniform', # alterado de one_point para melhor desempenho em 2D
    'selection_type':          'roulette',
    'mutation_type':           'uniform_by_center',
    'max_iteration_without_improv': None,
}

NUM_EXPERIMENTOS = 10   # repeticoes por configuracao

# lista de experimentos a realizar
EXPERIMENTOS = [
    {
        'nome':    'population_size',
        'label':   'Tamanho da População',
        'valores': [10, 20, 50, 100, 200],
    },
    {
        'nome':    'mutation_probability',
        'label':   'Probabilidade de Mutação',
        'valores': [0.001, 0.01, 0.05, 0.1, 0.3],
    },
    {
        'nome':    'elit_ratio',
        'label':   'Taxa de Elitismo',
        'valores': [0.0, 0.05, 0.1, 0.2, 0.4],
    },
    {
        'nome':    'crossover_probability',
        'label':   'Probabilidade de Crossover',
        'valores': [0.2, 0.4, 0.6, 0.8, 1.0],
    },
    {
        'nome':    'crossover_type',
        'label':   'Tipo de Crossover',
        'valores': ['one_point', 'two_point', 'uniform', 'segment', 'shuffle'],
    },
    {
        'nome':    'selection_type',
        'label':   'Tipo de Seleção',
        'valores': ['roulette', 'linear_ranking', 'tournament', 'fully_random'],
    },
]

# funcao auxiliar: roda n experimentos e retorna curva media de convergencia
def rodar_experimentos(params: dict, n_exp: int, max_iter: int):
    model = ga(
        function=f,
        dimension=2,
        variable_type='real',
        variable_boundaries=varbound,
        algorithm_parameters=params,
    )

    simulacoes = []
    for _ in range(n_exp):
        model.run(
            no_plot=True,
            disable_progress_bar=True,
            set_function=None,
            apply_function_to_parents=False,
            start_generation={'variables': None, 'scores': None},
            studEA=True,
            mutation_indexes=None,
            init_creator=None,
            init_oppositors=None,
            duplicates_oppositor=None,
            remove_duplicates_generation_step=2,
            revolution_oppositor=None,
            revolution_after_stagnation_step=None,
            revolution_part=0,
            population_initializer=Population_initializer(
                select_best_of=1,
                local_optimization_step='never',
                local_optimizer=None,
            ),
            stop_when_reached=None,
            callbacks=None,
            middle_callbacks=[],
            time_limit_secs=None,
            save_last_generation_as=None,
            seed=None,
        )
        simulacoes.append(model.report)

    # media por geracao
    media = []
    for i in range(max_iter):
        media.append(np.mean([simulacoes[j][i] for j in range(n_exp)]))
    return media


# loop principal: testa cada parametro
all_results = {}   # {param_nome: {valor: curva_media}}
all_finals  = {}   # {param_nome: {valor: fitness_final}}

for exp in EXPERIMENTOS:
    param_nome = exp['nome']
    param_label = exp['label']
    valores = exp['valores']

    print(f"\n{'-'*65}")
    print(f"  parametro: {param_label}")
    print(f"{'-'*65}")

    all_results[param_nome] = {}
    all_finals[param_nome]  = {}

    for val in valores:
        print(f"\n  → {param_nome} = {val}")

        # monta params sobrescrevendo apenas o parametro em teste
        params = {
            'max_num_iteration':            BASE['max_num_iteration'],
            'population_size':              BASE['population_size'],
            'mutation_probability':         BASE['mutation_probability'],
            'elit_ratio':                   BASE['elit_ratio'],
            'crossover_probability':        BASE['crossover_probability'],
            'parents_portion':              BASE['parents_portion'],
            'crossover_type':               BASE['crossover_type'],
            'selection_type':               BASE['selection_type'],
            'mutation_type':                BASE['mutation_type'],
            'max_iteration_without_improv': BASE['max_iteration_without_improv'],
        }
        params[param_nome] = val

        # ajuste de seguranca: parents_portion deve ser >= elit_ratio (regra da lib)
        # e elit_ratio + parents_portion deve ser <= 1.0
        elit  = params['elit_ratio']
        pport = params['parents_portion']
        # parents_portion precisa ser pelo menos igual ao elit_ratio
        pport = max(pport, elit)
        # o total nao pode passar de 1.0 (margem de 0.05 para filhos)
        pport = min(pport, 1.0 - elit - 0.05)
        # garantia minima absoluta
        pport = max(pport, elit + 0.05)
        params['parents_portion'] = round(pport, 4)

        curva = rodar_experimentos(params, NUM_EXPERIMENTOS, BASE['max_num_iteration'])
        all_results[param_nome][val] = curva
        all_finals[param_nome][val]  = curva[-1]

        print(f"     fitness medio final: {curva[-1]:.4f}")

# plotagem: um grafico de convergencia por parametro
COLORS = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd',
          '#8c564b', '#e377c2', '#7f7f7f', '#bcbd22', '#17becf']

for exp in EXPERIMENTOS:
    param_nome  = exp['nome']
    param_label = exp['label']
    valores     = exp['valores']

    fig, ax = plt.subplots(figsize=(10, 6))
    for idx, val in enumerate(valores):
        curva = all_results[param_nome][val]
        ax.plot(range(1, BASE['max_num_iteration'] + 1), curva,
                marker='o', markersize=3, linewidth=1.8,
                color=COLORS[idx % len(COLORS)],
                label=f'{param_nome} = {val}')

    ax.set_title(f'Convergência — {param_label}', fontsize=14)
    ax.set_xlabel('Geração', fontsize=11)
    ax.set_ylabel('Fitness Médio do Melhor Indivíduo', fontsize=11)
    ax.grid(True, linestyle='--', alpha=0.5)
    ax.legend(fontsize=9)
    plt.tight_layout()
    plt.savefig(f'convergencia_{param_nome}.png', dpi=150)
    plt.show()
    print(f"  grafico salvo: convergencia_{param_nome}.png")

# tabela comparativa geral (fitness final medio)
print("\n\n" + "-"*65)
print("  tabela comparativa - fitness final medio por parametro")
print("-"*65)

rows = []
for exp in EXPERIMENTOS:
    param_nome  = exp['nome']
    param_label = exp['label']
    for val, fitness in all_finals[param_nome].items():
        rows.append({
            'Parâmetro':   param_label,
            'Valor':       str(val),
            'Fitness Final Médio': round(fitness, 4),
        })

df = pd.DataFrame(rows)
print(df.to_string(index=False))
df.to_csv('resultados_comparativos.csv', index=False, sep=';', decimal=',')
print("\ntabela salva em: resultados_comparativos.csv")

# grafico de barras: melhor valor de cada parametro
fig, axes = plt.subplots(2, 3, figsize=(18, 10))
axes = axes.flatten()

for ax_idx, exp in enumerate(EXPERIMENTOS):
    param_nome  = exp['nome']
    param_label = exp['label']
    valores     = exp['valores']

    fitnesses = [all_finals[param_nome][v] for v in valores]
    labels    = [str(v) for v in valores]

    bars = axes[ax_idx].bar(labels, fitnesses,
                            color=COLORS[:len(valores)])
    axes[ax_idx].set_title(param_label, fontsize=11)
    axes[ax_idx].set_xlabel('Valor do Parâmetro', fontsize=9)
    axes[ax_idx].set_ylabel('Fitness Final Médio', fontsize=9)
    axes[ax_idx].grid(axis='y', linestyle='--', alpha=0.5)
    axes[ax_idx].tick_params(axis='x', rotation=15)

    for bar in bars:
        yval = bar.get_height()
        axes[ax_idx].text(
            bar.get_x() + bar.get_width() / 2.0, yval,
            f'{yval:.2f}', va='bottom', ha='center', fontsize=8)

plt.suptitle('Comparativo do Fitness Final por Parâmetro', fontsize=15, y=1.01)
plt.tight_layout()
plt.savefig('comparativo_todos_parametros.png', dpi=150, bbox_inches='tight')
plt.show()
print("grafico comparativo salvo: comparativo_todos_parametros.png")
