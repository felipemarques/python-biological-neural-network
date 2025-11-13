import gymnasium as gym
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import os
import time
import random
from copy import deepcopy

# Optional: visualização de "ghosts" com matplotlib (fallback para render do Gym)
try:
    import matplotlib.pyplot as plt
    import matplotlib.animation as animation
    HAS_MPL = True
except Exception:
    HAS_MPL = False

assert torch.cuda.is_available(), "CUDA não disponível. Instale PyTorch com suporte a CUDA ou habilite a GPU."
DEVICE = torch.device("cuda")
torch.backends.cudnn.benchmark = True  # ajuda em MLPs estáveis

# --- 1. HIPERPARÂMETROS DA EVOLUÇÃO ---
POPULATION_SIZE = 100     # Quantos agentes por geração
ELITE_SIZE = 10           # Quantos dos "melhores" passam direto (10% da pop)
MUTATION_RATE = 0.05      # 5% de chance de um peso sofrer mutação
MUTATION_STRENGTH = 0.1   # O quão forte é a mutação (ex: peso += 0.1)
N_GENERATIONS = 1000       # Quantas gerações vamos treinar
SAVE_FILE = 'bipede_elite.pth' # Onde salvar o "DNA" da elite

# --- RECOMPENSAS ADICIONAIS (SHAPING) ---
# Bônus aplicado proporcional à distância avançada no eixo X (quando disponível)
FORWARD_REWARD_WEIGHT = 10.0
# Se o agente ficar praticamente sem movimento por muitos passos, aplica-se
# uma penalidade e encerra o episódio cedo para evitar agentes "parados".
STAGNATION_PENALTY = 5.0
STAGNATION_THRESHOLD = 50   # passos sem progresso para considerar "travado"
MIN_MOVEMENT = 1e-3         # limiar de movimento considerado significativo

# --- 2. O "CÉREBRO" (A Rede Neural) ---
# Esta é a nossa rede. Ela será o "DNA" de cada agente.
# Ela recebe 24 observações e retorna 4 ações (força nos motores).

class Agent(nn.Module):
    def __init__(self, n_observations, n_actions):
        super(Agent, self).__init__()
        self.fc1 = nn.Linear(n_observations, 128)
        self.fc2 = nn.Linear(128, 128)
        self.fc3 = nn.Linear(128, n_actions)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        # Usamos 'tanh' para garantir que a saída (ação)
        # esteja sempre entre -1.0 e 1.0, como o ambiente exige.
        x = torch.tanh(self.fc3(x)) 
        return x

# --- 3. O AMBIENTE (para avaliação rápida) ---
# Criamos UM ambiente que será reutilizado para testar todos os 100 agentes.
#adicione o render_mode="human" para ver o ambiente com uma janela gráfica

render_mode = "human" # human or None

eval_env = gym.make("BipedalWalker-v3", render_mode=render_mode)
n_observations = eval_env.observation_space.shape[0] # 24
n_actions = eval_env.action_space.shape[0]      # 4

# --- 4. FUNÇÕES DO ALGORITMO GENÉTICO ---

def calculate_fitness(agent):
    """
    Roda um episódio completo no ambiente (sem visualização)
    e retorna a recompensa total (fitness) que o agente conseguiu.
    """
    total_reward = 0.0
    # Usamos o 'eval_env' global
    state, info = eval_env.reset()
    done = False

    # Tenta obter a posição X inicial do 'hull' (corpo principal)
    try:
        env_unwrapped = eval_env.unwrapped
        # Alguns wrappers não expõem hull — usamos try/except
        prev_x = float(env_unwrapped.hull.position.x)
    except Exception:
        env_unwrapped = None
        prev_x = None

    stagnation_steps = 0

    while not done:
        # 1. Converte o estado (numpy) para tensor (torch)
        state_tensor = torch.tensor(state, dtype=torch.float32, device=DEVICE).unsqueeze(0)

        # 2. Pede a ação ao agente (sem calcular gradientes)
        with torch.no_grad():
            action_tensor = agent(state_tensor)

        # 3. Converte a ação (tensor) de volta para numpy
        action = action_tensor.squeeze(0).detach().cpu().numpy()

        # 4. Executa a ação no ambiente
        state, reward, terminated, truncated, _ = eval_env.step(action)

        # Recompensa base do ambiente
        total_reward += reward

        # --- Recompensa adicional por avanço no eixo X ---
        forward_bonus = 0.0
        try:
            if env_unwrapped is not None and hasattr(env_unwrapped, 'hull'):
                curr_x = float(env_unwrapped.hull.position.x)
                dx = curr_x - prev_x
                prev_x = curr_x
                if dx > 0:
                    forward_bonus = FORWARD_REWARD_WEIGHT * dx
            else:
                # Fallback: usa aproximação pela observação (state).
                # Observação 0 e 1 são tipicamente posições/velocidades —
                # usamos mudança no primeiro componente como proxy.
                if prev_x is None:
                    prev_x = float(state[0])
                    dx = 0.0
                else:
                    curr_x_proxy = float(state[0])
                    dx = curr_x_proxy - prev_x
                    prev_x = curr_x_proxy
                    if dx > 0:
                        forward_bonus = FORWARD_REWARD_WEIGHT * dx
        except Exception:
            forward_bonus = 0.0

        total_reward += forward_bonus

        # --- Detecção de estagnação (quando não há movimento significativo) ---
        moved = False
        try:
            # Se temos dx acima do mínimo, consideramos que houve movimento
            if 'dx' in locals() and abs(dx) > MIN_MOVEMENT:
                moved = True
        except Exception:
            moved = True

        if not moved:
            stagnation_steps += 1
        else:
            stagnation_steps = 0

        if stagnation_steps >= STAGNATION_THRESHOLD:
            # Penaliza e encerra o episódio cedo
            total_reward -= STAGNATION_PENALTY
            done = True

        done = done or terminated or truncated

    return total_reward

def crossover(parent1, parent2):
    """
    Cria um "filho" misturando o "DNA" (pesos da rede) de dois pais.
    Usamos uma média simples dos pesos.
    """
    child = Agent(n_observations, n_actions).to(DEVICE)
    p1_dict = parent1.state_dict()
    p2_dict = parent2.state_dict()
    child_dict = child.state_dict()

    for key in p1_dict:
        # O peso do filho é a média dos pesos dos pais
        child_dict[key] = (p1_dict[key] + p2_dict[key]) / 2.0
            
    child.load_state_dict(child_dict)
    return child

def mutate(agent):
    mutated_agent = deepcopy(agent)
    mutated_sd = mutated_agent.state_dict()
    for k, tensor in mutated_sd.items():
        if 'weight' in k or 'bias' in k:
            mask = (torch.rand_like(tensor) < MUTATION_RATE)
            mutations = torch.randn_like(tensor) * MUTATION_STRENGTH
            tensor[mask] = tensor[mask] + mutations[mask]
            mutated_sd[k] = tensor
    mutated_agent.load_state_dict(mutated_sd)
    return mutated_agent


# --- 5. FUNÇÃO DE VISUALIZAÇÃO ---

def show_best_agent(agent):
    """
    Mostra uma simulação do melhor agente (o campeão da geração)
    em modo 'human' para podermos assistir.
    """
    print("--- Mostrando o campeão da geração ---")
    # Mantemos o comportamento antigo quando matplotlib não estiver disponível
    vis_env = None
    if not HAS_MPL:
        # Cria um novo ambiente, AGORA com render_mode="human"
        vis_env = gym.make("BipedalWalker-v3", render_mode="human")
        state, info = vis_env.reset()
        done = False
        total_reward = 0

        while not done:
            state_tensor = torch.tensor(state, dtype=torch.float32, device=DEVICE).unsqueeze(0)
            with torch.no_grad():
                action_tensor = agent(state_tensor)
            action = action_tensor.squeeze(0).detach().cpu().numpy()

            state, reward, terminated, truncated, _ = vis_env.step(action)
            total_reward += reward
            done = terminated or truncated
            time.sleep(0.01) # Pausa para conseguirmos assistir

        print(f"--- Recompensa do Campeão: {total_reward:.2f} ---")
        vis_env.close()
    else:
        # Quando há matplotlib, fazemos uma animação simples das posições X/Y
        # do hull do agente. Isso permite sobrepor "ghosts" (se gravados
        # externamente) em outra função; aqui apenas mostramos o agente.
        traj = record_trajectory(agent)
        xs = [p[0] for p in traj]
        ys = [p[1] for p in traj]

        fig, ax = plt.subplots()
        ln, = plt.plot([], [], 'o-', lw=2)
        ax.set_xlim(min(xs) - 1, max(xs) + 1)
        ax.set_ylim(min(ys) - 1, max(ys) + 1)

        def init():
            ln.set_data([], [])
            return (ln,)

        def update(frame):
            ln.set_data(xs[:frame+1], ys[:frame+1])
            return (ln,)

        ani = animation.FuncAnimation(fig, update, frames=len(xs), init_func=init,
                                      blit=True, interval=20)
        plt.title('Trajetória do Campeão')
        plt.show()


def record_trajectory(agent, seed=42, max_steps=2000):
    """Roda o agente em um ambiente sem render e registra (x,y) do hull por passo.

    Retorna lista de (x,y) tuples.
    """
    env = gym.make("BipedalWalker-v3", render_mode=None)
    try:
        state, info = env.reset(seed=seed)
    except TypeError:
        state, info = env.reset()

    traj = []
    done = False
    steps = 0

    # tenta pegar posição inicial
    try:
        unwrapped = env.unwrapped
        x = float(unwrapped.hull.position.x)
        y = float(unwrapped.hull.position.y)
    except Exception:
        x = float(state[0]) if len(state) > 0 else 0.0
        y = float(state[1]) if len(state) > 1 else 0.0

    traj.append((x, y))

    while not done and steps < max_steps:
        state_tensor = torch.tensor(state, dtype=torch.float32).unsqueeze(0)
        with torch.no_grad():
            action_tensor = agent(state_tensor)
        action = action_tensor.squeeze(0).numpy()

        state, reward, terminated, truncated, _ = env.step(action)

        try:
            x = float(env.unwrapped.hull.position.x)
            y = float(env.unwrapped.hull.position.y)
        except Exception:
            x = float(state[0]) if len(state) > 0 else 0.0
            y = float(state[1]) if len(state) > 1 else 0.0

        traj.append((x, y))
        done = terminated or truncated
        steps += 1

    env.close()
    return traj


def show_with_ghosts(main_agent, ghost_agents, seed=42, max_steps=2000):
    """Grava trajetórias do agente principal e dos ghosts (mesmo seed) e mostra
    uma animação sobreposta usando matplotlib. Ghosts aparecem com alpha baixa.
    """
    if not HAS_MPL:
        print("Matplotlib não disponível — mostrando apenas o agente principal.")
        show_best_agent(main_agent)
        return

    all_agents = [main_agent] + ghost_agents
    trajs = [record_trajectory(a, seed=seed, max_steps=max_steps) for a in all_agents]

    # Normaliza comprimento
    max_len = max(len(t) for t in trajs)
    for t in trajs:
        if len(t) < max_len:
            t.extend([t[-1]] * (max_len - len(t)))

    xs_list = [[p[0] for p in t] for t in trajs]
    ys_list = [[p[1] for p in t] for t in trajs]

    fig, ax = plt.subplots()
    colors = ['red'] + ['blue'] * (len(all_agents) - 1)
    lines = [ax.plot([], [], 'o-', color=colors[i], lw=2, alpha=(1.0 if i==0 else 0.4))[0]
             for i in range(len(all_agents))]

    all_x = [x for xs in xs_list for x in xs]
    all_y = [y for ys in ys_list for y in ys]
    ax.set_xlim(min(all_x) - 1, max(all_x) + 1)
    ax.set_ylim(min(all_y) - 1, max(all_y) + 1)

    def init():
        for ln in lines:
            ln.set_data([], [])
        return tuple(lines)

    def update(frame):
        for i, ln in enumerate(lines):
            ln.set_data(xs_list[i][:frame+1], ys_list[i][:frame+1])
        return tuple(lines)

    ani = animation.FuncAnimation(fig, update, frames=max_len, init_func=init,
                                  blit=True, interval=20)
    plt.title('Campeão (vermelho) com Ghosts (azul)')
    plt.show()

# --- 6. O LOOP PRINCIPAL (MAIN) ---

def main():
    
    # --- CARREGAR OU CRIAR POPULAÇÃO (O "Ciclo Prolongado") ---
    population = []
    
    if os.path.exists(SAVE_FILE):
        print(f"Carregando 'elite' salva de '{SAVE_FILE}'...")
        # Carrega a lista de 'state_dicts' dos 10 melhores
        loaded_elite_weights = torch.load(SAVE_FILE, map_location=DEVICE)
        
        # 1. Adiciona a elite carregada à nova população
        for weights in loaded_elite_weights:
            agent = Agent(n_observations, n_actions).to(DEVICE)
            agent.load_state_dict(weights)
            population.append(agent)
        
        # 2. Cria o resto da população (filhos da elite)
        print("Gerando nova população a partir da elite...")
        elite_agents = population[:ELITE_SIZE]
        
        while len(population) < POPULATION_SIZE:
            parent1 = random.choice(elite_agents)
            parent2 = random.choice(elite_agents)
            child = crossover(parent1, parent2)
            child = mutate(child) # Muta os filhos para criar diversidade
            population.append(child)
            
        print(f"População de {len(population)} criada a partir da elite salva.")

    else:
        # (Roda só na primeira vez)
        print("Nenhum arquivo salvo. Criando população aleatória...")
        for _ in range(POPULATION_SIZE):
            population.append(Agent(n_observations, n_actions).to(DEVICE))
        print(f"População aleatória de {len(population)} criada.")

    # --- O LOOP DE EVOLUÇÃO ---
    for gen in range(N_GENERATIONS):
        
        # 1. Avaliação (Fitness)
        # Esta é a parte lenta. Testa todos os 100 agentes.
        print(f"\n--- Geração {gen+1}/{N_GENERATIONS} ---")
        print("Avaliando fitness da população...")
        
        fitness_scores = []
        for agent in population:
            fitness = calculate_fitness(agent)
            fitness_scores.append(fitness)
        
        # 2. Seleção (Elitismo)
        # Combina os agentes e suas notas, e ordena do melhor para o pior
        pop_with_fitness = sorted(zip(population, fitness_scores), key=lambda x: x[1], reverse=True)
        
        # Pega as estatísticas
        best_agent, best_fitness = pop_with_fitness[0]
        avg_fitness = sum(fitness_scores) / len(fitness_scores)
        
        print(f"Geração {gen+1} | Melhor Fitness: {best_fitness:.2f} | Média Fitness: {avg_fitness:.2f}")

        # 3. Criar Próxima Geração
        
        # Pega a elite (os 10 melhores agentes)
        elite_agents = [agent for agent, fitness in pop_with_fitness[:ELITE_SIZE]]
        
        # --- SALVAR O "DNA" DA ELITE (O seu pedido!) ---
        # Salvamos os "pesos" (state_dict) dos 10 melhores
        elite_weights_to_save = [agent.state_dict() for agent in elite_agents]
        torch.save(elite_weights_to_save, SAVE_FILE)
        print(f"Elite da Geração {gen+1} salva em '{SAVE_FILE}'.")
        
        # Cria a nova população
        next_generation = []
        next_generation.extend(elite_agents) # Os 10 melhores passam direto
        
        # Cria os 90 "filhos"
        while len(next_generation) < POPULATION_SIZE:
            # Seleciona pais da elite
            parent1 = random.choice(elite_agents)
            parent2 = random.choice(elite_agents)
            
            # Crossover (Reprodução)
            child = crossover(parent1, parent2)
            
            # Mutação (Evolução)
            child = mutate(child)
            
            next_generation.append(child)
        
        # A nova geração substitui a antiga
        population = next_generation
        
        # 4. Visualização
        # A cada 10 gerações (ou na primeira), mostra o campeão
        if (gen + 1) % 10 == 0 or gen == 0:
            # Se tivermos matplotlib, mostramos o campeão com alguns "ghosts"
            ghost_count = min(4, len(elite_agents)-1)
            ghosts = elite_agents[1:1+ghost_count] if ghost_count > 0 else []
            # if HAS_MPL:
            #     show_with_ghosts(best_agent, ghosts, seed=gen)
            # else:
            #     show_best_agent(best_agent)
            
    # Fim do loop de gerações
    print("\nTreinamento (Evolução) concluído.")
    eval_env.close()

# --- Roda o programa ---
if __name__ == "__main__":
    main()