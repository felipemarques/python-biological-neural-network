import gymnasium as gym
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import random
import math
import time
import json
from collections import namedtuple, deque

# --- 1. O AMBIENTE ---
# Vamos usar o CartPole

#adicione o render_mode="human" para ver o ambiente com uma janela gráfica
env = gym.make("CartPole-v1" ,render_mode="human")

# --- 2. CONFIGURAÇÕES (Hiperparâmetros) ---
# Ajustados para forçar MUITA exploração (arriscar bem mais)
BATCH_SIZE = 128      # Quantas memórias treinar de uma vez
GAMMA = 0.99          # Fator de desconto (o quão importante é a recompensa futura)
EPS_START = 1.0       # Epsilon inicial: começa 100% aleatório
EPS_END = 0.3         # Epsilon final: mantém alta probabilidade de ação aleatória
EPS_DECAY = 20000     # Decaimento lento: demora muito a reduzir a exploração
TAU = 0.005           # Taxa de atualização da rede "alvo" (target)
LR = 1e-4             # Taxa de aprendizado (learning rate)

# Pega o número de ações e o número de observações do ambiente
n_actions = env.action_space.n
state, info = env.reset()
n_observations = len(state)

# --- 3. A "MEMÓRIA" (Replay Buffer) ---
# O agente "lembra" de coisas que aconteceram (transições)
# para treinar com elas depois. Isso estabiliza o aprendizado.
Transition = namedtuple('Transition', 
                        ('state', 'action', 'next_state', 'reward', 'done'))

class ReplayMemory(object):
    def __init__(self, capacity):
        # deque é uma lista otimizada para adicionar/remover itens
        self.memory = deque([], maxlen=capacity)

    def push(self, *args):
        """Salva uma transição"""
        self.memory.append(Transition(*args))

    def sample(self, batch_size):
        """Pega um 'batch' (lote) aleatório de memórias para treinar"""
        return random.sample(self.memory, batch_size)

    def __len__(self):
        return len(self.memory)

# --- 4. O "CÉREBRO" (A Rede Neural) ---
# Esta é a nossa rede neural (Q-Network).
# Ela recebe um ESTADO (observação) e
# retorna o "Valor-Q" (recompensa futura esperada)
# para CADA ação possível (esquerda e direita).

class QNetwork(nn.Module):
    def __init__(self, n_observations, n_actions):
        super(QNetwork, self).__init__()
        # Arquitetura simples: 3 camadas
        self.layer1 = nn.Linear(n_observations, 128)
        self.layer2 = nn.Linear(128, 128)
        self.layer3 = nn.Linear(128, n_actions)

    def forward(self, x):
        """A 'passagem pra frente' (forward pass) dos dados"""
        x = F.relu(self.layer1(x))
        x = F.relu(self.layer2(x))
        return self.layer3(x)

# --- 5. O AGENTE (O "Eu" que aprende) ---

# Criando as duas redes neurais:
# policy_net: A rede principal que toma decisões e é treinada
# target_net: Uma cópia da 'policy_net' que é atualizada devagar.
#             Isso dá "estabilidade" ao treino.
policy_net = QNetwork(n_observations, n_actions)
target_net = QNetwork(n_observations, n_actions)
target_net.load_state_dict(policy_net.state_dict()) # Copia os pesos

# O otimizador (Adam) é o que ajusta os pesos da rede durante o treino
optimizer = optim.AdamW(policy_net.parameters(), lr=LR, amsgrad=True)

# Cria a memória com capacidade para 10.000 transições
memory = ReplayMemory(10000)

steps_done = 0

def select_action(state):
    """
    Escolhe uma ação usando a estratégia "Epsilon-Greedy".
    - Com chance 'epsilon', toma uma AÇÃO ALEATÓRIA (Exploração)
    - Com chance '1-epsilon', usa a REDE NEURAL (Exploitation)
    """
    global steps_done
    sample = random.random()
    
    # Epsilon diminui com o tempo (começa explorando muito, termina explorando pouco)
    eps_threshold = EPS_END + (EPS_START - EPS_END) * \
        math.exp(-1. * steps_done / EPS_DECAY)
    
    steps_done += 1
    
    if sample > eps_threshold:
        # USA A REDE NEURAL:
        with torch.no_grad(): # Desliga o cálculo de gradientes (é só uma consulta)
            # state.unsqueeze(0) adiciona uma dimensão de "batch"
            # .max(1) pega a ação com o maior valor-Q
            # .view(1, 1) formata para o formato correto
            return policy_net(state).max(1)[1].view(1, 1)
    else:
        # AÇÃO ALEATÓRIA:
        # env.action_space.sample() pega 0 ou 1 aleatoriamente
        return torch.tensor([[env.action_space.sample()]], dtype=torch.long)


def optimize_model():
    """
    Esta é a função de APRENDIZADO.
    Ela pega um lote de memórias e treina a 'policy_net'.
    """
    if len(memory) < BATCH_SIZE:
        return # Não treina se a memória não tiver o mínimo
    
    # 1. Pega um lote de transições da memória
    transitions = memory.sample(BATCH_SIZE)
    # Converte o lote de transições para tensores PyTorch
    batch = Transition(*zip(*transitions))

    # 2. Prepara os dados do lote
    non_final_mask = torch.tensor(tuple(map(lambda s: s is not None,
                                          batch.next_state)), dtype=torch.bool)
    non_final_next_states = torch.cat([s for s in batch.next_state
                                                if s is not None])
    state_batch = torch.cat(batch.state)
    action_batch = torch.cat(batch.action)
    reward_batch = torch.cat(batch.reward)
    done_batch = torch.cat(batch.done)

    # 3. CÁLCULO-CHAVE (1):
    # Calcula Q(s, a): O valor que a rede 'policy_net' ACHOU
    # que a ação tomada (action_batch) valia.
    # .gather(1, action_batch) seleciona o valor-Q
    # da ação específica que foi tomada.
    state_action_values = policy_net(state_batch).gather(1, action_batch)

    # 4. CÁLCULO-CHAVE (2):
    # Calcula V(s'): O valor MÁXIMO do próximo estado,
    # segundo a rede 'target_net' (a rede estável).
    # Isso é o "alvo" que queremos que nossa 'policy_net' aprenda.
    next_state_values = torch.zeros(BATCH_SIZE)
    with torch.no_grad():
        next_state_values[non_final_mask] = target_net(non_final_next_states).max(1)[0]
    
    # 5. CÁLCULO-CHAVE (3):
    # Calcula o Valor-Q Esperado (o "gabarito" do treino):
    # expected_value = recompensa + (gamma * valor_do_proximo_estado)
    # (Se o episódio terminou (done=True), o valor futuro é 0)
    expected_state_action_values = (next_state_values * GAMMA) * (1 - done_batch) + reward_batch


    # 6. CALCULA O ERRO (Loss)
    # Compara o que a rede 'achou' (state_action_values)
    # com o que ela 'deveria achar' (expected_state_action_values)
    criterion = nn.SmoothL1Loss()
    loss = criterion(state_action_values, expected_state_action_values.unsqueeze(1))

    # 7. ATUALIZA A REDE (Backpropagation)
    optimizer.zero_grad() # Zera os gradientes
    loss.backward()       # Calcula os novos gradientes
    torch.nn.utils.clip_grad_value_(policy_net.parameters(), 100) # Evita "explosão" de gradientes
    optimizer.step()      # Aplica a atualização nos pesos da rede


# --- 6. O LOOP DE TREINAMENTO ---

print("Iniciando treinamento... (observe a janela do CartPole)")

num_episodes = 600
total_rewards = deque(maxlen=100) # Guarda as recompensas dos últimos 100 episódios
todas_as_recompensas = []

for i_episode in range(num_episodes):
    # Reseta o ambiente para um novo episódio
    state, info = env.reset()
    state = torch.tensor(state, dtype=torch.float32).unsqueeze(0)
    
    episode_reward = 0

    for t in range(1000): # Limite de 1000 passos por episódio

        # 1. Agente escolhe a ação
        action = select_action(state)
        
        # 2. Ambiente executa a ação e retorna o resultado
        observation, reward, terminated, truncated, _ = env.step(action.item())
        episode_reward += reward
        
        # Converte os resultados para tensores
        reward = torch.tensor([reward])
        done = terminated or truncated
        done_tensor = torch.tensor([float(done)]) # Converte True/False para 1.0/0.0

        if terminated:
            next_state = None # Se "morreu", não há próximo estado
        else:
            next_state = torch.tensor(observation, dtype=torch.float32).unsqueeze(0)

        # 3. Guarda a transição na "Memória"
        memory.push(state, action, next_state, reward, done_tensor)

        # Atualiza o estado atual
        state = next_state

        # 4. Executa um passo de otimização (aprendizado)
        optimize_model()

        # 5. Atualiza a 'target_net' (rede alvo) aos poucos
        # Isso copia os pesos da 'policy_net' para a 'target_net'
        target_net_state_dict = target_net.state_dict()
        policy_net_state_dict = policy_net.state_dict()
        for key in policy_net_state_dict:
            target_net_state_dict[key] = policy_net_state_dict[key]*TAU + target_net_state_dict[key]*(1-TAU)
        target_net.load_state_dict(target_net_state_dict)

        if done:
            break
            
    # Guarda e imprime o resultado do episódio
    total_rewards.append(episode_reward)
    todas_as_recompensas.append(episode_reward)
    media_recompensas = sum(total_rewards) / len(total_rewards)
    
    print(f"Episódio {i_episode+1}/{num_episodes} | Recompensa: {episode_reward:5.0f} | Média (100): {media_recompensas:5.1f}")

    # Critério de "resolvido"
    if media_recompensas >= 475.0:
        print(f"\nProblema resolvido em {i_episode+1} episódios com média {media_recompensas:.1f}!")
        break

# --- FIM DO LOOP DE TREINAMENTO ---

print("Treinamento concluído.")

# --- SALVANDO TUDO ---

# 1. Salva o "cérebro" (modelo .pth)
print("Salvando o 'cérebro' treinado...")
torch.save(policy_net.state_dict(), 'cartpole_dqn_modelo.pth')
print("Modelo salvo com sucesso em 'cartpole_dqn_modelo.pth'")

# 2. Salva os resultados (métricas .json)
print("Salvando resultados (recompensas) em JSON...")
with open('cartpole_dqn_resultados.json', 'w') as f:
    json.dump(todas_as_recompensas, f)
print("Resultados salvos em 'cartpole_dqn_resultados.json'")

# 3. Fecha o ambiente
env.close()
