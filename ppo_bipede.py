import argparse
import gymnasium as gym
import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv
import os


defaultS = {
    'w_fwd': 3.0,
    'w_upright': 5.0,
    'k_upright': 5.0,
    'w_smooth': 0.1,
    'w_energy': 0.001,
    'w_height': 2.0,
    'target_height': 0.6,
    'sliding_penalty': 5.0,
    'sliding_forward_thresh': 0.01,
    'sliding_action_thresh': 0.5,
    'min_vertical_movement': 1e-3,
    'stagnation_penalty': 5.0,
    'stagnation_threshold': 50,
    'min_movement': 1e-3,
    # Novos parâmetros para comportamento mais humanóide
    'w_posture': 2.0,              # penalidade por torso inclinado
    'step_up_thresh': 0.005,       # limiar de subida para detectar um passo
    'r_step_base': 0.4,            # recompensa base por passo detectado
    'alternation_bonus': 0.3,      # bônus quando alterna perna do passo
    'action_smoothing_alpha': 0.6,  # alpha para low-pass das ações (suavização)
    # incentivos para uso dos joelhos
    'w_knee': 0.5,
    'knee_min_activation': 0.2,
}




class ShapedBipedalWrapper(gym.Wrapper):
    """Wrapper que adiciona shaping reward para andar de forma mais "humana".

    Componentes: forward, upright, height, smoothness, energy, sliding, stagnation.
    """

    def __init__(self, env, **kwargs):
        super().__init__(env)
        cfg = {**defaultS, **kwargs}

        # basic weights
        self.w_fwd = cfg['w_fwd']
        self.w_upright = cfg['w_upright']
        self.k_upright = cfg['k_upright']
        self.w_smooth = cfg['w_smooth']
        self.w_energy = cfg['w_energy']
        self.w_height = cfg['w_height']
        self.target_height = cfg['target_height']
        self.sliding_penalty = cfg['sliding_penalty']
        self.sliding_forward_thresh = cfg['sliding_forward_thresh']
        self.sliding_action_thresh = cfg['sliding_action_thresh']
        self.min_vertical_movement = cfg['min_vertical_movement']
        self.stagnation_penalty = cfg['stagnation_penalty']
        self.stagnation_threshold = cfg['stagnation_threshold']
        self.min_movement = cfg['min_movement']

        # state trackers
        self.prev_action = np.zeros(self.env.action_space.shape, dtype=np.float32)
        self.prev_x = 0.0
        self.prev_y = 0.0
        self.stagnation_steps = 0
        self.prev_dy = 0.0
        self.prev_step_leg = None
        self.step_count = 0
        # track last contact x position for each leg to compute step length
        self.last_contact_pos = {'left': None, 'right': None}

        # humanizing params
        self.w_posture = cfg.get('w_posture', 2.0)
        self.step_up_thresh = cfg.get('step_up_thresh', 0.005)
        self.r_step_base = cfg.get('r_step_base', 0.4)
        self.alternation_bonus = cfg.get('alternation_bonus', 0.3)
        self.action_smoothing_alpha = cfg.get('action_smoothing_alpha', 0.6)

        # knee incentives
        self.w_knee = cfg.get('w_knee', 0.5)
        self.knee_min_activation = cfg.get('knee_min_activation', 0.2)

        # V-stance / step length params
        self.hip_open_thresh = cfg.get('hip_open_thresh', 0.6)
        self.v_stance_penalty = cfg.get('v_stance_penalty', 1.0)
        self.min_step_len = cfg.get('min_step_len', 0.01)
        self.max_step_len = cfg.get('max_step_len', 0.5)
        # penalty scale for repeated same-leg stepping
        self.same_leg_repeat_penalty = cfg.get('same_leg_repeat_penalty', 0.5)
        # reward scaling for good step length
        self.step_length_reward_scale = cfg.get('step_length_reward_scale', 1.0)

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        try:
            self.prev_x = float(self.env.unwrapped.hull.position.x)
            self.prev_y = float(self.env.unwrapped.hull.position.y)
        except Exception:
            self.prev_x = float(obs[0]) if len(obs) > 0 else 0.0
            self.prev_y = float(obs[1]) if len(obs) > 1 else 0.0
        self.prev_action = np.zeros(self.env.action_space.shape, dtype=np.float32)
        self.stagnation_steps = 0
        return obs, info

    def step(self, action):
        # Smooth the incoming action to produce more human-like motion
        alpha = float(self.action_smoothing_alpha)
        smoothed_action = alpha * self.prev_action + (1.0 - alpha) * action

        # Execute smoothed action in environment
        obs, reward, terminated, truncated, info = self.env.step(smoothed_action)

        try:
            curr_x = float(self.env.unwrapped.hull.position.x)
            curr_y = float(self.env.unwrapped.hull.position.y)
        except Exception:
            curr_x = float(obs[0]) if len(obs) > 0 else 0.0
            curr_y = float(obs[1]) if len(obs) > 1 else 0.0

        dx = curr_x - self.prev_x
        dy = curr_y - self.prev_y
        self.prev_x = curr_x
        self.prev_y = curr_y

        r_fwd = self.w_fwd * max(0.0, dx)

        try:
            angle = float(self.env.unwrapped.hull.angle)
        except Exception:
            angle = 0.0
        r_upright = self.w_upright * np.exp(-self.k_upright * abs(angle))

        # postura (penaliza grandes inclinações)
        r_posture = -self.w_posture * abs(angle)

        r_height = self.w_height * (curr_y - self.target_height)
        # smoothness and energy penalties use smoothed_action
        r_smooth = -self.w_smooth * np.sum((smoothed_action - self.prev_action) ** 2)
        r_energy = -self.w_energy * np.sum(smoothed_action ** 2)

        # step detection (proxy usando variação vertical)
        r_step = 0.0
        if dy > self.step_up_thresh and self.prev_dy <= 0:
            # detected upward movement -> consider as step
            self.step_count += 1
            r_step += self.r_step_base

            # guess which leg produced the step by comparing halves of action
            try:
                left_sum = np.sum(smoothed_action[:len(smoothed_action)//2])
                right_sum = np.sum(smoothed_action[len(smoothed_action)//2:])
                leg = 'left' if left_sum > right_sum else 'right'
            except Exception:
                leg = None

            if leg is not None and self.prev_step_leg is not None and leg != self.prev_step_leg:
                r_step += self.alternation_bonus
            if leg is not None:
                # compute step length since last contact of this leg (proxy using hull x)
                last_pos = self.last_contact_pos.get(leg)
                if last_pos is not None:
                    step_len = curr_x - last_pos
                    # reward when step length within reasonable human-like bounds
                    if step_len >= self.min_step_len and step_len <= self.max_step_len:
                        r_step += self.step_length_reward_scale * min(1.0, step_len / max(self.min_step_len, 1e-6))
                    else:
                        # penalize too short or too long steps
                        if step_len < self.min_step_len:
                            r_step -= (self.min_step_len - step_len) * (self.r_step_base + 1.0)
                        else:
                            r_step -= (step_len - self.max_step_len) * 2.0
                    # penalize repeated same-leg steps
                    if self.prev_step_leg == leg:
                        r_step -= self.same_leg_repeat_penalty
                # update last contact position for this leg
                self.last_contact_pos[leg] = curr_x
                self.prev_step_leg = leg

        # update previous vertical delta
        self.prev_dy = dy

        shaped_reward = reward + r_fwd + r_upright + r_posture + r_height + r_smooth + r_energy + r_step

        # knee activation proxy reward: encourage knee actuator usage during detected steps
        r_knee = 0.0
        try:
            a = smoothed_action
            if len(a) >= 4:
                knee_actions = [abs(a[1]), abs(a[3])]
            elif len(a) >= 2:
                knee_actions = [abs(a[1]), abs(a[-1])]
            else:
                knee_actions = []
            if knee_actions and r_step > 0:
                avg_knee = float(np.mean(knee_actions))
                if avg_knee > self.knee_min_activation:
                    r_knee = self.w_knee * (avg_knee - self.knee_min_activation)
                else:
                    # penalize when a detected step occurs but knees are not sufficiently used
                    shaped_reward -= self.w_knee * (self.knee_min_activation - avg_knee) * 1.5
        except Exception:
            r_knee = 0.0

        shaped_reward = shaped_reward + r_knee

        # V-stance detection (proxy via hip actions). Penalize when both hips are strongly opened in same direction
        try:
            if len(smoothed_action) >= 4:
                hip_left = smoothed_action[0]
                hip_right = smoothed_action[2]
                if abs(hip_left) > self.hip_open_thresh and abs(hip_right) > self.hip_open_thresh:
                    # if signs are similar, legs commonly splay (V) - penalize
                    if np.sign(hip_left) == np.sign(hip_right):
                        shaped_reward -= self.v_stance_penalty * (abs(hip_left) + abs(hip_right)) * 0.5
        except Exception:
            pass

        # asymmetry penalty: large torque/action difference between left and right
        try:
            if len(smoothed_action) >= 4:
                left_sum = np.sum(np.abs(smoothed_action[:len(smoothed_action)//2]))
                right_sum = np.sum(np.abs(smoothed_action[len(smoothed_action)//2:]))
                asym = abs(left_sum - right_sum)
                shaped_reward -= 0.2 * asym
        except Exception:
            pass

        moved = abs(dx) > self.min_movement
        if not moved:
            self.stagnation_steps += 1
        else:
            self.stagnation_steps = 0

        if self.stagnation_steps >= self.stagnation_threshold:
            shaped_reward -= self.stagnation_penalty
            terminated = True

        if abs(dy) < self.min_vertical_movement and dx > self.sliding_forward_thresh and np.sum(np.abs(smoothed_action)) < self.sliding_action_thresh:
            shaped_reward -= self.sliding_penalty

        # sanitize reward to avoid NaNs/Infs propagating into the learner
        try:
            shaped_reward = float(np.nan_to_num(shaped_reward, nan=0.0, posinf=1e6, neginf=-1e6))
            shaped_reward = float(np.clip(shaped_reward, -1000.0, 1000.0))
        except Exception:
            shaped_reward = 0.0

        # store smoothed_action for next step
        self.prev_action = smoothed_action.copy()

        return obs, shaped_reward, terminated, truncated, info


def train(args):
    env_id = 'BipedalWalker-v3'
    render_mode = None
    if args.visual:
        render_mode = "human"
    else:
        render_mode = None


    def make_env():
        e = gym.make(env_id, render_mode=None)
        e = ShapedBipedalWrapper(e,
                                 w_fwd=args.w_fwd,
                                 w_upright=args.w_upright,
                                 k_upright=args.k_upright,
                                 w_smooth=args.w_smooth,
                                 w_energy=args.w_energy,
                                 w_height=args.w_height,
                                 target_height=args.target_height,
                                 sliding_penalty=args.sliding_penalty,
                                 sliding_forward_thresh=args.sliding_forward_thresh,
                                 sliding_action_thresh=args.sliding_action_thresh,
                                 min_vertical_movement=args.min_vertical_movement,
                                 w_knee=args.w_knee,
                                 knee_min_activation=args.knee_min_activation,
                                 stagnation_penalty=args.stagnation_penalty,
                                 stagnation_threshold=args.stagnation_threshold,
                                 min_movement=args.min_movement)
        return e

    vec_env = DummyVecEnv([make_env])
    # Se já existe um modelo salvo em args.outdir, carregamos e continuamos o treino
    os.makedirs(args.outdir, exist_ok=True)
    model_path = os.path.join(args.outdir, 'ppo_bipede.zip')

    # resolve device: 'auto' -> cuda if available else cpu
    device_arg = getattr(args, 'device', 'auto')
    if device_arg == 'auto':
        device_str = 'cuda' if torch.cuda.is_available() else 'cpu'
    else:
        device_str = device_arg

    if os.path.exists(model_path):
        print(f"Encontrado modelo salvo em {model_path} — carregando e retomando treino (device={device_str}).")
        model = PPO.load(model_path, device=device_str)
        # if user requested a different learning rate, update the optimizer and model attribute
        try:
            new_lr = float(getattr(args, 'learning_rate', None))
            if new_lr is not None:
                # update model attribute (SB3 uses learning_rate as attribute)
                try:
                    model.learning_rate = new_lr
                except Exception:
                    pass
                # update optimizer param groups
                try:
                    for pg in model.optimizer.param_groups:
                        pg['lr'] = new_lr
                    print(f"Updated loaded model optimizer learning rate to {new_lr}")
                except Exception:
                    pass
        except Exception:
            pass
        # Quando carregamos, precisamos associar o novo env antes de continuar o treinamento
        model.set_env(vec_env)
        # try to update algorithm hyperparameters if provided
        try:
            if hasattr(args, 'clip_range') and args.clip_range is not None:
                try:
                    model.clip_range = args.clip_range
                except Exception:
                    pass
        except Exception:
            pass
    else:
        print(f"Nenhum modelo salvo encontrado — criando modelo novo (device={device_str}).")
        model = PPO('MlpPolicy', vec_env, verbose=1, tensorboard_log=args.logdir, device=device_str, learning_rate=args.learning_rate, clip_range=args.clip_range, max_grad_norm=args.max_grad_norm)

    model.learn(total_timesteps=args.timesteps)
    model.save(model_path)
    print(f"Modelo salvo em: {model_path}")

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--timesteps', type=int, default=200000)
    p.add_argument('--outdir', type=str, default='models')
    p.add_argument('--logdir', type=str, default=None)
    p.add_argument('--w_fwd', type=float, default=defaultS['w_fwd'])
    p.add_argument('--w_upright', type=float, default=defaultS['w_upright'])
    p.add_argument('--k_upright', type=float, default=defaultS['k_upright'])
    p.add_argument('--w_smooth', type=float, default=defaultS['w_smooth'])
    p.add_argument('--w_energy', type=float, default=defaultS['w_energy'])
    p.add_argument('--w_height', type=float, default=defaultS['w_height'])
    p.add_argument('--target_height', type=float, default=defaultS['target_height'])
    p.add_argument('--sliding_penalty', type=float, default=defaultS['sliding_penalty'])
    p.add_argument('--sliding_forward_thresh', type=float, default=defaultS['sliding_forward_thresh'])
    p.add_argument('--sliding_action_thresh', type=float, default=defaultS['sliding_action_thresh'])
    p.add_argument('--min_vertical_movement', type=float, default=defaultS['min_vertical_movement'])
    p.add_argument('--w_posture', type=float, default=defaultS['w_posture'])
    p.add_argument('--step_up_thresh', type=float, default=defaultS['step_up_thresh'])
    p.add_argument('--r_step_base', type=float, default=defaultS['r_step_base'])
    p.add_argument('--alternation_bonus', type=float, default=defaultS['alternation_bonus'])
    p.add_argument('--action_smoothing_alpha', type=float, default=defaultS['action_smoothing_alpha'])
    p.add_argument('--w_knee', type=float, default=defaultS['w_knee'])
    p.add_argument('--knee_min_activation', type=float, default=defaultS['knee_min_activation'])
    p.add_argument('--stagnation_penalty', type=float, default=defaultS['stagnation_penalty'])
    p.add_argument('--stagnation_threshold', type=int, default=defaultS['stagnation_threshold'])
    p.add_argument('--min_movement', type=float, default=defaultS['min_movement'])
    p.add_argument('--device', type=str, default='auto', help="device to run on: 'auto'|'cpu'|'cuda'")
    p.add_argument('--learning_rate', type=float, default=0.5, help='learning rate for PPO optimizer')
    p.add_argument('--visual', type=bool, default=False, help='whether to use visual observations')
    p.add_argument('--max_grad_norm', type=float, default=0.5, help='max grad norm for PPO')
    p.add_argument('--clip_range', type=float, default=0.2, help='clip range for PPO')
    return p.parse_args()


if __name__ == '__main__':
    args = parse_args()
    # Para execução simples: treina e salva
    train(args)
