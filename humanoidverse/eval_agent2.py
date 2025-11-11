import os
import sys
from pathlib import Path

import hydra
from hydra.utils import instantiate
from hydra.core.hydra_config import HydraConfig
from hydra.core.config_store import ConfigStore
from omegaconf import OmegaConf
from humanoidverse.utils.logging import HydraLoggerBridge
import logging
from utils.config_utils import *  # noqa: E402, F403
# import isaacgym
# add argparse arguments

from humanoidverse.utils.config_utils import *  # noqa: E402, F403
from loguru import logger

import threading
# from pynput import keyboard

def on_press(key, env):
    try:
        if key.char == 'n':
            env.next_task()
            logger.info("Moved to the next task.")
        # Force Control
       # Force Control
        if hasattr(key, 'char'):
            if key.char == '1':
                env.apply_force_tensor[:, env.left_hand_link_index, 2] += 1.0
                logger.info(f"Left hand force: {env.apply_force_tensor[:, env.left_hand_link_index, :]}")
            elif key.char == '2':
                env.apply_force_tensor[:, env.left_hand_link_index, 2] -= 1.0
                logger.info(f"Left hand force: {env.apply_force_tensor[:, env.left_hand_link_index, :]}")
            elif key.char == '3':
                env.apply_force_tensor[:, env.right_hand_link_index, 2] += 1.0
                logger.info(f"Right hand force: {env.apply_force_tensor[:, env.right_hand_link_index, :]}")
            elif key.char == '4':
                env.apply_force_tensor[:, env.right_hand_link_index, 2] -= 1.0
                logger.info(f"Right hand force: {env.apply_force_tensor[:, env.right_hand_link_index, :]}")
    except AttributeError:
        pass

def listen_for_keypress(env):
    with keyboard.Listener(on_press=lambda key: on_press(key, env)) as listener:
        listener.join()


# from humanoidverse.envs.base_task.base_task import BaseTask
# from humanoidverse.envs.base_task.omnih2o_cfg import OmniH2OCfg

@hydra.main(config_path="config", config_name="base_eval")
def main(override_config: OmegaConf):
    # logging to hydra log file
    hydra_log_path = os.path.join(HydraConfig.get().runtime.output_dir, "eval.log")
    logger.remove()
    logger.add(hydra_log_path, level="DEBUG")

    # Get log level from LOGURU_LEVEL environment variable or use INFO as default
    console_log_level = os.environ.get("LOGURU_LEVEL", "INFO").upper()
    logger.add(sys.stdout, level=console_log_level, colorize=True)

    logging.basicConfig(level=logging.DEBUG)
    logging.getLogger().addHandler(HydraLoggerBridge())

    os.chdir(hydra.utils.get_original_cwd())

    if override_config.checkpoint is not None:
        has_config = True
        checkpoint = Path(override_config.checkpoint)
        config_path = checkpoint.parent / "config.yaml"
        if not config_path.exists():
            config_path = checkpoint.parent.parent / "config.yaml"
            if not config_path.exists():
                has_config = False
                logger.error(f"Could not find config path: {config_path}")

        if has_config:
            logger.info(f"Loading training config file from {config_path}")
            with open(config_path) as file:
                train_config = OmegaConf.load(file)

            if train_config.eval_overrides is not None:
                train_config = OmegaConf.merge(
                    train_config, train_config.eval_overrides
                )

            config = OmegaConf.merge(train_config, override_config)
        else:
            config = override_config
    else:
        if override_config.eval_overrides is not None:
            config = override_config.copy()
            eval_overrides = OmegaConf.to_container(config.eval_overrides, resolve=True)
            for arg in sys.argv[1:]:
                if not arg.startswith("+"):
                    key = arg.split("=")[0]
                    if key in eval_overrides:
                        del eval_overrides[key]
            config.eval_overrides = OmegaConf.create(eval_overrides)
            config = OmegaConf.merge(config, eval_overrides)
        else:
            config = override_config
            
    simulator_type = config.simulator['_target_'].split('.')[-1]
    simulator_name = simulator_type.lower()  # Convert to lowercase for consistency
    if simulator_type == 'IsaacSim':
        from isaaclab.app import AppLauncher
        import argparse
        parser = argparse.ArgumentParser(description="Evaluate an RL agent with RSL-RL.")
        AppLauncher.add_app_launcher_args(parser)
        
        args_cli, hydra_args = parser.parse_known_args()
        sys.argv = [sys.argv[0]] + hydra_args
        args_cli.num_envs = config.num_envs
        args_cli.seed = config.seed
        args_cli.env_spacing = config.env.config.env_spacing
        args_cli.output_dir = config.output_dir
        args_cli.headless = config.headless

        
        app_launcher = AppLauncher(args_cli)
        simulation_app = app_launcher.app
    if simulator_type == 'IsaacGym':
        import isaacgym
        
    from humanoidverse.agents.base_algo.base_algo import BaseAlgo  # noqa: E402
    from humanoidverse.utils.helpers import pre_process_config
    import torch
    from humanoidverse.utils.inference_helpers import export_policy_as_jit, export_policy_as_onnx, export_policy_and_estimator_as_onnx

    pre_process_config(config)

    # use config.device if specified, otherwise use cuda if available
    if config.get("device", None):
        device = config.device
    else:
        device = "cuda:0" if torch.cuda.is_available() else "cpu"

    eval_log_dir = Path(config.eval_log_dir)
    eval_log_dir.mkdir(parents=True, exist_ok=True)

    logger.info(f"Saving eval logs to {eval_log_dir}")
    with open(eval_log_dir / "config.yaml", "w") as file:
        OmegaConf.save(config, file)

    ckpt_num = config.checkpoint.split('/')[-1].split('_')[-1].split('.')[0]
    checkpoint_name = config.checkpoint.split('/')[-2] + '_' + config.checkpoint.split('/')[-1].replace('.pt', '')  # Full checkpoint name without .pt
    logger.info(f"Checkpoint name: {checkpoint_name}")
    config.env.config.save_rendering_dir = str(checkpoint.parent / "renderings" / f"ckpt_{ckpt_num}")
    config.env.config.ckpt_dir = str(checkpoint.parent) # commented out for now, might need it back to save motion
    env = instantiate(config.env, device=device)
    
    from humanoidverse.sim_data_log import MotionLibraryDataLogger
    motion_logger = MotionLibraryDataLogger(
    save_dir=str(eval_log_dir / "sim_data_deltaa"),
    max_buffer_size=50000,
    save_interval=1000,
    episode_save_interval=1,
    fps=1.0 / env.dt,  # Use correct FPS from simulation timestep
    skip_first_episodes=env.num_envs,
    target_episodes=config.get('data_episodes', 10))
    logger.info(f"Motion logger initialized. Saving to: {eval_log_dir / 'motion_data'}")
    logger.info(f"Simulation FPS: {1.0 / env.dt:.1f}")
    # Start a thread to listen for key press
    key_listener_thread = threading.Thread(target=listen_for_keypress, args=(env,))
    key_listener_thread.daemon = True
    key_listener_thread.start()

    algo: BaseAlgo = instantiate(config.algo, env=env, device=device, log_dir=None)
    algo.setup()
    algo.load(config.checkpoint)

    EXPORT_POLICY = False
    EXPORT_ONNX = True

    checkpoint_path = str(checkpoint)

    checkpoint_dir = os.path.dirname(checkpoint_path)

    # from checkpoint path

    HV_ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    exported_policy_path = os.path.join(HV_ROOT_DIR, checkpoint_dir, 'exported')
    os.makedirs(exported_policy_path, exist_ok=True)
    exported_policy_name = checkpoint_path.split('/')[-1]
    exported_onnx_name = exported_policy_name.replace('.pt', '.onnx')

    if EXPORT_POLICY:
        export_policy_as_jit(algo.alg.actor_critic, exported_policy_path, exported_policy_name)
        logger.info('Exported policy as jit script to: ', os.path.join(exported_policy_path, exported_policy_name))
    if EXPORT_ONNX:
        example_obs_dict = algo.get_example_obs()
        export_policy_as_onnx(algo.inference_model, exported_policy_path, exported_onnx_name, example_obs_dict)
        # Jiawei: don't have a better way for conflicts now; need to comment out the following line for force control
        # export_policy_and_estimator_as_onnx(algo.inference_model, exported_policy_path, exported_onnx_name, example_obs_dict)
        logger.info(f'Exported policy as onnx to: {os.path.join(exported_policy_path, exported_onnx_name)}')

    if config.get('log_data', False) or config.get('compute_metrics', False) or config.get('log_obs', False):
        evaluate_with_motion_logging(algo, env, motion_logger, config, checkpoint_name, simulator_name)
    else:
        algo.evaluate_policy()

from rich.progress import Progress, BarColumn, TextColumn, TimeElapsedColumn, TimeRemainingColumn
from rich.console import Console
import torch

def evaluate_with_motion_logging(algo, env, motion_logger, config, checkpoint_name, simulator_name):
    """Custom evaluation function that saves data after N episodes."""
    logger.info("Starting evaluation with motion data logging...")
    logger.info(f"Will save data every {config.get('data_episodes', 10)} episodes")
    console = Console()
    progress = Progress(
        TextColumn("[bold blue]Episodes"),
        BarColumn(),
        "[progress.percentage]{task.percentage:>3.0f}%",
        "•",
        TextColumn("[bold green]{task.completed}/{task.total}"),
        "•",
        TimeElapsedColumn(),
        "•",
        TimeRemainingColumn(),
        
        console=console,
        expand=True
    )
    obs_storage, actor_obs_keys = create_actor_obs_storage(config)
    logger.info(f"Storing individual observation components: {actor_obs_keys}")
    # try:
        # 1. Set up evaluation mode (same as original)
    algo._create_eval_callbacks()
    algo._pre_evaluate_policy()
    terminate_memory = []
    mpjpe, mpjpe_all = [], []
    gt_pos, gt_pos_all = [], []
    gt_rot, gt_rot_all = [], []
    pred_pos, pred_pos_all = [], []
    pred_rot, pred_rot_all = [], []
        # 2. Create actor state (same as original)
    actor_state = algo._create_actor_state()
    step = 0
    episode_count = 0
    algo.eval_policy = algo._get_inference_policy()
    
    # 3. Reset environment (same as original)
    obs_dict = env.reset_all()
    init_actions = torch.zeros(env.num_envs, algo.num_act, device=algo.device)
    actor_state.update({"obs": obs_dict, "actions": init_actions})
    actor_state = algo._pre_eval_env_step(actor_state)
    
    # Get save interval from config
    target_episodes = config.get('data_episodes', 10)
    curr_stpes=0
    # 4. Main evaluation loop (same as original)
    # with progress:
        # task = progress.add_task("Episodes", total=target_episodes)
    while episode_count < (target_episodes + env.num_envs) :
            actor_state["step"] = step
            
            # Store actions before env step for logging
            actions_to_log = actor_state["actions"]
            for env_id in range(env.num_envs):
                store_actor_obs_components(obs_storage, env, step, episode_count, env_id, actor_obs_keys)
            
            # Pre-eval env step (gets actions from policy)
            actor_state = algo._pre_eval_env_step(actor_state)
            
            # Log motion data BEFORE env step
            if config.get('log_data', False):
                if 'dones' in actor_state and actor_state['dones'] is not None:
                    motion_logger.log_step(
                        env=env,
                        actions=actions_to_log,
                        rewards=torch.zeros(env.num_envs),
                        terminated=actor_state['dones'],  # Use actual termination info
                    )
                else:
                    motion_logger.log_step(
                        env=env,
                        actions=actions_to_log,
                        rewards=torch.zeros(env.num_envs),
                        terminated=torch.zeros(env.num_envs, dtype=torch.bool),
                    )
            
            # Env step (same as original)
            actor_state = algo.env_step(actor_state)
            
            # Check if any episodes terminated
            if 'dones' in actor_state and actor_state['dones'].any():
                terminated_envs = actor_state['dones'].nonzero(as_tuple=False).flatten()
                episode_count += len(terminated_envs)
                # if episode_count > env.num_envs:
                    # progress.update(task, completed=episode_count-env.num_envs)
                # 🔥 SAVE DATA AFTER N EPISODES
                # if episode_count >=target_episodes:
                #     motion_logger.save_motion_data(f"{checkpoint_name}_{simulator_name}_episodes_{episode_count}.pkl")
                #     logger.info(f"Saved motion data after {episode_count} episodes")
            print(f"Episode count: {episode_count}")
            # Post-eval env step (same as original)
            actor_state = algo._post_eval_env_step(actor_state)
            if config.get('compute_metrics', False):
                if episode_count>=env.num_envs:
                    gt_pos.append(env.extras['ref_body_pos_extend'].cpu().numpy())
                    gt_rot.append(env.extras['ref_body_rot_extend'].cpu().numpy())
                    
                    pred_pos.append(env._rigid_body_pos_extend.cpu().numpy())
                    pred_rot.append(env._rigid_body_rot_extend.cpu().numpy())
        
                    mpjpe.append(env.dif_global_body_pos.norm(dim=-1).cpu() * 1000)
                    curr_stpes=compute_metrics_eval(env, actor_state, curr_stpes)

            
            step += 1
    if config.get('log_obs', False):
        save_actor_obs_components(obs_storage, config.eval_log_dir, checkpoint_name, simulator_name)
        logger.info(f"Final save: Saved actor observation components after {episode_count} episodes")
    if config.get('log_data', False):
        motion_logger.save_all_episodes(f"{checkpoint_name}_{simulator_name}_episodes_{episode_count}.pkl")
        logger.info(f"Saved motion data after {episode_count} episodes")
    algo._post_evaluate_policy()

from smpl_sim.smpllib.smpl_eval import compute_metrics_lite, compute_error_vel, compute_error_accel
import numpy as np

def compute_metrics_eval(env, actor_state, curr_stpes):
        env.start_compute_metrics()
        terminate_state = torch.zeros(env.num_envs, device='cpu')
        
        gt_pos.append(env.extras['ref_body_pos_extend'].cpu().numpy())
        gt_rot.append(env.extras['ref_body_rot_extend'].cpu().numpy())
        
        pred_pos.append(env._rigid_body_pos_extend.cpu().numpy())
        pred_rot.append(env._rigid_body_rot_extend.cpu().numpy())
        
        mpjpe.append(env.dif_global_body_pos.norm(dim=-1).cpu() * 1000)
        
        # import ipdb;ipdb.set_trace()
        died = actor_state['dones']
        died[actor_state['extras']["time_outs"]] = False
    
        termination_state = torch.logical_and(curr_stpes <= env._motion_lib.get_motion_num_steps() - 1, died).cpu() # if terminate after the last frame, then it is not a termination. curr_step is one step behind simulation. 
        terminate_state = torch.logical_or(termination_state, terminate_state)

        if (~terminate_state).sum() > 0:
            max_possible_id = env._motion_lib._num_unique_motions - 1
            curr_ids = env._motion_lib._curr_motion_ids
            if (max_possible_id == curr_ids).sum() > 0: # When you are running out of motions. 
                bound = (max_possible_id == curr_ids).nonzero()[0] + 1
                if (~terminate_state[:bound]).sum() > 0:
                    curr_max = env._motion_lib.get_motion_num_steps()[:bound][~terminate_state[:bound]].max()
                else:
                    curr_max = (curr_stpes - 1)  # the ones that should be counted have teimrated
            else:
                curr_max = env._motion_lib.get_motion_num_steps()[~terminate_state].max()

            if curr_stpes >= curr_max: curr_max = curr_stpes + 1  # For matching up the current steps and max steps. 
        else:
            curr_max = env._motion_lib.get_motion_num_steps().max()
            
        curr_stpes += 1
        print(curr_stpes)
        if curr_stpes >= curr_max or terminate_state.sum() == env.num_envs:
            
            terminate_memory.append(terminate_state.cpu().numpy())
            success_rate = (1 - np.concatenate(terminate_memory)[: env._motion_lib._num_unique_motions].mean())

            # MPJPE
            all_mpjpe = torch.stack(mpjpe)
            try:
                assert(all_mpjpe.shape[0] == curr_max or terminate_state.sum() == env.num_envs) # Max should be the same as the number of frames in the motion.
            except:
                import ipdb; ipdb.set_trace()
                print('??')

            all_body_pos_pred = np.stack(pred_pos)
            all_body_pos_gt = np.stack(gt_pos)
            all_body_rot_pred = np.stack(pred_rot)
            all_body_rot_gt = np.stack(gt_rot)
            
            all_mpjpe = [all_mpjpe[: (i - 1), idx].mean() for idx, i in enumerate(env._motion_lib.get_motion_num_steps())] # -1 since we do not count the first frame. 
            all_body_pos_pred = [all_body_pos_pred[: (i - 1), idx] for idx, i in enumerate(env._motion_lib.get_motion_num_steps())]
            all_body_pos_gt = [all_body_pos_gt[: (i - 1), idx] for idx, i in enumerate(env._motion_lib.get_motion_num_steps())]
            all_body_rot_pred = [all_body_rot_pred[: (i - 1), idx] for idx, i in enumerate(env._motion_lib.get_motion_num_steps())]
            all_body_rot_gt = [all_body_rot_gt[: (i - 1), idx] for idx, i in enumerate(env._motion_lib.get_motion_num_steps())]


            mpjpe_all.append(all_mpjpe)
            pred_pos_all += all_body_pos_pred
            gt_pos_all += all_body_pos_gt
            pred_rot_all += all_body_rot_pred
            gt_rot_all += all_body_rot_gt
            
            if (env.start_idx + env.num_envs >= env._motion_lib._num_unique_motions):
                terminate_hist = np.concatenate(terminate_memory)
                succ_idxes = np.nonzero(~terminate_hist[: env._motion_lib._num_unique_motions])[0].tolist()

                # pred_pos_all_succ = [(pred_pos_all[:env._motion_lib._num_unique_motions])[i] for i in succ_idxes]
                # gt_pos_all_succ = [(gt_pos_all[: env._motion_lib._num_unique_motions])[i] for i in succ_idxes]
                # pred_rot_all_succ = [(pred_rot_all[: env._motion_lib._num_unique_motions])[i] for i in succ_idxes]
                # gt_rot_all_succ = [(gt_rot_all[: env._motion_lib._num_unique_motions])[i] for i in succ_idxes]

                # pred_pos_all = pred_pos_all[:env._motion_lib._num_unique_motions]
                # gt_pos_all = gt_pos_all[: env._motion_lib._num_unique_motions]
                # pred_rot_all = pred_rot_all[: env._motion_lib._num_unique_motions]
                # gt_rot_all = gt_rot_all[: env._motion_lib._num_unique_motions]

                pred_pos_all_succ = [(pred_pos_all[:])[i] for i in succ_idxes]
                gt_pos_all_succ = [(gt_pos_all[: ])[i] for i in succ_idxes]
                pred_rot_all_succ = [(pred_rot_all[: ])[i] for i in succ_idxes]
                gt_rot_all_succ = [(gt_rot_all[: ])[i] for i in succ_idxes]

                pred_pos_all = pred_pos_all[:]
                gt_pos_all = gt_pos_all[: ]
                pred_rot_all = pred_rot_all[: ]
                gt_rot_all = gt_rot_all[: ]
                
                # np.sum([i.shape[0] for i in pred_pos_all[:]])
                # env._motion_lib.get_motion_num_steps().sum()

                # failed_keys = env._motion_lib._motion_data_keys[terminate_hist[: ]]
                # success_keys = env._motion_lib._motion_data_keys[~terminate_hist[: ]]
                # print("failed", env._motion_lib._motion_data_keys[np.concatenate(terminate_memory)[:]])
                
                # metrics = compute_metrics_lite(pred_pos_all, gt_pos_all, pred_rot_all, gt_rot_all)
                # metrics_succ = compute_metrics_lite(pred_pos_all_succ, gt_pos_all_succ, pred_rot_all_succ, gt_rot_all_succ)

                metrics = compute_metrics_lite(pred_pos_all, gt_pos_all)
                
                metrics_succ = compute_metrics_lite(pred_pos_all_succ, gt_pos_all_succ)

                metrics_all_print = {m: np.mean(v) for m, v in metrics.items()}
                metrics_print = {m: np.mean(v) for m, v in metrics_succ.items()}
                print(metrics_all_print)
                import ipdb; ipdb.set_trace()
        return curr_stpes

import pickle
import numpy as np
from collections import defaultdict

# Add this function after the imports
def create_actor_obs_storage(config):
    """
    Create storage for individual actor observation components
    """
    # Get actor observation keys from config
    actor_obs_keys = config.env.config.obs.obs_dict.actor_obs
    
    # Create storage dictionary
    obs_storage = {
        'step': [],
        'episode': [],
        'env_id': []
    }
    
    # Add storage for each individual observation component
    for obs_key in actor_obs_keys:
        obs_storage[obs_key] = []
    
    return obs_storage, actor_obs_keys

def store_actor_obs_components(obs_storage, env, step, episode, env_id, actor_obs_keys):
    """
    Store individual actor observation components for the current step
    """
    obs_storage['step'].append(step)
    obs_storage['episode'].append(episode)
    obs_storage['env_id'].append(env_id)
    
    # Store each individual observation component
    for obs_key in actor_obs_keys:
        if hasattr(env, 'obs_buf_dict_raw') and 'actor_obs' in env.obs_buf_dict_raw:
            if obs_key in env.obs_buf_dict_raw['actor_obs']:
                # Convert to numpy and store
                obs_data = env.obs_buf_dict_raw['actor_obs'][obs_key].cpu().detach().numpy() if hasattr(env.obs_buf_dict_raw['actor_obs'][obs_key], 'cpu') else env.obs_buf_dict_raw['actor_obs'][obs_key]
                obs_storage[obs_key].append(obs_data)
            else:
                obs_storage[obs_key].append(None)
        else:
            obs_storage[obs_key].append(None)

def save_actor_obs_components(obs_storage, save_path, checkpoint_name, simulator_name):
    """
    Save individual actor observation components to file
    """
    save_file = os.path.join(save_path, f"{checkpoint_name}_{simulator_name}_actor_obs_components.pkl")
    with open(save_file, 'wb') as f:
        pickle.dump(obs_storage, f)
    
    logger.info(f"Saved actor observation components to {save_file}")
    return save_file
if __name__ == "__main__":
    main()
