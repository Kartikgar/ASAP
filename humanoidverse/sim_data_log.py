import os
import time
import numpy as np
import torch
import joblib
from collections import deque
from typing import Dict, Any, Optional
from pathlib import Path
from loguru import logger
from termcolor import colored
from scipy.spatial.transform import Rotation as sRot
from isaac_utils.rotations import quat_mul

class MotionLibraryDataLogger:
    """
    Data logger that saves data in the exact format required by the motion library.
    Compatible with motion_lib_base.py load_data() method.
    """
    
    def __init__(self, 
             save_dir: str = "./motion_data",
             max_buffer_size: int = 10000,
             save_interval: int = 1000,
             episode_save_interval: int = 10,
             fps: Optional[float] = None,
             skip_first_episodes: int = 0,
             target_episodes: int = 0):
        """
        Initialize the motion library compatible data logger.
        """
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)
        
        self.max_buffer_size = max_buffer_size
        self.save_interval = save_interval
        self.episode_save_interval = episode_save_interval
        self.fps = fps
        self.skip_first_episodes = skip_first_episodes
        self.target_episodes = target_episodes
        # Motion library compatible data structure
        self.motion_data = {
            'root_trans_offset': [],  # Root translation (T, 3)
            'pose_aa': [],            # Joint angles in axis-angle format (T, num_joints, 3)
            'dof': [],               # DOF positions (T, num_dofs)
            'root_rot': [],           # Root rotation quaternions (T, 4) - xyzw format
            'action': [],             # Actions taken (T, action_dim)
            'dof_vel': [],           # DOF velocities (T, num_dofs)
            'root_lin_vel': [],      # Root linear velocity (T, 3)
            'root_ang_vel': [],      # Root angular velocity (T, 3)
            'motion_times': [],       # Motion timestamps (T,)
            'terminate': [],          # Episode termination flags (T,)
        }
        
        self.episode_data = {}
        self.current_episode = 0  # Global episode counter
        self.total_steps = 0
        self.episode_step_count = 0
        self.episodes_recorded = 0
        logger.info(f"MotionLibraryDataLogger initialized. Save directory: {self.save_dir}")
    
    def log_step(self, 
             env: Any,
             actions: torch.Tensor,
             rewards: torch.Tensor,
             terminated: torch.Tensor,
             episode_ids: Optional[torch.Tensor] = None,
             additional_data: Optional[Dict] = None):
        """
        Log data for a single simulation step in motion library format.
        """
        num_envs = actions.shape[0]
        
        # Extract robot states
        dof_pos = env.simulator.dof_pos.cpu()
        dof_vel = env.simulator.dof_vel.cpu()
        root_states = env.simulator.robot_root_states.cpu()
        
        # 🔥 FIX: Calculate root translation relative to environment origins
        if hasattr(env, 'env_origins'):
            # Get environment origins (num_envs, 3)
            env_origins = env.env_origins.cpu()
            # Calculate relative root translation: global_pos - env_origin
            root_trans = root_states[:, 0:3] - env_origins  # (num_envs, 3)
        else:
            # Fallback: use global positions if no env_origins available
            root_trans = root_states[:, 0:3]  # (num_envs, 3)
            logger.warning("No env_origins found, using global root positions")
        
        # Handle different simulator rotation formats
        if hasattr(env.config, 'simulator') and hasattr(env.config.simulator, 'config'):
            sim_name = env.config.simulator.config.name
            if sim_name == "isaacgym":
                root_rot = root_states[:, 3:7]  # xyzw
            elif sim_name == "isaacsim":
                root_rot = root_states[:, [4, 5, 6, 3]]  # wxyz to xyzw
            elif sim_name == "genesis":
                root_rot = root_states[:, 3:7]  # xyzw
            else:
                root_rot = root_states[:, 3:7]  # default xyzw
        else:
            root_rot = root_states[:, 3:7]  # default xyzw
        
        # Convert root rotation to axis-angle for pose_aa
        root_rot_vec = torch.from_numpy(sRot.from_quat(root_rot.numpy()).as_rotvec()).float()
        
        # Create pose_aa (axis-angle format) - required by motion library
        num_extend = getattr(env, 'num_extend_bodies', 0)  # e.g., 3
        if hasattr(env, '_motion_lib') and hasattr(env._motion_lib, 'mesh_parsers'):
            dof_axis_cpu = env._motion_lib.mesh_parsers.dof_axis.cpu()  # (num_dofs, 3)
            pose_aa = torch.cat([
                root_rot_vec[:, None, :],                  # (B, 1, 3)
                dof_axis_cpu * dof_pos[:, :, None],        # (B, num_dofs, 3)
                torch.zeros((num_envs, num_extend, 3)).cpu()     # (B, num_extend_bodies, 3)
            ], axis=1)
        else:
            # Fallback: still include extended slots
            pose_aa = torch.cat([
                root_rot_vec[:, None, :],
                dof_pos[:, :, None].expand(-1, -1, 3),
                torch.zeros((num_envs, num_extend, 3)).cpu()
            ], axis=1)

        # Optional sanity check
        expected_joints = 1 + dof_pos.shape[1] + num_extend
        if pose_aa.shape[1] != expected_joints:
            logger.warning(f"pose_aa joints mismatch: got {pose_aa.shape[1]}, expected {expected_joints}")
        # Extract velocities (these are already relative to the robot's frame)
        root_lin_vel = root_states[:, 7:10]   # (num_envs, 3)
        root_ang_vel = root_states[:, 10:13]  # (num_envs, 3)
        
        # Get motion times if available
        motion_times = None
        if hasattr(env, 'episode_length_buf') and hasattr(env, 'dt'):
            if hasattr(env, 'motion_start_times'):
                motion_times = (env.episode_length_buf * env.dt + env.motion_start_times).cpu()
            else:
                motion_times = (env.episode_length_buf * env.dt).cpu()
        
        # 🔥 FIX: Track episode terminations and create new episode IDs
        for i in range(num_envs):
            # Check if this environment just terminated
            if terminated[i].item():
                # If this environment terminated, finalize its current episode
                if hasattr(self, f'current_episode_id_{i}'):
                    current_ep_id = getattr(self, f'current_episode_id_{i}')
                    # Mark this episode as completed
                    if current_ep_id in self.episode_data:
                        self.episode_data[current_ep_id]['terminate'][-1] = True
                
                # 🔥 SKIP LOGIC: Only record episodes after skip_first_episodes
                if self.episodes_recorded >= self.skip_first_episodes:
                    # We're past the skip period, record this episode
                    pass  # Continue with normal recording
                else:
                    # We're still in the skip period, don't record this episode
                    logger.debug(f"Skipping episode {self.episodes_recorded} (skip_first_episodes={self.skip_first_episodes})")
                    # Still increment episode counter but don't record data
                    self.episodes_recorded += 1
                    # Create new episode ID for next time
                    if not hasattr(self, f'current_episode_id_{i}'):
                        setattr(self, f'current_episode_id_{i}', self.current_episode)
                        self.current_episode += 1
                    else:
                        setattr(self, f'current_episode_id_{i}', self.current_episode)
                        self.current_episode += 1
                    continue  # Skip recording this episode
            
            # Get or create episode ID for this environment
            if not hasattr(self, f'current_episode_id_{i}'):
                setattr(self, f'current_episode_id_{i}', self.current_episode)
                self.current_episode += 1
            
            ep_id = getattr(self, f'current_episode_id_{i}')
            
            # 🔥 SKIP LOGIC: Only record data if we're past the skip period
            if self.episodes_recorded < self.skip_first_episodes:
                # Still in skip period, don't record data
                continue
            
            # Initialize episode data if not exists
            if ep_id not in self.episode_data:
                self.episode_data[ep_id] = {
                    'root_trans_offset': [],
                    'pose_aa': [],
                    'dof': [],
                    'root_rot': [],
                    'action': [],
                    'dof_vel': [],
                    'root_lin_vel': [],
                    'root_ang_vel': [],
                    'motion_times': [],
                    'terminate': [],
                }
            
            # Store data for this episode (now with relative root translation)
            self.episode_data[ep_id]['root_trans_offset'].append(root_trans[i].numpy())
            self.episode_data[ep_id]['pose_aa'].append(pose_aa[i].numpy())
            self.episode_data[ep_id]['dof'].append(dof_pos[i].numpy())
            self.episode_data[ep_id]['root_rot'].append(root_rot[i].numpy())
            self.episode_data[ep_id]['action'].append(actions[i].detach().cpu().numpy())
            self.episode_data[ep_id]['dof_vel'].append(dof_vel[i].numpy())
            self.episode_data[ep_id]['root_lin_vel'].append(root_lin_vel[i].numpy())
            self.episode_data[ep_id]['root_ang_vel'].append(root_ang_vel[i].numpy())
            self.episode_data[ep_id]['terminate'].append(terminated[i].item())
            
            if motion_times is not None:
                self.episode_data[ep_id]['motion_times'].append(motion_times[i].item())
            else:
                self.episode_data[ep_id]['motion_times'].append(self.episode_step_count * env.dt)
            
            # If this environment terminated, create a new episode ID for next time
            if terminated[i].item():
                setattr(self, f'current_episode_id_{i}', self.current_episode)
                self.current_episode += 1
                self.episodes_recorded += 1  # Increment recorded episodes counter

        if self.fps is None:
            if hasattr(env, 'dt'):
                self.fps = 1.0 / env.dt
            elif hasattr(env, 'simulator') and hasattr(env.simulator, 'sim_dt'):
                self.fps = 1.0 / env.simulator.sim_dt
            else:
                self.fps = 1.0 / 0.02  # Fallback

        self.total_steps += 1
        self.episode_step_count += 1
            
        # Check if we should save data
        # if self.total_steps % self.save_interval == 0:
        #     self.save_motion_data()
    
    def save_motion_data(self, filename: Optional[str] = None):
        """
        Save motion data in the exact format required by motion library.
        """
        if filename is None:
            timestamp = time.strftime("%Y%m%d_%H%M%S")
            filename = f"motion_data_{timestamp}.pkl"
        
        save_path = self.save_dir / filename
        
        # Convert lists to numpy arrays and transpose to match motion library format
        # Motion library expects (T, ...) format where T is time dimension
        motion_data_formatted = {}
        
        for key, data_list in self.motion_data.items():
            if len(data_list) > 0:
                # Stack and transpose to get (T, ...) format
                if key == 'motion_times':
                    # motion_times should be 1D
                    motion_data_formatted[key] = np.array(data_list)
                else:
                    # Other data should be (T, ...) format
                    motion_data_formatted[key] = np.stack(data_list)
        
        # Add FPS information
        if self.fps is not None:
            motion_data_formatted['fps'] = self.fps
        else:
            motion_data_formatted['fps'] = 1.0 / 0.02  # Fallback
        
        # Create the final data structure that motion library expects
        # Motion library expects a dictionary with motion keys
        dump_data = {}
        
        # If we have multiple episodes, save each as a separate motion
        if len(motion_data_formatted['root_trans_offset']) > 0:
            # For now, save all data as a single motion
            # You can modify this to split by episodes if needed
            motion_key = "motion0"
            dump_data[motion_key] = motion_data_formatted.copy()
            
            # Add metadata
            dump_data[motion_key]['metadata'] = {
                'total_steps': self.total_steps,
                'episode_length': len(motion_data_formatted['root_trans_offset']),
                'save_time': time.time(),
                'num_envs': len(motion_data_formatted['root_trans_offset']) // self.total_steps if self.total_steps > 0 else 1
            }
        
        # Save data
        joblib.dump(dump_data, save_path)
        
        logger.info(colored(f"Saved motion data to {save_path}", 'green'))
        logger.info(f"Data contains {len(motion_data_formatted.get('root_trans_offset', []))} timesteps")
        
        return save_path
    
    def save_episode_motion(self, episode_id: int, filename: Optional[str] = None):
        """
        Save a specific episode as motion data.
        """
        if filename is None:
            filename = f"episode_{episode_id:06d}_motion.pkl"
        
        save_path = self.save_dir / filename
        
        # Create motion data for this episode
        episode_motion_data = {}
        
        for key, data_list in self.motion_data.items():
            if len(data_list) > 0:
                if key == 'motion_times':
                    episode_motion_data[key] = np.array(data_list)
                else:
                    episode_motion_data[key] = np.stack(data_list)
        
        if self.fps is not None:
            motion_data_formatted['fps'] = self.fps
        else:
            motion_data_formatted['fps'] = 1.0 / 0.02  # Fallback
            
        # Create the motion library format
        dump_data = {
            f"motion{episode_id}": episode_motion_data
        }
        
        # Save data
        joblib.dump(dump_data, save_path)
        
        logger.info(colored(f"Saved episode {episode_id} motion to {save_path}", 'green'))
        return save_path
    
    def clear_buffer(self):
        """Clear all data buffers."""
        for key in self.motion_data:
            self.motion_data[key].clear()
        self.episode_step_count = 0
        logger.info("Motion data buffer cleared")
    
    def get_motion_summary(self):
        """Get a summary of collected motion data."""
        summary = {
            'total_timesteps': len(self.motion_data['root_trans_offset']),
            'total_episodes': self.current_episode,
            'buffer_utilization': len(self.motion_data['root_trans_offset']) / self.max_buffer_size,
            'motion_keys': list(self.motion_data.keys())
        }
        return summary
    
    def save_episode_data(self, episode_id: int, filename: Optional[str] = None):
        """
        Save data for a specific episode as a separate motion dictionary.
        """
        if episode_id not in self.episode_data:
            logger.warning(f"No data found for episode {episode_id}")
            return None
        
        if filename is None:
            filename = f"episode_{episode_id:06d}_motion.pkl"
        
        save_path = self.save_dir / filename
        
        # Get episode data
        episode_data = self.episode_data[episode_id]
        
        # Convert lists to numpy arrays
        motion_data_formatted = {}
        for key, data_list in episode_data.items():
            if len(data_list) > 0:
                if key == 'motion_times':
                    motion_data_formatted[key] = np.array(data_list)
                else:
                    motion_data_formatted[key] = np.stack(data_list)
        
        # Add FPS information
        if self.fps is not None:
            motion_data_formatted['fps'] = self.fps
        else:
            motion_data_formatted['fps'] = 1.0 / 0.02  # Fallback
        
        # 🔥 FIX: Create motion library format with single motion
        dump_data = {
            f"motion{episode_id}": motion_data_formatted
        }
        
        # Add metadata
        dump_data[f"motion{episode_id}"]['metadata'] = {
            'episode_id': episode_id,
            'episode_length': len(episode_data['root_trans_offset']),
            'save_time': time.time()
        }
        
        # Save data
        joblib.dump(dump_data, save_path)
        
        logger.info(colored(f"Saved episode {episode_id} motion to {save_path}", 'green'))
        return save_path

    def save_all_episodes(self, filename_prefix: str = "all_episodes"):
        """
        Save all episodes as separate motion dictionaries in one file.
        """
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        if filename_prefix.endswith(".pkl"):
            filename_prefix = filename_prefix[:-4]
        filename = f"{filename_prefix}_{timestamp}.pkl"
        save_path = self.save_dir / filename
        num_ep=0
        # Create motion library format with all episodes
        dump_data = {}
        num_ep = 0
        for episode_id, episode_data in self.episode_data.items():
            if num_ep>=self.target_episodes:
                break
            num_ep += 1
            if len(episode_data['root_trans_offset']) > 0:  # Only save non-empty episodes
                # Convert lists to numpy arrays
                motion_data_formatted = {}
                for key, data_list in episode_data.items():
                    if len(data_list) > 0:
                        if key == 'motion_times':
                            motion_data_formatted[key] = np.array(data_list)
                        else:
                            motion_data_formatted[key] = np.stack(data_list)
                
                # Add FPS information
                if self.fps is not None:
                    motion_data_formatted['fps'] = self.fps
                else:
                    motion_data_formatted['fps'] = 1.0 / 0.02  # Fallback
                
                # Add metadata
                motion_data_formatted['metadata'] = {
                    'episode_id': episode_id,
                    'episode_length': len(episode_data['root_trans_offset']),
                    'save_time': time.time()
                }
                
                # Add to dump data
                dump_data[f"motion{episode_id}"] = motion_data_formatted
        
        # Save data
        joblib.dump(dump_data, save_path)
        
        logger.info(colored(f"Saved {len(dump_data)} episodes to {save_path}", 'green'))
        return save_path

    def clear_episode_data(self, episode_id: int):
        """Clear data for a specific episode."""
        if episode_id in self.episode_data:
            del self.episode_data[episode_id]
            logger.info(f"Cleared data for episode {episode_id}")

    def clear_all_data(self):
        """Clear all episode data."""
        self.episode_data.clear()
        self.total_steps = 0
        self.episode_step_count = 0
        logger.info("Cleared all episode data")