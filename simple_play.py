from configs.go2_constraint_him import Go2ConstraintHimRoughCfg, Go2ConstraintHimRoughCfgPPO
import cv2
import os

from isaacgym import gymapi
from envs import LeggedRobot
from modules import *
from utils import  get_args, export_policy_as_jit, task_registry, Logger
from configs import *
from utils.helpers import class_to_dict
from utils.task_registry import task_registry
import numpy as np
import torch
from global_config import ROOT_DIR

from PIL import Image as im

import torch.nn as nn

def delete_files_in_directory(directory_path):
   try:
     files = os.listdir(directory_path)
     for file in files:
       file_path = os.path.join(directory_path, file)
       if os.path.isfile(file_path):
         os.remove(file_path)
     print("All files deleted successfully.")
   except OSError:
     print("Error occurred while deleting files.")

def play(args):
    env_cfg, train_cfg = task_registry.get_cfgs(name=args.task)
    # override some parameters for testing
    env_cfg.env.num_envs = min(env_cfg.env.num_envs, 1)
    env_cfg.terrain.num_rows = 5
    env_cfg.terrain.num_cols = 5
    env_cfg.terrain.curriculum = False
    env_cfg.noise.add_noise = False
    #env_cfg.terrain.mesh_type = 'plane'
    env_cfg.domain_rand.push_robots = False
    #env_cfg.domain_rand.randomize_friction = False
    env_cfg.domain_rand.randomize_base_com = False
    env_cfg.domain_rand.randomize_base_mass = False
    env_cfg.domain_rand.randomize_motor = False
    env_cfg.domain_rand.randomize_lag_timesteps = False
    env_cfg.noise.add_noise = False
    env_cfg.domain_rand.randomize_friction = False
    env_cfg.domain_rand.randomize_restitution = False
    env_cfg.control.use_filter = True
    env_cfg.domain_rand.disturbance = False
    env_cfg.domain_rand.randomize_kpkd = False
    env_cfg.init_state.pos = [0.0, 1.5, 0.42]  # 测试时的出生位置 x,y,z [m]，不影响训练
    # prepare environment
    env, _ = task_registry.make_env(name=args.task, args=args, env_cfg=env_cfg)
    obs = env.get_observations()
    # load policy partial_checkpoint_load
    policy_cfg_dict = class_to_dict(train_cfg.policy)
    runner_cfg_dict = class_to_dict(train_cfg.runner)
    actor_critic_class = eval(runner_cfg_dict["policy_class_name"])
    policy: ActorCriticRMA = actor_critic_class(env.cfg.env.n_proprio,
                                                      env.cfg.env.n_scan,
                                                      env.num_obs,
                                                      env.cfg.env.n_priv_latent,
                                                      env.cfg.env.history_len,
                                                      env.num_actions,
                                                      **policy_cfg_dict)
    print(policy)
    model_dict = torch.load(os.path.join(ROOT_DIR, 'model_10000.pt'))
    policy.load_state_dict(model_dict['model_state_dict'])
    #V1
    # policy.half()
    # policy.eval()
    # policy = policy.to(env.device)
    # policy.save_torch_jit_policy('model_vqvae.pt',env.device)
    ##########################################################
    policy.float() 
    policy.eval()
    #将模型移到 CPU 进行导出，因为你在机器狗 C++ 板子上通常用 CPU 推理
    policy = policy.to('cpu') 
    print("✅ 权重加载成功！开始剥离并导出 C++ JIT 模型...")

    #Adapt Module 负责处理历史数据  输出潜在特征[vel,z]
    class ExportAdaptModule(nn.Module):
        def __init__(self,policy,obs_dim=48):#本体感知：48-3（3是机身线速度）
            super().__init__()
            #把原策略里的模块直接把过来用
            backbone = policy.actor_teacher_backbone
            self.mlp_encoder = backbone.mlp_encoder
            self.latent_layer = backbone.latent_layer
            self.vel_layer = backbone.vel_layer
            self.obs_dim = obs_dim#C++传入的是48
            self.obs_normalizer = backbone.obs_normalizer


        def forward(self,obs_buffer_flat):#当 C++ 调用 LibTorch 推理时 形状是 [1, 480]（1是batch）
            # 1. 恢复三维形状 (针对 C++ 传来的一维张量)
            b = obs_buffer_flat.shape[0]
            obs_hist_full = obs_buffer_flat.view(b, -1, self.obs_dim)
            # 提前提取出 hist_len，供后面还原形状使用
            b, hist_len, _ = obs_hist_full.shape 
            # 2. 展平历史数据以适应归一化算子
            obs_hist_flat = obs_hist_full.reshape(-1, self.obs_dim)
            # 3. 直接调用底层算子进行归一化 (极速运算)
            obs_hist_norm_flat = self.obs_normalizer(obs_hist_flat)
            # 4. 完美还原三维形状
            obs_hist_norm = obs_hist_norm_flat.reshape(b, hist_len, self.obs_dim)
            # 5. 提取特征网络 (取最后5帧作为输入)
            latent_input = obs_hist_norm[:, 5:, :].reshape(b, -1)
            latent = self.mlp_encoder(latent_input)
            z = self.latent_layer(latent)  # 16维
            vel = self.vel_layer(latent)   # 3维
            
            return torch.cat([vel, z], dim=-1)
    # ========================================================
    # 包装器 2：执行网络 (Body Module)
    # ========================================================
    class ExportVisionBodyModule(nn.Module):
        def __init__(self, policy):
            super().__init__()
            backbone = policy.actor_teacher_backbone
            self.scan_encoder = backbone.scan_encoder
            self.position_layer = backbone.position_layer
            self.scan_layer = backbone.scan_layer
            self.actor = backbone.actor
            self.obs_normalizer = backbone.obs_normalizer

        def forward(self, combined_input, obs_scan):
            obs_buffer_flat = combined_input[:,:450]
            vel = combined_input[:,450:453]
            z = combined_input[:, 453:]

            current_obs = obs_buffer_flat[:, -45:]
            current_obs_norm = self.obs_normalizer(current_obs)

            scan_encoder_output = self.scan_encoder(obs_scan)
            position_layer_output = self.position_layer(current_obs_norm)
            
            scan_layer_input = torch.cat([scan_encoder_output, position_layer_output, current_obs_norm], dim=-1)
            scan_layer_output = self.scan_layer(scan_layer_input)
            
            actor_input = torch.cat([vel, z, current_obs_norm, scan_layer_output], dim=-1)
            mean = self.actor(actor_input)
            return mean
    # ========================================================
    # 执行 JIT Trace 导出
    # ========================================================
    # 1. 提取你的精确参数
    n_proprio = 45      # 本体感知维度
    history_len = 10     # 历史帧数
    num_scan = 187       # ！！！修改为你真实的 scan 维度（比如 187, 200 等）！！！

    # 2. 实例化包装器
    export_adapt = ExportAdaptModule(policy, obs_dim=n_proprio).eval().cpu()
    export_body = ExportVisionBodyModule(policy).eval().cpu()

    # 3. 制造完美匹配 C++ 维度的假数据 (Dummy Input)
    dummy_obs_buffer = torch.zeros(1, n_proprio * history_len, device='cpu') 
    dummy_combined_body = torch.zeros(1, 469, device='cpu') # 450 + 19
    dummy_scan = torch.zeros(1, num_scan, device='cpu')     # 增加视觉假数据

    # 4. 导出为 .pt / .jit 文件
    with torch.no_grad():
        # Adapt Module 保持不变
        traced_adapt = torch.jit.trace(export_adapt, dummy_obs_buffer)
        traced_adapt.save("adapt_module.jit")
        
        # Body Module 传入元组 (Tuple)
        traced_body = torch.jit.trace(export_body, (dummy_combined_body, dummy_scan))
        traced_body.save("body_vision_module.jit")

    print("🎉 带视觉的高级复合网络 (Adapt & Body) 导出成功！")
    print("生成文件: adapt_module.jit, body_vision_module.jit")
##############################################################################
    # clear images under frames folder
    # frames_path = os.path.join(ROOT_DIR, 'logs', train_cfg.runner.experiment_name, 'exported', 'frames')
    # delete_files_in_directory(frames_path)

    # set rgba camera sensor for debug and doudle check
    camera_local_transform = gymapi.Transform()
    camera_local_transform.p = gymapi.Vec3(-0.5, -1, 0.1)
    camera_local_transform.r = gymapi.Quat.from_axis_angle(gymapi.Vec3(0,0,1), np.deg2rad(90))
    camera_props = gymapi.CameraProperties()
    camera_props.width = 512
    camera_props.height = 512

    cam_handle = env.gym.create_camera_sensor(env.envs[0], camera_props)
    body_handle = env.gym.get_actor_rigid_body_handle(env.envs[0], env.actor_handles[0], 0)
    env.gym.attach_camera_to_body(cam_handle, env.envs[0], body_handle, camera_local_transform, gymapi.FOLLOW_TRANSFORM)

    img_idx = 0

    video_duration = 20
    # video_duration = 40
    num_frames = int(video_duration / env.dt)
    print(f'gathering {num_frames} frames')
    video = None

    #torch.sum(self.last_actions - self.actions, dim=1)
    # self.base_lin_vel[:, 2]
    #torch.sum(torch.square(self.base_ang_vel[:, :2]), dim=1)

    action_rate = 0
    z_vel = 0
    xy_vel = 0
    feet_air_time = 0


    for i in range(num_frames):
        action_rate += torch.sum(torch.abs(env.last_actions - env.actions),dim=1)
        z_vel += torch.square(env.base_lin_vel[:, 2])
        xy_vel += torch.sum(torch.square(env.base_ang_vel[:, :2]), dim=1)

        env.commands[:,0] = 1
        env.commands[:,1] = 0
        env.commands[:,2] = 0
        env.commands[:,3] = 0
        actions = policy.act_teacher(obs.half())
        # actions = torch.clamp(actions,-1.2,1.2)

        obs, privileged_obs, rewards,costs,dones, infos = env.step(actions)
        env.gym.step_graphics(env.sim) # required to render in headless mode
        env.gym.render_all_camera_sensors(env.sim)
        if RECORD_FRAMES:
            img = env.gym.get_camera_image(env.sim, env.envs[0], cam_handle, gymapi.IMAGE_COLOR).reshape((512,512,4))[:,:,:3]
            if video is None:
                video = cv2.VideoWriter('record.mp4', cv2.VideoWriter_fourcc(*'MP4V'), int(1 / env.dt), (img.shape[1],img.shape[0]))
            video.write(img)
            img_idx += 1 
    print("action rate:",action_rate/num_frames)
    print("z vel:",z_vel/num_frames)
    print("xy_vel:",xy_vel/num_frames)
    print("feet air reward",feet_air_time/num_frames)

    video.release()

    #test model profile
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]) as prof:
         for i in range(1000):
            with torch.no_grad():
              actions = policy.act_teacher(obs.half())
    print(prof.key_averages().table(sort_by="self_cuda_time_total", row_limit=10))

if __name__ == '__main__':
    task_registry.register("go2N3poHim",LeggedRobot,Go2ConstraintHimRoughCfg(),Go2ConstraintHimRoughCfgPPO())
    task_registry.register("go1",LeggedRobot,Go1ConstraintHimRoughCfg(),Go1ConstraintHimRoughCfgPPO())
  
    RECORD_FRAMES = True
    args = get_args()
    play(args)
