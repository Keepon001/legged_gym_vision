# SPDX-FileCopyrightText: Copyright (c) 2021 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
# 
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:
#
# 1. Redistributions of source code must retain the above copyright notice, this
# list of conditions and the following disclaimer.
#
# 2. Redistributions in binary form must reproduce the above copyright notice,
# this list of conditions and the following disclaimer in the documentation
# and/or other materials provided with the distribution.
#
# 3. Neither the name of the copyright holder nor the names of its
# contributors may be used to endorse or promote products derived from
# this software without specific prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
# AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
# DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
# FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
# DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
# SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
# CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
# OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
# OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
#
# Copyright (c) 2021 ETH Zurich, Nikita Rudin

from configs.legged_robot_config import LeggedRobotCfg, LeggedRobotCfgPPO

class Go1ConstraintHimRoughCfg( LeggedRobotCfg ):
    class env(LeggedRobotCfg.env):
        num_envs = 4096
        # num_envs = 1000

        n_scan = 187#外部环境感知维度 通常代表机器人周围的地形扫描射线数量 一种简化的高程图
        n_priv_latent =  4 + 1 + 12 + 12 + 12 + 6 + 1 + 4 + 1 - 3 + 3 - 3 + 4 - 7 + 12#特权信息或隐变量维度
        n_proprio = 45 + 3#本体感知维度
        history_len = 10#历史维度观测数
        #V4
        num_observations = n_proprio + n_scan + history_len*n_proprio + n_priv_latent
        # num_observations = n_proprio + history_len*n_scan + history_len*n_proprio + n_priv_latent

    class init_state( LeggedRobotCfg.init_state ):
        pos = [0.0, 0.0, 0.42] # x,y,z [m]
        # pos = [0.0, 0.0, 0.36] # x,y,z [m]
        """
          unitree go2 sdk order:
               -0.1 <-3 FR_hip_joint 0 -> 0.0
               0.8 <- 4 FR_thigh_joint 1 -> 0.9
               -1.5 <- 5 FR_calf_joint 2 -> -1.8
               0.1 <- 0 FL_hip_joint 3 -> 0.0
               0.8 <- 1 FL_thigh_joint 4 -> 0.9
               -1.5 <- 2 FL_calf_joint 5 -> -1.8
               -0.1 <- 9 RR_hip_joint 6 -> 0.0
               1 <- 10 RR_thigh_joint 7 -> 0.9
               -1.5 <- 11 RR_calf_joint 8 -> -1.8
               0.1 <- 6 RL_hip_joint 9 -> 0.0
               1 <- 7 RL_thigh_joint 10 -> 0.9
               -1.5 <- 8 RL_calf_joint 11 -> -1.8
        """
        default_joint_angles = { # = target angles [rad] when action = 0.0
            'FL_hip_joint': 0.1,   # [rad]
            'RL_hip_joint': 0.1,   # [rad]
            'FR_hip_joint': -0.1 ,  # [rad]
            'RR_hip_joint': -0.1,   # [rad]

            'FL_thigh_joint': 0.8,     # [rad]
            'RL_thigh_joint': 1.,   # [rad]
            'FR_thigh_joint': 0.8,     # [rad]
            'RR_thigh_joint': 1.,   # [rad]

            'FL_calf_joint': -1.5,   # [rad]
            'RL_calf_joint': -1.5,    # [rad]
            'FR_calf_joint': -1.5,  # [rad]
            'RR_calf_joint': -1.5,    # [rad]
        }

        start_joint_angles = { # = target angles [rad] when stand still
            'FL_hip_joint': 0.0,   # [rad]
            'RL_hip_joint': 0.0,   # [rad]
            'FR_hip_joint': 0.0 ,  # [rad]
            'RR_hip_joint': 0.0,   # [rad]

            'FL_thigh_joint': 0.9,     # [rad]
            'RL_thigh_joint': 0.9,   # [rad]
            'FR_thigh_joint': 0.9,     # [rad]
            'RR_thigh_joint': 0.9,   # [rad]

            'FL_calf_joint': -1.8,   # [rad]
            'RL_calf_joint': -1.8,    # [rad]
            'FR_calf_joint': -1.8,  # [rad]
            'RR_calf_joint': -1.8,    # [rad]
        }


    class control( LeggedRobotCfg.control ):
        # PD Drive parameters:
        control_type = 'P'
        # stiffness = {'joint': 20.}  # [N*m/rad]
        # damping = {'joint': 0.5}     # [N*m*s/rad]
        stiffness = {'joint': 40.}  # [N*m/rad]
        damping = {'joint': 1.}     # [N*m*s/rad]
        # action scale: target angle = actionScale * action + defaultAngle
        action_scale = 0.25
        # decimation: Number of control action updates @ sim DT per policy DT
        decimation = 4
        hip_scale_reduction = 0.5

        use_filter = True

    class commands( LeggedRobotCfg.control ):
        curriculum = True
        max_curriculum = 1.0
        num_commands = 4  # default: lin_vel_x, lin_vel_y, ang_vel_yaw, heading (in heading mode ang_vel_yaw is recomputed from heading error)
        resampling_time = 10.  # time before command are changed[s]
        heading_command = True  # if true: compute ang vel command from heading error
        global_reference = False
# V3
        class ranges:
            # lin_vel_x = [-0.5, 0.5]  # min max [m/s]
            lin_vel_x = [-0.5, 0.6]
            lin_vel_y = [-0.5, 0.5]  # min max [m/s]
            ang_vel_yaw = [-1, 1]  # min max [rad/s]
            heading = [-3.14, 3.14]

    # class commands( LeggedRobotCfg.control ):
    #     curriculum = False
    #     max_curriculum = 1.
    #     num_commands = 4  # default: lin_vel_x, lin_vel_y, ang_vel_yaw, heading (in heading mode ang_vel_yaw is recomputed from heading error)
    #     resampling_time = 10.  # time before command are changed[s]
    #     heading_command = True  # if true: compute ang vel command from heading error
    #     global_reference = False

    #     class ranges:
    #         lin_vel_x = [-1, 1]  # min max [m/s]
    #         lin_vel_y = [-1, 1]  # min max [m/s]
    #         ang_vel_yaw = [-1, 1]  # min max [rad/s]
    #         heading = [-3.14, 3.14]

    class asset( LeggedRobotCfg.asset ):
        # file = '{ROOT_DIR}/resources/go2/urdf/go2.urdf'
        # file = '{ROOT_DIR}/resources/go1/urdf/go1.urdf'
        file = '{ROOT_DIR}/resources/go11/urdf/go1.urdf'
        foot_name = "foot"
        name = "go1"
        penalize_contacts_on = ["thigh", "calf"]#惩罚触地的部位 小腿和大腿
        terminate_after_contacts_on = ["base"]#base躯干接地直接重启
        self_collisions = 0 # 1 to disable, 0 to enable...bitwise filter 允许机器人“自己撞自己”
        # self_collisions = 1 # 1 to disable, 0 to enable...bitwise filter 允许机器人“自己撞自己”
        flip_visual_attachments = True 
  
        collapse_fixed_joints = True

    class rewards( LeggedRobotCfg.rewards ):
        soft_dof_pos_limit = 0.9 #软限制 当电机转速 电机输出力矩处于90%以下 不进行惩罚
        # soft_dof_vel_limit = 0.9
        # soft_torque_limit = 0.9
        # base_height_target = 0.34
        # clearance_height_target = -0.24

        #V3
        base_height_target = 0.30#go1的非常标准且舒服的站立高度
        #如果是以机械狗躯干(Base)为原点（Z=0）base_height_target离地0.30米 那么地面相对于机身就是Z=-0.30
        clearance_height_target = -0.16#抬腿14cm
        # clearance_height_target = -0.22#离地八厘米

        only_positive_rewards = True#只有正的奖励 防止狗自杀
        #V3
        class scales( LeggedRobotCfg.rewards.scales ):
            # foot_clearance = -1
            # foot_mirror = -0.1
            # foot_slide = -0.1

            foot_clearance = -0.5#惩罚抬腿高度不达标
            foot_mirror = -0.05#对称性惩罚 要求机械狗的左腿和右腿 前腿和后退在特定的步态保持动作的对称性
            foot_slide = -0.05#真机部署的神器！ 它惩罚脚在“接触地面”的期间发生水平方向的滑动。
            collision = -1#非法碰撞惩罚 除了脚底版意外的部位碰到地面 就会扣分
            base_height = -10.0
            stumble = -0.05#绊脚惩罚。通常用于检测脚掌的“侧面”是否受到了撞击（比如抬腿时踢到了台阶或者墙壁）
            # #Debug
            # dof_pos_limits = -10.0
            # dof_vel_limits = -0.001
            # torque_limits = -0.00002
            # feet_air_time = 0.5


    class domain_rand( LeggedRobotCfg.domain_rand):
        randomize_friction = True
        #friction_range = [0.2, 2.75]
        friction_range = [0.2, 1.25]
        randomize_restitution = False
        restitution_range = [0.0,1.0]
        randomize_base_mass = True
        #added_mass_range = [-1., 3.]
        added_mass_range = [-1, 2.]
        randomize_base_com = True
        added_com_range = [-0.05, 0.05]
        push_robots = True
        push_interval_s = 15
        max_push_vel_xy = 1

        randomize_motor = True
        motor_strength_range = [0.9, 1.1]

        randomize_kpkd = True
        kp_range = [0.9,1.1]
        kd_range = [0.9,1.1]
        #延迟随机化（解决 Sim-to-Real 的核心） 指令延迟
        randomize_lag_timesteps = True
        lag_timesteps = 3
        #外部干扰
        disturbance = True
        disturbance_range = [-30.0, 30.0]
        disturbance_interval = 8
        #V2
        # randomize_lag_vision = False
        randomize_lag_vision = True
        lag_vision = 5#randint(0,lag_vision)
        # randomize_initial_joint_pos = True
        # initial_joint_pos_range = [0.5, 1.5]
    
    class depth( LeggedRobotCfg.depth):
        use_camera = False
        # use_camera = True
        camera_num_envs = 192
        camera_terrain_num_rows = 10
        camera_terrain_num_cols = 20

        position = [0.27, 0, 0.03]  # front camera 相机安装的位置
        angle = [-5, 5]  # positive pitch down

        update_interval = 1  # 5 works without retraining, 8 worse

        original = (106, 60)
        resized = (87, 58)
        horizontal_fov = 87
        buffer_len = 2
        
        near_clip = 0
        far_clip = 2
        dis_noise = 0.0
        
        scale = 1
        invert = True
    #Safe RL    costs（代价/约束）
    class costs:
        class scales:
            pos_limit = 0.1# soft_dof_pos_limit = 1.
            torque_limit = 0.1
            dof_vel_limits = 0.1
            #foot_slide = 1
            #foot_nocontact_regular = 1
            #feet_air_time = 1
            #foot_mirror = 0.1
            # trot_contact=0.1
            # stand_still=0.1
            # #idol_contact = 0.1
            # #idol_contact = 0.1
            #base_height = 0.1
            # foot_swing_clearance = 1
            #acc_smoothness = 0.1
        #d_values：约束的阈值（Threshold）
        class d_values:
            pos_limit = 0.0
            torque_limit = 0.0
            dof_vel_limits = 0.0
            #foot_slide = 0.0
            #foot_nocontact_regular = 0.0
            #feet_air_time = 0.0
            #foot_mirror = 2.0
            # trot_contact= 5.0
            # stand_still = 0.0
            # #idol_contact = 0.0
            # #idol_contact = 0.0
            #base_height = 0.0
            # foot_swing_clearance = 0.0
            #acc_smoothness = 2.0

    class cost:
        num_costs = 3
    
    class terrain(LeggedRobotCfg.terrain):
        mesh_type = 'trimesh'  # "heightfield" # none, plane, heightfield or trimesh
        measure_heights = True
        include_act_obs_pair_buf = False

class Go1ConstraintHimRoughCfgPPO( LeggedRobotCfgPPO ):
    class algorithm( LeggedRobotCfgPPO.algorithm ):
        entropy_coef = 0.01
        learning_rate = 1e-3
        max_grad_norm = 1
        num_learning_epochs = 5
        num_mini_batches = 4 # mini batch size = num_envs*nsteps / nminibatches
        cost_value_loss_coef = 1
        cost_viol_loss_coef = 1

    class policy( LeggedRobotCfgPPO.policy):
        init_noise_std = 1.0
        continue_from_last_std = True
        scan_encoder_dims = None#[128, 64, 32]
        actor_hidden_dims = [512, 256, 128]
        critic_hidden_dims = [512, 256, 128]
        #priv_encoder_dims = [64, 20]
        priv_encoder_dims = []
        activation = 'elu' # can be elu, relu, selu, crelu, lrelu, tanh, sigmoid
        # only for 'ActorCriticRecurrent':
        rnn_type = 'lstm'
        rnn_hidden_size = 512
        rnn_num_layers = 1

        tanh_encoder_output = False
        num_costs = 3

        teacher_act = True#开启标志位
        imi_flag = True
        
      
    class runner( LeggedRobotCfgPPO.runner ):
        run_name = 'test_barlowtwins'
        # experiment_name = 'rough_go2_constraint'
        experiment_name = 'rough_go1_constraint'
        policy_class_name = 'ActorCriticBarlowTwins'
        runner_class_name = 'OnConstraintPolicyRunner'
        algorithm_class_name = 'NP3O'
        #V2        
        max_iterations = 10000  
        num_steps_per_env = 24
        resume = True
        # resume = False
        resume_path = 'logs/rough_go1_constraint/Kp40/model_10000.pt'
 

  
