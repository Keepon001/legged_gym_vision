from .base_config  import BaseConfig

class LeggedRobotCfg(BaseConfig):
    class env:
        num_envs = 4096

        n_scan = 132
        n_priv_latent = 4 + 1 + 12 + 12 + 6 
        n_proprio = 46
        history_len = 10

        num_observations = n_proprio + n_scan + history_len*n_proprio + n_priv_latent 
        num_privileged_obs = None # if not None a priviledge_obs_buf will be returned by step() (critic obs for assymetric training). None is returned otherwise 
        num_actions = 12#动作空间的维度
        env_spacing = 3.  # not used with heightfields/trimeshes 并行环境之间的物理间距
        send_timeouts = True # send time out information to the algorithm
        episode_length_s = 20 # episode length in seconds 每回合持续20s

        history_encoding = True#开启历史信息编码

        include_foot_contacts = True#脚端接触状态(是否加入观测)
        contact_buf_len = 100#接触缓冲区的长度

    class cost:
        num_costs = 1
    
    class depth:
        use_camera = False
        camera_num_envs = 192#让192个环境渲染相机画面 如果4096个同时 显存会直接爆炸
        camera_terrain_num_rows = 10
        camera_terrain_num_cols = 20

        position = [0.27, 0, 0.03]  # front camera 相机相对于机器狗躯干的相对位置
        angle = [-5, 5]  # positive pitch down相机的俯仰角
        #相机画面的更新频率。每过 5 个物理仿真步才刷新一次画面
        update_interval = 5  # 5 works without retraining, 8 worse

        original = (106, 60)#仿真器渲染出的原始深度图分辨率
        resized = (87, 58)#为了适配后续的 CNN（卷积神经网络）结构，将图像缩放到的最终尺寸
        horizontal_fov = 87#水平视场角 87 度
        buffer_len = 2#将连续的 2 帧深度图叠在一起输入给网络
        #相机的有效探测距离。只能看清眼前 0 到 2 米的地形
        near_clip = 0
        far_clip = 2

        dis_noise = 0.0
        
        scale = 1
        #反转深度数据。通常是将“距离越近数值越小”反转为“距离越近数值越大（信号越强烈）”，这往往更有利于神经网络提取避障特征。
        invert = True

    class terrain:
        mesh_type = 'trimesh'  # "heightfield" # none, plane, heightfield or trimesh地形的3D网格类型
        horizontal_scale = 0.1  # [m]水平方向每0.1m一个点
        vertical_scale = 0.005  # [m]垂直方向每0.005m一个点
        border_size = 25  # [m]地形的最外围边界
        curriculum = True#开启课程学习
        #物理材质属性 
        static_friction = 1.0#地面的静摩擦力
        dynamic_friction = 1.0#动摩擦力
        restitution = 0.#弹性系数

        # rough terrain only:
        measure_heights = True#开启地形高度扫描
        include_act_obs_pair_buf = False
        measured_points_x = [-0.8, -0.7, -0.6, -0.5, -0.4, -0.3, -0.2, -0.1, 0., 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7,
                             0.8]  # 1mx1.6m rectangle (without center line)
        measured_points_y = [-0.5, -0.4, -0.3, -0.2, -0.1, 0., 0.1, 0.2, 0.3, 0.4, 0.5]

        # measured_points_x = [-0.45, -0.3, -0.15, 0, 0.15, 0.3, 0.45, 0.6, 0.75, 0.9, 1.05, 1.2] # 1mx1.6m rectangle (without center line)
        # measured_points_y = [-0.75, -0.6, -0.45, -0.3, -0.15, 0., 0.15, 0.3, 0.45, 0.6, 0.75]

        selected = False  # select a unique terrain type and pass all arguments
        terrain_kwargs = None  # Dict of arguments for selected terrain
        max_init_terrain_level = 5  # starting curriculum state 最大初始难度 地形有10rows 难度等级0-9
        # max_init_terrain_level = 3  # starting curriculum state 最大初始难度 地形有10rows 难度等级0-9
        terrain_length = 8.#每一个小地形区块（Sub-terrain）的大小是 8米 * 8米。
        terrain_width = 8.
        num_rows = 10  # number of terrain rows (levels)
        num_cols = 20  # number of terrain cols (types)
        #地形种类的比例分配 10%平滑斜坡 (smooth slope) 
        # 35% (7列)：上台阶 (stairs up) —— 占比最大，说明你的任务重点在爬楼梯。
        # terrain types: [smooth slope, rough slope, stairs up, stairs down, discrete]
        # terrain_proportions = [0.1, 0.1, 0.35, 0.25, 0.2]

        terrain_proportions = [0.1, 0.1, 0.20, 0.15, 0.2, 0.0, 0.0, 0.0, 0.25]
        # terrain_proportions = [
        # 0.05,  # smooth slope  -> 水泥平地 (缓冲过渡)
        # 0.05,  # rough slope   -> 碎石路面
        # 0.10,  # stairs up     -> 工业检修上行台阶
        # 0.10,  # stairs down   -> 工业检修下行台阶
        # 0.15,  # discrete      -> 散落设备基座
        # 0.15,  # stepping stones -> 规则检修通道踏脚石
        # 0.25,  # gap           -> 电缆沟 (缺失盖板) 
        # 0.15   # pit           -> 积水坑洞
        # ]  # sum=1.00, 8个元素→7个边界+1个else


        # trimesh only:
        #（仅限 trimesh）斜坡阈值。在生成台阶地形时，如果墙面有些许倾斜（超过 0.75），代码会强行把它“拉直”成 90 度的垂直墙壁
        slope_treshold = 0.75  # slopes above this threshold will be corrected to vertical surfaces

    class commands:
        curriculum = False
        max_curriculum = 1.#幅度大小前后1m/s
        #这 4 个数字分别是：期望的X轴速度（前进/后退）、期望的Y轴速度（横移）、期望的偏航角速度（原地打转）、期望的朝向（Heading）
        num_commands = 4  # default: lin_vel_x, lin_vel_y, ang_vel_yaw, heading (in heading mode ang_vel_yaw is recomputed from heading error)
        resampling_time = 10.  # time before command are changed[s]每隔10秒会随机更换一次指令
        heading_command = True  # if true: compute ang vel command from heading error
        #使用局部坐标系
        global_reference = False#系统发出的速度指令是相对于“机器人自己的身体”的，而不是相对于世界地图的

        class ranges:#指令的随机范围
            lin_vel_x = [-1.0, 1.0]  # min max [m/s]
            lin_vel_y = [-1.0, 1.0]  # min max [m/s]
            ang_vel_yaw = [-1, 1]  # min max [rad/s]
            heading = [-3.14, 3.14]

    class init_state:
        pos = [0.0, 0.0, 1.]  # x,y,z [m]
        rot = [0.0, 0.0, 0.0, 1.0]  # x,y,z,w [quat]
        lin_vel = [0.0, 0.0, 0.0]  # x,y,z [m/s]
        ang_vel = [0.0, 0.0, 0.0]  # x,y,z [rad/s]
        default_joint_angles = {  # target angles when action = 0.0
            "joint_a": 0.,
            "joint_b": 0.}

    class control:
        control_type = 'P'  # P: position, V: velocity, T: torques
        # PD Drive parameters:
        stiffness = {'joint_a': 10.0, 'joint_b': 15.}  # [N*m/rad]
        damping = {'joint_a': 1.0, 'joint_b': 1.5}  # [N*m*s/rad]
        # action scale: target angle = actionScale * action + defaultAngle
        action_scale = 0.5
        # decimation: Number of control action updates @ sim DT per policy DT
        decimation = 4#抽取率/降采样 (decimation)
        #是否对动作输出进行一阶低通滤波。如果开启，可以滤掉网络输出的高频噪声，让电机动作更顺滑，延长寿命。
        use_filter = False
        hip_scale_reduction = 1#髋关节缩放削减

    class asset:
        file = ""#URDF文件的路径
        name = "legged_robot"  # actor name
        #指定机器人的脚步实体的名称 系统通过这个名字来确定那部分身体应该计算触地力
        foot_name = "None"  # name of the feet bodies, used to index body state and contact force tensors
        penalize_contacts_on = []#惩罚触地的部位 通常把大腿(thigh)或小腿(calf)放进去 强迫它学会走路
        terminate_after_contacts_on = []#重置开关 这个部位碰到地面 直接重启
        disable_gravity = False#开启重力

        collapse_fixed_joints = True  # merge bodies connected by fixed joints. Specific fixed joints can be kept by adding " <... dont_collapse="true">
        fix_base_link = False  # fixe the base of the robot
        #3 代表 Effort（力矩控制）模式 
        default_dof_drive_mode = 3  # see GymDofDriveModeFlags (0 is none, 1 is pos tgt, 2 is vel tgt, 3 effort)
        #是否允许机器人“自己撞自己”（如左腿踢到右腿） 0 开启
        self_collisions = 0  # 1 to disable, 0 to enable...bitwise filter
        #将碰撞体中的“圆柱体”换成“胶囊体” 使用胶囊体可以有效减少机器人脚尖卡进地面缝隙的情况
        replace_cylinder_with_capsule = True  # replace collision cylinders with capsules, leads to faster/more stable simulation
        flip_visual_attachments = True  # Some .obj meshes must be flipped from y-up to z-up

        density = 0.001
        angular_damping = 0.
        linear_damping = 0.
        max_angular_velocity = 1000.
        max_linear_velocity = 1000.
        armature = 0.
        thickness = 0.01

    class domain_rand:
        randomize_friction = True#摩擦力随机化
        friction_range = [0.6, 2.]
        randomize_base_mass = True#额外增加 0 到 3kg 的随机负载
        added_mass_range = [0., 3.]
        randomize_base_com = True#质心（Center of Mass）偏移
        added_com_range = [-0.2, 0.2]
        #外部干扰 每隔 15 秒，系统会给机器人一个随机方向的力，瞬间改变它 1m/s 的速度
        push_robots = True
        push_interval_s = 15
        max_push_vel_xy = 1
        #执行器（电机）随机化
        randomize_motor = True
        motor_strength_range = [0.8, 1.2]
        #延迟随机化（解决 Sim-to-Real 的核心） 指令延迟
        randomize_lag_timesteps = True
        lag_timesteps = 6
        #更复杂的动作缓冲区延迟
        # delay_update_global_steps = 24 * 8000
        # action_delay = False
        # action_curr_step = [1, 1]
        # action_curr_step_scratch = [0, 1]
        # action_delay_view = 1
        # action_buf_len = 5

    class rewards:
        class scales:
            # termination = -0.0 #legged_gym中config文件的
            #核心目标
            tracking_lin_vel = 1.0
            tracking_ang_vel = 0.5
            powers = -2e-5
            lin_vel_z = -2.0
            ang_vel_xy = -0.05
            dof_acc = -2.5e-7
            base_height = -1.0
            action_rate = -0.01
            action_smoothness=-0.01
            foot_clearance= -0.01
            orientation=-0.2


        only_positive_rewards = True  # if true negative total rewards are clipped at zero (avoids early termination problems)
        tracking_sigma = 0.25  # tracking reward = exp(-error^2/sigma)
        soft_dof_pos_limit = 1.  # percentage of urdf limits, values above this limit are penalized
        soft_dof_vel_limit = 1.
        soft_torque_limit = 1.
        base_height_target = 1.#机器人正常情况下的高度
        max_contact_force = 100.  # forces above this value are penalized

    class normalization:
        class obs_scales:
            lin_vel = 2.0
            ang_vel = 0.25
            dof_pos = 1.0#关节位置
            dof_vel = 0.05#关节速度
            height_measurements = 5.0#地形高度测量
        clip_observations = 100.#神经网络的阶段保护
        #clip_actions = 1.2
        clip_actions = 100
        #action_scale = 0.5 100*0.5=50弧度 彻底放开了对神经网络输出的物理束缚

    class noise:
        add_noise = True
        noise_level = 1.0  # scales other values
        class noise_scales:
            dof_pos = 0.01#关节角度
            dof_vel = 1.5#关节速度#V2
            lin_vel = 0.1
            ang_vel = 0.2
            gravity = 0.05
            height_measurements = 0.02#地形高度
            contact_states = 0.05#触地状态

    # viewer camera:    Isaac Gym 3D 仿真画面的“导演摄像机”
    class viewer:
        ref_env = 0
        pos = [10, 0, 6]  # [m]
        lookat = [11., 5, 3.]  # [m]

    #定义Issac Gym仿真世界最底层的物理学定律
    class sim:
        dt = 0.005#物理引擎的步长 0.005 物理世界200hz
        substeps = 1
        gravity = [0., 0., -9.81]  # [m/s^2]
        up_axis = 1  # 0 is y, 1 is z

        class physx:
            num_threads = 10#分配给 CPU 计算物理的线程数
            solver_type = 1  # 0: pgs, 1: tgs
            num_position_iterations = 4#检查位置传模
            num_velocity_iterations = 0#速度异常
            contact_offset = 0.01  # [m]接触偏移
            rest_offset = 0.0  # [m]
            bounce_threshold_velocity = 0.5  # 0.5 [m/s]弹力触发阈值
            max_depenetration_velocity = 1.0
            max_gpu_contact_pairs = 2 ** 23  # 2**24 -> needed for 8000 envs and more
            default_buffer_size_multiplier = 5
            contact_collection = 2  # 0: never, 1: last sub-step, 2: all sub-steps (default=2)

class LeggedRobotCfgPPO(BaseConfig):
    seed = 1
    runner_class_name = 'OnPolicyRunner'
 
    class policy:
        init_noise_std = 1.0
        continue_from_last_std = True
        scan_encoder_dims = [128, 64, 32]#地形Encoder0
        actor_hidden_dims = [512, 256, 128]#Actor网络
        critic_hidden_dims = [512, 256, 128]#Critic网络
        priv_encoder_dims = [64, 20]#特权信息64 尽管encoder变为20维度
        activation = 'elu' # can be elu, relu, selu, crelu, lrelu, tanh, sigmoid激活函数
        # only for 'ActorCriticRecurrent':
        rnn_type = 'lstm'
        rnn_hidden_size = 512
        rnn_num_layers = 1

        tanh_encoder_output = False
    
    class algorithm:
        # training params
        value_loss_coef = 1.0
        use_clipped_value_loss = True
        clip_param = 0.2
        entropy_coef = 0.01
        num_learning_epochs = 5
        num_mini_batches = 4 # mini batch size = num_envs*nsteps / nminibatches
        learning_rate = 1.e-3 #5.e-4
        schedule = 'adaptive' # could be adaptive, fixed 自适应学习率
        gamma = 0.99
        lam = 0.95
        desired_kl = 0.01
        max_grad_norm = 1.
        # dagger params     DAgger（数据集聚合）算法参数
        dagger_update_freq = 20
        priv_reg_coef_schedual = [0, 0.1, 2000, 3000]
        priv_reg_coef_schedual_resume = [0, 0.1, 0, 1]
    
    class depth_encoder:
        if_depth = LeggedRobotCfg.depth.use_camera
        depth_shape = LeggedRobotCfg.depth.resized
        buffer_len = LeggedRobotCfg.depth.buffer_len
        hidden_dims = 512
        learning_rate = 1.e-3
        num_steps_per_env = LeggedRobotCfg.depth.update_interval * 24

    class runner:#(训练流程总控)
        policy_class_name = 'ActorCriticRMA'
        runner_class_name = 'OnPolicyRunner'
        algorithm_class_name = 'PPO'
        num_steps_per_env = 24 # per iteration 每次迭代搜集多少步的数据进行反思
        max_iterations = 500 # number of policy updates最大训练迭代次数

        # logging
        save_interval = 100 # check for potential saves every this many iterations
        experiment_name = 'rough_a1'
        run_name = ''
        # load and resume
        resume = False
        resume_path = None # updated from load_run and chkpt
    