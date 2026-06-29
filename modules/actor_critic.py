import numpy as np

import torch
import torch.nn as nn
from torch.distributions import Normal
import torch.nn.functional as F 
from modules.common_modules import MAE, VQVAE, VQVAE_CNN, VQVAE_EMA, VQVAE_RNN, AutoEncoder, BetaVAE, CnnHistoryEncoder, MixedLayerNormMlp, MixedLipMlp, MixedMlp, RnnBarlowTwinsStateHistoryEncoder, RnnDoubleHeadEncoder, RnnEncoder, RnnStateHistoryEncoder, StateHistoryEncoder, VQVAE_Trans, VQVAE_vel, VQVAE_vel_conv, get_activation, mlp_batchnorm_factory, mlp_factory, mlp_layernorm_factory
from modules.normalizer import EmpiricalNormalization
from modules.transformer_modules import ActionCausalTransformer, StateCausalClsTransformer, StateCausalHeadlessTransformer, StateCausalTransformer
from modules.common_modules import CnnEncoder,CnnDecoder

class Config:
    def __init__(self):
        self.n_obs = 45
        self.block_size = 9
        self.n_action = 45+3
        self.n_layer: int = 4
        self.n_head: int = 4
        self.n_embd: int = 32
        self.dropout: float = 0.0
        self.bias: bool = True

class CnnActor(nn.Module):
    def __init__(self,
                 num_prop,
                 num_hist,
                 num_actions,
                 priv_encoder_output_dim,
                 actor_hidden_dims=[256, 256, 256],
                 activation='elu'):
        super(CnnActor,self).__init__()
        self.num_prop = num_prop
        self.num_hist = num_hist
        self.num_actions = num_actions
        self.priv_encoder_output_dim = priv_encoder_output_dim
        self.activation = activation#激活函数
        self.history_encoder = StateHistoryEncoder(activation, num_prop, num_hist, priv_encoder_output_dim)
        self.actor_layers = mlp_factory(activation,num_prop+priv_encoder_output_dim,num_actions,actor_hidden_dims,last_act=False)
        self.actor = nn.Sequential(*self.actor_layers)
    
    def forward(self,obs,hist):
        latent = self.history_encoder(hist)#studet对历史数据估计压缩的priv_encoder_output_dim环境特权信息
        backbone_input = torch.cat([obs,latent], dim=1)#num_prop+priv_encoder_output_dim 48+47
        mean = self.actor(backbone_input)#全连接神经网络（MLP） 
        return mean
    
class RnnActor(nn.Module):
    def __init__(self,
                 num_prop,
                 encoder_dims,
                 decoder_dims,
                 actor_dims,
                 encoder_output_dim,
                 hidden_dim,
                 num_actions,
                 activation,) -> None:
        super(RnnActor,self).__init__()
        self.rnn_encoder = RnnStateHistoryEncoder(activation_fn=activation,
                                                  input_size=num_prop,
                                                  encoder_dims=encoder_dims,
                                                  hidden_size=hidden_dim,
                                                  output_size=encoder_output_dim)
        self.next_state_decoder =nn.Sequential(*mlp_factory(activation=activation,
                                              input_dims=hidden_dim,
                                              out_dims=num_prop+7,
                                              hidden_dims=decoder_dims))

        self.actor = nn.Sequential(*mlp_factory(activation=activation,
                                 input_dims=hidden_dim + num_prop,
                                 out_dims=num_actions,
                                 hidden_dims=actor_dims))

    def forward(self,obs,obs_hist):
        obs_hist_full = torch.cat([
                obs_hist[:,1:,:],
                obs.unsqueeze(1)
            ], dim=1)
        latents = self.rnn_encoder(obs_hist_full)
        actor_input = torch.cat([latents[:,-1,:],obs],dim=-1)
        mean  = self.actor(actor_input)
        return mean

    def predict_next_state(self,obs_hist):
        # self.rnn_encoder.reset_hidden()
        latents = self.rnn_encoder(obs_hist)
        predicted = self.next_state_decoder(latents[:,-1,:])
        return predicted
    
class RnnBarlowTwinsActor(nn.Module):
    def __init__(self,
                 num_prop,
                 num_hist,
                 obs_encoder_dims,
                 rnn_encoder_dims,
                 actor_dims,
                 latent_dim,
                 num_actions,
                 activation) -> None:
        super(RnnBarlowTwinsActor,self).__init__()
        self.rnn_encoder = RnnBarlowTwinsStateHistoryEncoder(activation_fn=activation, 
                                                             input_size=num_prop, 
                                                             encoder_dims=rnn_encoder_dims,
                                                             hidden_size=64,
                                                             output_size=latent_dim+3)

        self.actor = nn.Sequential(*mlp_factory(activation=activation,
                                 input_dims=latent_dim + num_prop + 3,
                                 out_dims=num_actions,
                                 hidden_dims=actor_dims))
        # self.actor = MixedMlp(input_size=num_prop,
        #                       latent_size=latent_dim+3,
        #                       hidden_size=128,
        #                       num_actions=num_actions,
        #                       num_experts=4)

        self.obs_encoder = nn.Sequential(*mlp_factory(activation=activation,
                                 input_dims=num_prop,
                                 out_dims=latent_dim,
                                 hidden_dims=obs_encoder_dims))
        
        self.bn = nn.BatchNorm1d(latent_dim,affine=False)

    def forward(self,obs,obs_hist):
        # with torch.no_grad():
        obs_hist_full = torch.cat([
                obs_hist[:,1:,:],
                obs.unsqueeze(1)
            ], dim=1)
        b,_,_ = obs_hist_full.size()
        latents = self.rnn_encoder(obs_hist_full)
        actor_input = torch.cat([latents,obs],dim=-1)
        mean  = self.actor(actor_input)
        #mean  = self.actor(latents,obs)
        return mean
    
    def BarlowTwinsLoss(self,obs,obs_hist,priv,weight):
        b = obs.size()[0]
        predicted = self.rnn_encoder(obs_hist)
        hist_latent = predicted[:,3:]
        priv_latent = predicted[:,:3]

        obs_latent = self.obs_encoder(obs)

        c = self.bn(hist_latent).T @ self.bn(obs_latent)
        c.div_(b)

        on_diag = torch.diagonal(c).add_(-1).pow_(2).sum()
        off_diag = off_diagonal(c).pow_(2).sum()

        priv_loss = F.mse_loss(priv_latent,priv)
        loss = on_diag + weight*off_diag + 0.005*priv_loss
        return loss
    
class RnnBarlowTwinsLipActor(nn.Module):
    def __init__(self,
                 num_prop,
                 num_hist,
                 obs_encoder_dims,
                 rnn_encoder_dims,
                 actor_dims,
                 latent_dim,
                 num_actions,
                 activation) -> None:
        super(RnnBarlowTwinsLipActor,self).__init__()
        self.rnn_encoder = RnnBarlowTwinsStateHistoryEncoder(activation_fn=activation, 
                                                             input_size=num_prop, 
                                                             encoder_dims=rnn_encoder_dims,
                                                             hidden_size=64,
                                                             output_size=64,
                                                             final_output_size=latent_dim+7)

        self.actor = MixedLipMlp(input_size=num_prop,
                              latent_size=latent_dim+7,
                              hidden_size=64,
                              num_actions=num_actions,
                              num_experts=8)

        
        self.obs_encoder = nn.Sequential(*mlp_factory(activation=activation,
                                 input_dims=num_prop,
                                 out_dims=latent_dim,
                                 hidden_dims=obs_encoder_dims))
        
        self.bn = nn.BatchNorm1d(latent_dim,affine=False)

    def forward(self,obs,obs_hist):
        # with torch.no_grad():
        obs_hist_full = torch.cat([
                obs_hist[:,1:,:],
                obs.unsqueeze(1)
            ], dim=1)
        b,_,_ = obs_hist_full.size()
        latents = self.rnn_encoder(obs_hist_full[:,5:,:])
        #actor_input = torch.cat([latents,obs],dim=-1)
        # mean  = self.actor(actor_input)
        mean  = self.actor(latents,obs)
        return mean
    
    def BarlowTwinsLoss(self,obs,obs_hist,priv,weight):
        b = obs.size()[0]
        predicted = self.rnn_encoder(obs_hist[:,5:,:])
        hist_latent = predicted[:,7:]
        priv_latent = predicted[:,:7]

        obs_latent = self.obs_encoder(obs)

        c = self.bn(hist_latent).T @ self.bn(obs_latent)
        c.div_(b)

        on_diag = torch.diagonal(c).add_(-1).pow_(2).sum()
        off_diag = off_diagonal(c).pow_(2).sum()

        priv_loss = F.mse_loss(priv_latent,priv)

        lip_gate_loss = self.actor.get_gate_lip_loss()
        loss = on_diag + weight*off_diag + 0.01*priv_loss + lip_gate_loss
        return loss

class MlpBarlowTwinsActor(nn.Module):
    def __init__(self,
                 num_prop,#num_prop-3
                 num_hist,#5
                 num_scan,#187
                 obs_encoder_dims,#[128,64]
                 mlp_encoder_dims,#[128,64]
                 actor_dims,#[512,256,128]
                 latent_dim,#16
                 num_actions,
                 activation) -> None:
        super(MlpBarlowTwinsActor,self).__init__()
        self.num_prop = num_prop
        self.num_hist = num_hist

        self.num_scan = num_scan

        self.obs_normalizer = EmpiricalNormalization(shape=num_prop)
        
        self.mlp_encoder = nn.Sequential(*mlp_batchnorm_factory(activation=activation,
                                 input_dims=num_prop*num_hist,
                                 out_dims=None,
                                 hidden_dims=mlp_encoder_dims))
        # self.cnn_encoder = CnnHistoryEncoder(num_prop,10,latent_dim)
        
        self.latent_layer = nn.Sequential(nn.Linear(mlp_encoder_dims[-1],32),
                                          nn.BatchNorm1d(32),
                                          nn.ELU(),
                                          nn.Linear(32,latent_dim))
        self.vel_layer = nn.Linear(mlp_encoder_dims[-1],3)

        #V1  定义网络
        #activation = ELU
        # self.scan_encoder = CnnEncoder(output_dims=32)
        # self.scan_decoder = CnnDecoder(input_dims=32)

        self.scan_encoder = nn.Sequential(*mlp_factory(activation=activation,
                                                       input_dims=num_scan,
                                                       out_dims=32,
                                                       hidden_dims=[128,64]))
        self.scan_decoder = nn.Sequential(*mlp_factory(activation=activation,
                                                       input_dims=32,
                                                       out_dims=num_scan,
                                                       hidden_dims=[64,128]))
        # self.scan_encoder = nn.Sequential(*mlp_factory(activation=activation,
        #                                                input_dims=num_scan,
        #                                                out_dims=64,
        #                                                hidden_dims=[128]))
        # self.scan_decoder = nn.Sequential(*mlp_factory(activation=activation,
        #                                                input_dims=64,
        #                                                out_dims=num_scan,
        #                                                hidden_dims=[128]))
        # self.position_layer = nn.Linear(num_prop,3)
        self.position_layer = nn.Linear(num_prop,12)
        
        self.scan_layer = nn.Sequential(*mlp_factory(activation=activation,
                                                     input_dims=num_prop + 32 + 12,
                                                     out_dims=32,
                                                     hidden_dims=[64]))
        
        # #V4 GRU
        # self.scan_encoder = nn.Sequential(*mlp_factory(activation=activation,
        #                                                input_dims=num_scan,
        #                                                out_dims=32,
        #                                                hidden_dims=[128,64]))
        # self.proprio_encoder = nn.Sequential(*mlp_factory(activation=activation,
        #                                                input_dims=num_prop,
        #                                                out_dims=32,
        #                                                hidden_dims=[64]))
        # #跨模态时序记忆 GRU （32维视觉 + 32为本体 = 64为输入）
        # self.gru = nn.GRU(input_size=64, hidden_size=64, batch_first=True)
        # #足端间隙预测头
        # self.clearance_layer = nn.Sequential(*mlp_factory(activation=activation,
        #                                                   input_dims=64,
        #                                                   out_dims=4, # 预测4个脚底的高度
        #                                                   hidden_dims=[32]))
        
        # # Actor 输入: latent_dim(16) + num_prop(45) + vel(3) + GRU记忆(64) = 128
        # self.actor = nn.Sequential(*mlp_factory(activation=activation,
        #                          input_dims=latent_dim + num_prop + 3 + 64,
        #                          out_dims=num_actions,
        #                          hidden_dims=actor_dims))

        self.actor = nn.Sequential(*mlp_factory(activation=activation,
                                 input_dims=latent_dim + num_prop + 3 + 32,
                                 out_dims=num_actions,
                                 hidden_dims=actor_dims))
        

        # self.actor = nn.Sequential(*mlp_factory(activation=activation,
        #                          input_dims=latent_dim + num_prop + 3,
        #                          out_dims=num_actions,
        #                          hidden_dims=actor_dims))

        # self.actor = MixedMlp(input_size=num_prop,
        #                       latent_size=latent_dim+3,
        #                       hidden_size=128,
        #                       num_actions=num_actions,
        #                       num_experts=4)
        
        # self.vel_layer = nn.Sequential(*mlp_batchnorm_factory(activation=activation,
        #                          input_dims=64,
        #                          out_dims=3,
        #                          hidden_dims=[32]))
        
        # self.obs_encoder = nn.Sequential(*mlp_batchnorm_factory(activation=activation,
        #                          input_dims=num_prop,
        #                          out_dims=latent_dim,
        #                          hidden_dims=[64]))
        
        self.projector = nn.Sequential(*mlp_batchnorm_factory(activation=activation,
                                 input_dims=latent_dim,
                                 out_dims=64,
                                 hidden_dims=[64],
                                 bias=False))
        
        # self.history_encoder = StateHistoryEncoder(activation, num_prop, num_hist*2, 3,final_act=False)
        
        self.bn = nn.BatchNorm1d(64,affine=False)
#V1  forward
    def normalize(self,obs,obs_hist):
        obs = self.obs_normalizer(obs)
        obs_hist = self.obs_normalizer(obs_hist.reshape(-1,self.num_prop)).reshape(-1,10,self.num_prop)
        # obs_scan = EmpiricalNormalization(obs_scan)
        return obs,obs_hist

    def forward(self,obs,obs_hist,obs_scan):
        obs,obs_hist= self.normalize(obs,obs_hist)
        # with torch.no_grad():  滑动窗口
        obs_hist_full = torch.cat([
                obs_hist[:,1:,:],
                obs.unsqueeze(1)
            ], dim=1)
        b,_,_ = obs_hist_full.size()#提取batch大小
        # obs_hist_full = obs_hist_full[:,5:,:].view(b,-1)
        with torch.no_grad():
            latent = self.mlp_encoder(obs_hist_full[:,5:,:].reshape(b,-1))#64
            z = self.latent_layer(latent)#16
            vel = self.vel_layer(latent)#3
            #V1 为什么把这个放torch.no_grad 视觉就不起作用啊
            # scan_encoder_output = self.scan_encoder(obs_scan)
            # position_layer_output = self.position_layer(obs)
      
        scan_encoder_output = self.scan_encoder(obs_scan)
        position_layer_output = self.position_layer(obs)

        scan_layer_input = torch.cat([scan_encoder_output.detach(),position_layer_output.detach(),obs.detach()],dim = -1)
        # scan_layer_input = torch.cat([scan_encoder_output,position_layer_output.detach(),obs.detach()],dim = -1)

        scan_layer_output = self.scan_layer(scan_layer_input)

            # vel = self.history_encoder(obs_hist_full).detach()
            # #z = F.normalize(latents[:,3:],dim=-1,p=2).detach()
            # z = latents[:,3:].detach()
            # vel = latents[:,:3].detach()
        actor_input = torch.cat([vel.detach(),z.detach(),obs.detach(),scan_layer_output],dim=-1)
        # actor_input = torch.cat([vel.detach(),z.detach(),obs.detach()],dim=-1)
        mean  = self.actor(actor_input)
        # mean = self.actor(torch.cat([vel.detach(),z.detach()],dim=-1),obs.detach())
        return mean

    # #V4 引入GRU之后 obs_scan就不能是当前帧的(b,187) 必须具有时间维度
    # #obs_scan_hist 形状:(b,10,num_scan)
    # # def forward(self,obs,obs_hist,obs_scan):
    # def forward(self,obs,obs_hist,obs_scan_hist):
    #     obs,obs_hist= self.normalize(obs,obs_hist)
    #     # with torch.no_grad():  滑动窗口
    #     obs_hist_full = torch.cat([
    #             obs_hist[:,1:,:],
    #             obs.unsqueeze(1)
    #         ], dim=1)
    #     b,t,_ = obs_hist_full.size()#提取batch大小 时间维度t
    #     with torch.no_grad():
    #         latent = self.mlp_encoder(obs_hist_full[:,5:,:].reshape(b,-1))#64
    #         z = self.latent_layer(latent)#16
    #         vel = self.vel_layer(latent)#3
    #     # 注意：MLP 只能处理 2D 数据，所以我们要先把 batch 和 time 维度合并
    #     scan_flat = obs_scan_hist.reshape(b * t, -1)   # (b*10, 187)
    #     proprio_flat = obs_hist_full.reshape(b * t, -1) # (b*10, 45)

    #     scan_feat = self.scan_encoder(scan_flat)# 输出: (b*10, 32)
    #     proprio_feat = self.proprio_encoder(proprio_flat)# 输出: (b*10, 32)
    #     scan_feat = scan_feat.view(b, t, 32)                # (b, 10, 32)
    #     proprio_feat = proprio_feat.view(b, t, 32)                # (b, 10, 32)
    #     # 跨模态特征拼接 (在最后一维拼接)
    #     combined_feat = torch.cat([scan_feat, proprio_feat], dim=-1) # (b, 10, 64)
    #     # 送入 GRU，提取包含“防踩空直觉”的时序记忆   gru_out: (b, 10, 64)  h_n: (1, b, 64)
    #     # 取出最后的隐变量 h_n
    #     gru_out, h_n = self.gru(combined_feat)
    #     # 我们只需要 GRU 最后一个时间步的隐状态作为当前记忆
    #     memory_state = h_n.squeeze(0) # (b, 64)
    #     # 将 上半部的盲视属性(无梯度) + 当前本体(无梯度) + 强力记忆(带梯度) 拼接
    #     actor_input = torch.cat([
    #         vel.detach(), 
    #         z.detach(), 
    #         obs.detach(), 
    #         memory_state  # 这个绝对不能 detach，它是梯度回传给 GRU 的生命线！
    #     ], dim=-1)
        
    #     # 输出动作指令
    #     mean = self.actor(actor_input)
    #     # 【极其重要】: 必须把 memory_state 也 return 出去，
    #     # 因为在 PPO 算 Loss 的时候，你需要用 clearance_layer(memory_state) 去算足端间隙 Loss！
    #     return mean, memory_state

    # def BarlowTwinsLoss(self,obs,obs_hist,priv,weight):
    #     obs = obs.detach()
    #     obs_hist = obs_hist.detach()
        
    #     b = obs.size()[0]

    #     obs_hist = obs_hist[:,5:,:].reshape(b,-1)

    #     latent = self.mlp_encoder(obs_hist)
    #     z1 = self.latent_layer(latent)
    #     vel = self.vel_layer(latent.detach())

    #     z2 = self.obs_encoder(obs)

    #     z1 = self.projector(z1) 
    #     z2 = self.projector(z2)

    #     c = self.bn(z1).T @ self.bn(z1)
    #     c.div_(b)

    #     on_diag = torch.diagonal(c).add_(-1).pow_(2).sum()
    #     off_diag = off_diagonal(c).pow_(2).sum()

    #     priv_loss = F.mse_loss(vel,priv)

    #     loss = on_diag + weight*off_diag + priv_loss
        
    #     return loss

    def BarlowTwinsLoss(self,obs,obs_hist,priv,weight):
        obs,obs_hist = self.normalize(obs,obs_hist)

        obs = obs.detach()
        obs_hist = obs_hist.detach()

        obs_hist_full = torch.cat([
                obs_hist[:,1:,:],
                obs.unsqueeze(1)
            ], dim=1)
        b = obs.size()[0]

        # obs_hist = obs_hist[:,5:,:].reshape(b,-1)

        z1 = self.mlp_encoder(obs_hist_full[:,5:,:].reshape(b,-1))
        z2 = self.mlp_encoder(obs_hist[:,5:,:].reshape(b,-1))

        z1_l = self.latent_layer(z1)
        z1_v = self.vel_layer(z1)

        z2_l = self.latent_layer(z2)
        # z2_v = z2[:,:3]

        # z1_l = F.normalize(z1_l,dim=-1,p=2)
        # z2_l = F.normalize(z2_l,dim=-1,p=2)

        z1_l = self.projector(z1_l) 
        z2_l = self.projector(z2_l)

        c = self.bn(z1_l).T @ self.bn(z2_l)
        c.div_(b)

        on_diag = torch.diagonal(c).add_(-1).pow_(2).sum()
        off_diag = off_diagonal(c).pow_(2).sum()

        priv_loss = F.mse_loss(z1_v,priv)

        loss = on_diag + weight*off_diag + priv_loss
        
        return loss
# V1 定义loss函数
    def Position_Mseloss(self,obs,priv_position):
        # obs = self.normalize(obs)
        obs = self.obs_normalizer(obs).detach()
        position = self.position_layer(obs)
        loss = F.mse_loss(position,priv_position)
        return loss
    
    def Scan_layer_Mseloss(self,num_scan):
        num_scan = num_scan.detach()
        s_encoder = self.scan_encoder(num_scan)
        s_decoder = self.scan_decoder(s_encoder)
        # loss = F.mse_loss(num_scan,s_decoder)
        # 使用 L1 Loss，并在特征维度求和
        l1_matrix = F.l1_loss(num_scan, s_decoder, reduction='none')
        loss = l1_matrix.mean()
        return loss
# #V4 clearance_loss
#     def clearance_loss(self,memory_state,true_clearance_batch):
#         target_clearance = true_clearance_batch.detach()
#         pred_clearance = self.clearance_layer(memory_state)
#         loss = F.mse_loss(pred_clearance, target_clearance)
#         return loss
    
class MlpBVAEActor(nn.Module):
    def __init__(self,
                 num_prop,
                 num_hist,
                 obs_encoder_dims,
                 mlp_encoder_dims,
                 actor_dims,
                 latent_dim,
                 num_actions,
                 activation) -> None:
        super(MlpBVAEActor,self).__init__()


        self.actor = nn.Sequential(*mlp_factory(activation=activation,
                                 input_dims=latent_dim + num_prop +3,
                                 out_dims=num_actions,
                                 hidden_dims=actor_dims))
       
        self.Vae = BetaVAE(in_dim=num_hist*num_prop,beta=0.1)

    def forward(self,obs,obs_hist):
        # with torch.no_grad():
        obs_hist_full = torch.cat([
                obs_hist[:,1:,:],
                obs.unsqueeze(1)
            ], dim=1)
        b,_,_ = obs_hist_full.size()
        # obs_hist_full = obs_hist_full[:,5:,:].view(b,-1)
        with torch.no_grad():
            latents,predicted_vel = self.Vae.get_latent(obs_hist_full[:,5:,:].reshape(b,-1))
        actor_input = torch.cat([latents.detach(),predicted_vel.detach(),obs.detach()],dim=-1)
        mean  = self.actor(actor_input)
        return mean
    
    def VaeLoss(self,obs,obs_hist,priv):
        obs = obs.detach()
        obs_hist = obs_hist.detach()
        
        b = obs.size()[0]

        # obs_hist = obs_hist[:,5:,:].view(b,-1)
        recon,z, mu, log_var,predicted_vel  = self.Vae(obs_hist[:,5:,:].reshape(b,-1))
        loss = self.Vae.loss_fn(obs,recon,mu,log_var)
        mseloss = F.mse_loss(predicted_vel,priv)

        loss = loss + mseloss
        return loss

# class MlpVQVAEActor(nn.Module):
#     def __init__(self,
#                  num_prop,
#                  num_hist,
#                  obs_encoder_dims,
#                  mlp_encoder_dims,
#                  actor_dims,
#                  latent_dim,
#                  num_actions,
#                  activation) -> None:
#         super(MlpVQVAEActor,self).__init__()


#         self.actor = nn.Sequential(*mlp_factory(activation=activation,
#                                  input_dims=latent_dim + num_prop +3,
#                                  out_dims=num_actions,
#                                  hidden_dims=actor_dims))

#         # self.actor = MixedMlp(input_size=num_prop,
#         #                       latent_size=latent_dim+3,
#         #                       hidden_size=128,
#         #                       num_actions=num_actions,
#         #                       num_experts=4)
       
#         #self.Vae = VQVAE(in_dim=num_hist*num_prop,output_dim=187)
#         self.Vae = VQVAE_EMA(in_dim=num_hist*num_prop,output_dim=187)
#         self.history_encoder = StateHistoryEncoder(activation, num_prop, num_hist*2, 3,final_act=False)

#         # self.norm = nn.LayerNorm(num_prop + 3)

#     def forward(self,obs,obs_hist):
#         # with torch.no_grad():
#         obs_hist_full = torch.cat([
#                 obs_hist[:,1:,:],
#                 obs.unsqueeze(1)
#             ], dim=1)
#         b,_,_ = obs_hist_full.size()
#         # obs_hist_full = obs_hist_full[:,5:,:].view(b,-1)
#         with torch.no_grad():
#             latents = self.Vae.get_latent(obs_hist_full[:,5:,:].reshape(b,-1))
#             predicted_vel = self.history_encoder(obs_hist_full)

#         # normed = self.norm(torch.cat([predicted_vel.detach(),obs.detach()],dim=-1))
#         actor_input = torch.cat([latents.detach(),predicted_vel.detach(),obs.detach()],dim=-1)
#         # mean  = self.actor(torch.cat([latents.detach(),predicted_vel.detach()],dim=-1),obs.detach())
#         # actor_input = torch.cat([normed,obs.detach()],dim=-1)
#         mean  = self.actor(actor_input)
#         return mean
    
#     def VaeLoss(self,obs,obs_hist,priv,scan):
#         obs = obs.detach()
#         obs_hist = obs_hist.detach()
#         scan = scan.detach()

#         obs_hist_full = torch.cat([
#                 obs_hist[:,1:,:],
#                 obs.unsqueeze(1)
#             ], dim=1)
        
#         b = obs.size()[0]

#         # obs_hist = obs_hist[:,5:,:].view(b,-1)
#         recon,quantize,z,onehot_encode = self.Vae(obs_hist_full[:,5:,:].reshape(b,-1))
#         loss = self.Vae.loss_fn(scan,recon,quantize,z,onehot_encode) 
#         # recon,quantize,z = self.Vae(obs_hist_full[:,5:,:].reshape(b,-1))
#         predicted_vel = self.history_encoder(obs_hist)
#         # loss = self.Vae.loss_fn(scan,recon,quantize,z) 
#         mseloss = F.mse_loss(predicted_vel,priv)
#         loss = loss + mseloss

#         return loss
    
# class MlpVQVAEActor(nn.Module):
#     def __init__(self,
#                  num_prop,
#                  num_hist,
#                  obs_encoder_dims,
#                  mlp_encoder_dims,
#                  actor_dims,
#                  latent_dim,
#                  num_actions,
#                  activation) -> None:
#         super(MlpVQVAEActor,self).__init__()


#         self.actor = nn.Sequential(*mlp_factory(activation=activation,
#                                  input_dims=latent_dim + num_prop +3,
#                                  out_dims=num_actions,
#                                  hidden_dims=actor_dims))

#         # self.actor = MixedMlp(input_size=num_prop,
#         #                       latent_size=latent_dim+3,
#         #                       hidden_size=128,
#         #                       num_actions=num_actions,
#         #                       num_experts=4)
       
#         self.Vae = VQVAE_vel(in_dim=num_hist*num_prop)
#         # self.Vae = VQVAE_EMA(in_dim=num_hist*num_prop)

#         # self.history_encoder = StateHistoryEncoder(activation, num_prop, num_hist*2, 3,final_act=False)

#         # self.norm = nn.LayerNorm(num_prop + 3)

#     def forward(self,obs,obs_hist):
#         # with torch.no_grad():
#         obs_hist_full = torch.cat([
#                 obs_hist[:,1:,:],
#                 obs.unsqueeze(1)
#             ], dim=1)
#         b,_,_ = obs_hist_full.size()
#         # obs_hist_full = obs_hist_full[:,5:,:].view(b,-1)
#         with torch.no_grad():
#             latents,predicted_vel = self.Vae.get_latent(obs_hist_full[:,5:,:].reshape(b,-1))
#             # predicted_vel = self.history_encoder(obs_hist_full)

#         # normed = self.norm(torch.cat([predicted_vel.detach(),obs.detach()],dim=-1))
#         actor_input = torch.cat([latents.detach(),predicted_vel.detach(),obs.detach()],dim=-1)
#         # mean  = self.actor(torch.cat([latents.detach(),predicted_vel.detach()],dim=-1),obs.detach())
#         # actor_input = torch.cat([normed,obs.detach()],dim=-1)
#         mean  = self.actor(actor_input)
#         return mean
    
#     def VaeLoss(self,obs,obs_hist,priv):
#         obs = obs.detach()
#         obs_hist = obs_hist.detach()
        
#         b = obs.size()[0]

#         # obs_hist = obs_hist[:,5:,:].view(b,-1)
#         # recon,quantize,z,onehot_encode = self.Vae(obs_hist[:,5:,:].reshape(b,-1))
#         # loss = self.Vae.loss_fn(obs,recon,quantize,z,onehot_encode) 
#         recon,quantize,z,predicted_vel = self.Vae(obs_hist[:,5:,:].reshape(b,-1))
#         # predicted_vel = self.history_encoder(obs_hist)
#         loss = self.Vae.loss_fn(obs,recon,quantize,z) 
#         mseloss = F.mse_loss(predicted_vel,priv)
#         loss = loss + mseloss

#         return loss

class MlpVQVAEActor(nn.Module):
    def __init__(self,
                 num_prop,
                 num_hist,
                 obs_encoder_dims,
                 mlp_encoder_dims,
                 actor_dims,
                 latent_dim,
                 num_actions,
                 activation) -> None:
        super(MlpVQVAEActor,self).__init__()


        self.actor = nn.Sequential(*mlp_factory(activation=activation,
                                 input_dims=latent_dim + num_prop +3,
                                 out_dims=num_actions,
                                 hidden_dims=actor_dims))
       
        self.Vae = VQVAE_vel(in_dim=num_hist*num_prop)

    def forward(self,obs,obs_hist):
        # with torch.no_grad():
        obs_hist_full = torch.cat([
                obs_hist[:,1:,:],
                obs.unsqueeze(1)
            ], dim=1)
        b,_,_ = obs_hist_full.size()
        # obs_hist_full = obs_hist_full[:,5:,:].view(b,-1)
        with torch.no_grad():
            latents,predicted_vel = self.Vae.get_latent(obs_hist_full[:,5:,:].reshape(b,-1))
            # predicted_vel = self.history_encoder(obs_hist_full)

        # normed = self.norm(torch.cat([predicted_vel.detach(),obs.detach()],dim=-1))
        actor_input = torch.cat([latents.detach(),predicted_vel.detach(),obs.detach()],dim=-1)
        # mean  = self.actor(torch.cat([latents.detach(),predicted_vel.detach()],dim=-1),obs.detach())
        # actor_input = torch.cat([normed,obs.detach()],dim=-1)
        mean  = self.actor(actor_input)
        return mean
    
    def VaeLoss(self,obs,obs_hist,priv):
        obs = obs.detach()
        obs_hist = obs_hist.detach()
        
        b = obs.size()[0]

        # obs_hist = obs_hist[:,5:,:].view(b,-1)
        # recon,quantize,z,onehot_encode = self.Vae(obs_hist[:,5:,:].reshape(b,-1))
        # loss = self.Vae.loss_fn(obs,recon,quantize,z,onehot_encode) 
        recon,quantize,z,predicted_vel = self.Vae(obs_hist[:,5:,:].reshape(b,-1))
        # predicted_vel = self.history_encoder(obs_hist)
        loss = self.Vae.loss_fn(obs,recon,quantize,z) 
        mseloss = F.mse_loss(predicted_vel,priv)
        loss = loss + mseloss

        return loss

# class MlpVQVAEActor(nn.Module):
#     def __init__(self,
#                  num_prop,
#                  num_hist,
#                  obs_encoder_dims,
#                  mlp_encoder_dims,
#                  actor_dims,
#                  latent_dim,
#                  num_actions,
#                  activation) -> None:
#         super(MlpVQVAEActor,self).__init__()


#         self.actor = nn.Sequential(*mlp_factory(activation=activation,
#                                  input_dims=latent_dim + num_prop +3,
#                                  out_dims=num_actions,
#                                  hidden_dims=actor_dims))
       
#         self.Vae = VQVAE(in_dim=num_hist*num_prop)

#         self.history_encoder = StateHistoryEncoder(activation, num_prop, num_hist*2, 3,final_act=False)


#     def forward(self,obs,obs_hist):
#         # with torch.no_grad():
#         obs_hist_full = torch.cat([
#                 obs_hist[:,1:,:],
#                 obs.unsqueeze(1)
#             ], dim=1)
#         b,_,_ = obs_hist_full.size()
#         # obs_hist_full = obs_hist_full[:,5:,:].view(b,-1)
#         with torch.no_grad():
#             latents = self.Vae.get_latent(obs_hist_full[:,5:,:].view(b,-1))
#             predicted_vel = self.history_encoder(obs_hist_full)

#         actor_input = torch.cat([latents.detach(),predicted_vel.detach(),obs.detach()],dim=-1)
#         mean  = self.actor(actor_input)
#         return mean
    
#     def VaeLoss(self,obs,obs_hist,priv):
#         obs = obs.detach()
#         obs_hist = obs_hist.detach()
        
#         b = obs.size()[0]

#         # obs_hist = obs_hist[:,5:,:].view(b,-1)
#         obs_hist_full = torch.cat([
#                 obs_hist[:,1:,:],
#                 obs.unsqueeze(1)
#             ], dim=1).detach()
        
#         recon,quantize,z = self.Vae(obs_hist[:,5:,:].view(b,-1))
#         predicted_vel = self.history_encoder(obs_hist_full)

#         loss = self.Vae.loss_fn(obs,recon,quantize,z) 
#         mseloss = F.mse_loss(predicted_vel,priv)
#         loss = loss + mseloss

#         return loss

class MlpMAEActor(nn.Module):
    def __init__(self,
                 num_prop,
                 num_hist,
                 obs_encoder_dims,
                 mlp_encoder_dims,
                 actor_dims,
                 latent_dim,
                 num_actions,
                 activation) -> None:
        super(MlpMAEActor,self).__init__()


        self.actor = nn.Sequential(*mlp_factory(activation=activation,
                                 input_dims=num_prop + 16,
                                 out_dims=num_actions,
                                 hidden_dims=actor_dims))
       
        self.mae = MAE(in_dim=num_hist*num_prop,latent_dim=16)
        

    def forward(self,obs,obs_hist):
        # with torch.no_grad():
        obs_hist_full = torch.cat([
                obs_hist[:,1:,:],
                obs.unsqueeze(1)
            ], dim=1)
        b,_,_ = obs_hist_full.size()
        # obs_hist_full = obs_hist_full[:,5:,:].view(b,-1)
        with torch.no_grad():
            latents = self.mae.get_latent(obs_hist_full[:,5:,:].view(b,-1))
        actor_input = torch.cat([latents.detach(),obs.detach()],dim=-1)
        mean  = self.actor(actor_input)
        return mean
    
    def maeLoss(self,obs,obs_hist,priv):
        obs = obs.detach()
        obs_hist = obs_hist.detach()
        
        b = obs.size()[0]

        obs_hist = obs_hist[:,5:,:].view(b,-1)
        recon,recon_est  = self.mae(obs_hist)
        loss = self.mae.loss_fn(obs_hist,recon,torch.cat([obs,priv],dim=-1),recon_est) 

        return loss
    
    
# class MlpSimSiamActor(nn.Module):
#     def __init__(self,
#                  num_prop,
#                  num_hist,
#                  obs_encoder_dims,
#                  mlp_encoder_dims,
#                  actor_dims,
#                  latent_dim,
#                  num_actions,
#                  activation) -> None:
#         super(MlpSimSiamActor,self).__init__()

#         self.actor = nn.Sequential(*mlp_factory(activation=activation,
#                                  input_dims=16 + num_prop + 3,
#                                  out_dims=num_actions,
#                                  hidden_dims=actor_dims))
    
#         self.encoder = RnnDoubleHeadEncoder(hidden_size=64,input_size=num_prop,output_size=16)
        
#         # build a 2-layer predictor
#         self.predictor = nn.Sequential(nn.Linear(16, 32, bias=False),
#                                         nn.BatchNorm1d(32),
#                                         nn.ReLU(inplace=True), # hidden layer
#                                         nn.Linear(32, 16)) # output layer

#         # self.history_encoder = StateHistoryEncoder(activation, num_prop, num_hist*2, 3,final_act=False)

#         self.criterion = nn.CosineSimilarity(dim=1)
        
#     def forward(self,obs,obs_hist):
#         # with torch.no_grad():
#         obs_hist_full = torch.cat([
#                 obs_hist[:,1:,:],
#                 obs.unsqueeze(1)
#             ], dim=1)
#         b,_,_ = obs_hist_full.size()
#         # obs_hist_full = obs_hist_full[:,5:,:].view(b,-1)
#         with torch.no_grad():
#             #latents = self.encoder(obs_hist_full[:,5:,:].view(b,-1))
#             latents,predicted_vel = self.encoder(obs_hist_full[:,5:,:])
#             # predicted_vel = self.history_encoder(obs_hist_full)

#         actor_input = torch.cat([latents.detach(),predicted_vel.detach(),obs.detach()],dim=-1)
#         # actor_input = torch.cat([latents.detach(),obs.detach()],dim=-1)
#         mean  = self.actor(actor_input)
#         return mean
    
#     def SimSiamLoss(self,obs,obs_hist,priv):

#         obs_hist_full = torch.cat([
#                 obs_hist[:,1:,:],
#                 obs.unsqueeze(1)
#             ], dim=1)
        
#         obs = obs.detach()
#         obs_hist = obs_hist_full.detach()
        
#         b = obs.size()[0]
#         # predicted_vel = self.history_encoder(obs_hist)
#         # priv_loss = F.mse_loss(predicted_vel,priv)

#         # obs_hist_plus = torch.cat([
#         #         obs_hist[:,1:,:],
#         #         obs.unsqueeze(1)
#         #     ], dim=1)[:,5:,:].view(b,-1)
        
#         # obs_hist_post_5 = obs_hist[:,5:,:].view(b,-1)
#         # obs_hist_pre_5 = obs_hist[:,:5,:].view(b,-1)

#         obs_hist_post_5 = obs_hist[:,5:,:]
#         obs_hist_pre_5 = obs_hist[:,:5,:]

#         # z1 = self.encoder(obs_hist).detach() # NxCbn
#         # z2 = self.encoder(obs_hist_plus).detach() # NxC

#         z1,predicted_vel = self.encoder(obs_hist_post_5) # NxC
#         z2,_ = self.encoder(obs_hist_pre_5) # NxC

#         # z1,predicted_vel = self.encoder(obs_hist)# NxC
#         # z2,_ = self.encoder(obs.unsqueeze(1)) # NxC
#         # z1 = self.encoder(obs_hist).detach() # NxC
#         # z2 = self.encoder(obs.unsqueeze(1)).detach() # NxC

#         p1 = self.predictor(z1) # NxC
#         p2 = self.predictor(z2) # NxC

#         z1 = z1.detach()
#         z2 = z2.detach()

#         loss = -(self.criterion(p1, z2).mean() + self.criterion(p2, z1).mean()) * 0.5
#         priv_loss = F.mse_loss(predicted_vel,priv)
#         loss = loss + priv_loss
#         return loss
    
class MlpSimSiamActor(nn.Module):
    def __init__(self,
                 num_prop,
                 num_hist,
                 obs_encoder_dims,
                 mlp_encoder_dims,
                 actor_dims,
                 latent_dim,
                 num_actions,
                 activation) -> None:
        super(MlpSimSiamActor,self).__init__()

        self.actor = nn.Sequential(*mlp_factory(activation=activation,
                                 input_dims= num_prop + 16 + 3,
                                 out_dims=num_actions,
                                 hidden_dims=actor_dims))
    
        self.encoder = nn.Sequential(   nn.Linear(num_hist*num_prop, 128),
                                        nn.ELU(inplace=True),
                                        nn.Linear(128, 64),
                                        nn.ELU(inplace=True),
                                        nn.Linear(64, 16),
                                        nn.LayerNorm(16, elementwise_affine=False)) # output layer
        
        self.scan_encoder = nn.Sequential(nn.Linear(187, 128),
                                        nn.ELU(inplace=True),
                                        nn.Linear(128, 64),
                                        nn.ELU(inplace=True),
                                        nn.Linear(64, 16),
                                        nn.LayerNorm(16, elementwise_affine=False)) # output layer

        # build a 2-layer predictor
        self.predictor = nn.Sequential(nn.Linear(16, 8),
                                        nn.LayerNorm(8),
                                        nn.ELU(inplace=True), # hidden layer
                                        nn.Linear(8, 16)) # output layer

        self.history_encoder = StateHistoryEncoder(activation, num_prop, num_hist*2, 3,final_act=False)

        self.criterion = nn.CosineSimilarity(dim=1)
        
    def forward(self,obs,obs_hist):
        # with torch.no_grad():
        obs_hist_full = torch.cat([
                obs_hist[:,1:,:],
                obs.unsqueeze(1)
            ], dim=1)
        b,_,_ = obs_hist_full.size()
        # obs_hist_full = obs_hist_full[:,5:,:].view(b,-1)
        with torch.no_grad():
            latents = self.encoder(obs_hist_full[:,5:,:].reshape(b,-1))
            # latents,predicted_vel = self.encoder(obs_hist_full[:,5:,:])
            predicted_vel = self.history_encoder(obs_hist_full)

        # actor_input = torch.cat([latents.detach(),obs.detach()],dim=-1)
        actor_input = torch.cat([latents.detach(),predicted_vel.detach(),obs.detach()],dim=-1)
        mean  = self.actor(actor_input)
        return mean
    
    def SimSiamLoss(self,obs,obs_hist,priv,scan):

        obs_hist_full = torch.cat([
                obs_hist[:,1:,:],
                obs.unsqueeze(1)
            ], dim=1)
        
        obs = obs.detach()
        # obs_hist_full = obs_hist_full.detach()
        obs_hist = obs_hist.detach()
        
        b = obs.size()[0]
        predicted_vel = self.history_encoder(obs_hist)
        priv_loss = F.mse_loss(predicted_vel,priv)

        z1 = self.encoder(obs_hist_full[:,5:,:].reshape(b,-1))
        z2 = self.scan_encoder(scan)

        p1 = self.predictor(z1) # NxC
        p2 = self.predictor(z2) # NxC

        z1 = z1.detach()
        z2 = z2.detach()

        loss = -(self.criterion(p1, z2).mean() + self.criterion(p2, z1).mean()) * 0.5 + 1.0
        loss = loss + priv_loss
        return loss
    
    
class MixedMlpBarlowTwinsActor(nn.Module):
    def __init__(self,
                 num_prop,
                 num_hist,
                 obs_encoder_dims,
                 mlp_encoder_dims,
                 actor_dims,
                 latent_dim,
                 num_actions,
                 activation) -> None:
        super(MixedMlpBarlowTwinsActor,self).__init__()
      
        self.mlp_encoder = nn.Sequential(*mlp_factory(activation=activation,
                                 input_dims=num_prop*num_hist,
                                 out_dims=latent_dim+3,
                                 hidden_dims=mlp_encoder_dims))

        self.actor = MixedMlp(input_size=num_prop,
                              latent_size=latent_dim+3,
                              hidden_size=64,
                              num_actions=num_actions,
                              num_experts=8)
        
        self.obs_encoder = nn.Sequential(*mlp_factory(activation=activation,
                                 input_dims=num_prop,
                                 out_dims=latent_dim,
                                 hidden_dims=obs_encoder_dims))
        
        self.projector = nn.Sequential(*mlp_factory(activation=activation,
                                 input_dims=latent_dim,
                                 out_dims=32,
                                 hidden_dims=[64]))
        
        # self.history_encoder = StateHistoryEncoder(activation, num_prop, num_hist*2, 3,final_act=False)
        
        self.bn = nn.BatchNorm1d(32,affine=False)

    def forward(self,obs,obs_hist):
        # with torch.no_grad():
        obs_hist_full = torch.cat([
                obs_hist[:,1:,:],
                obs.unsqueeze(1)
            ], dim=1)
        b,_,_ = obs_hist_full.size()
        # obs_hist_full = obs_hist_full[:,5:,:].view(b,-1)
        with torch.no_grad():
            latents = self.mlp_encoder(obs_hist_full[:,5:,:].view(b,-1))
            # predicted_vel = self.history_encoder(obs_hist_full)

        #latent_input = torch.cat([latents.detach(),predicted_vel.detach()],dim=-1)
        #latent_input = torch.cat([latents.detach()],dim=-1)
        mean  = self.actor(latents.detach(),obs)
        return mean
    
    def BarlowTwinsLoss(self,obs,obs_hist,priv,weight):
        b = obs.size()[0]

        #predicted_vel = self.history_encoder(obs_hist)
        obs_hist = obs_hist[:,5:,:].view(b,-1)

        predicted = self.mlp_encoder(obs_hist)
        obs_latent = self.obs_encoder(obs)

        hist_latent = predicted[:,3:]
        priv_latent = predicted[:,:3]
        obs_latent = self.obs_encoder(obs)

        hist_latent = self.projector(hist_latent) 
        obs_latent = self.projector(obs_latent)

        c = self.bn(hist_latent).T @ self.bn(obs_latent)
        c.div_(b)

        on_diag = torch.diagonal(c).add_(-1).pow_(2).sum()
        off_diag = off_diagonal(c).pow_(2).sum()

        priv_loss = F.mse_loss(priv_latent,0.01*priv)

        loss = on_diag + weight*off_diag + priv_loss
        
        return loss
    
class TransMlpBarlowTwinsActor(nn.Module):
    def __init__(self,
                 num_prop,
                 num_hist,
                 obs_encoder_dims,
                 mlp_encoder_dims,
                 actor_dims,
                 latent_dim,
                 num_actions,
                 activation) -> None:
        super(TransMlpBarlowTwinsActor,self).__init__()

        self.transformer_config = Config()
        self.transformer_config.n_layer = 2
        self.transformer_config.n_action = latent_dim + 7
        
        self.trans_encoder = StateCausalClsTransformer(self.transformer_config)

        self.actor = nn.Sequential(*mlp_factory(activation=activation,
                                 input_dims=latent_dim + num_prop + 7,
                                 out_dims=num_actions,
                                 hidden_dims=actor_dims))
        
        self.obs_encoder = nn.Sequential(*mlp_layernorm_factory(activation=activation,
                                 input_dims=num_prop,
                                 out_dims=latent_dim,
                                 hidden_dims=obs_encoder_dims))
        
        self.bn = nn.BatchNorm1d(latent_dim,affine=False)

    def forward(self,obs,obs_hist):
        # with torch.no_grad():
        obs_hist_full = torch.cat([
                obs_hist[:,1:,:],
                obs.unsqueeze(1)
            ], dim=1)
        b,_,_ = obs_hist_full.size()
        obs_hist_full = obs_hist_full[:,5:,:]
        with torch.no_grad():
            latents = self.trans_encoder(obs_hist_full)
        mean  = self.actor(torch.cat([latents.detach(),obs],dim=-1))
        return mean
    
    def BarlowTwinsLoss(self,obs,obs_hist,priv,weight):
        b = obs.size()[0]
        obs_hist = obs_hist[:,5:,:]
        predicted = self.trans_encoder(obs_hist)
        hist_latent = predicted[:,7:]
        priv_latent = predicted[:,:7]

        obs_latent = self.obs_encoder(obs)

        c = self.bn(hist_latent).T @ self.bn(obs_latent)
        c.div_(b)

        on_diag = torch.diagonal(c).add_(-1).pow_(2).sum()
        off_diag = off_diagonal(c).pow_(2).sum()

        priv_loss = F.mse_loss(priv_latent,priv)
        loss = on_diag + weight*off_diag + 0.01*priv_loss
        return loss

class TransBarlowTwinsActor(nn.Module):
    def __init__(self,
                 num_prop,
                 obs_encoder_dims,
                 actor_dims,
                 latent_dim,
                 num_actions,
                 activation) -> None:
        super(TransBarlowTwinsActor,self).__init__()
        self.transformer_config = Config()
        self.transformer_config.n_layer = 2
        
        self.trans_encoder = StateCausalHeadlessTransformer(self.transformer_config)

        self.actor = nn.Sequential(*mlp_factory(activation=activation,
                                 input_dims=32,
                                 out_dims=num_actions,
                                 hidden_dims=[64]))
        
        self.obs_projector = nn.Sequential(*mlp_factory(activation=activation,
                            input_dims=32,
                            out_dims=latent_dim,
                            hidden_dims=[64]))
        
        self.obs_encoder = nn.Sequential(*mlp_layernorm_factory(activation=activation,
                                 input_dims=num_prop,
                                 out_dims=latent_dim,
                                 hidden_dims=obs_encoder_dims))
        
        self.bn = nn.BatchNorm1d(latent_dim,affine=False)

    def forward(self,obs,obs_hist):
        obs_hist_full = torch.cat([
                obs_hist[:,1:],
                obs.unsqueeze(1)
        ], dim=1)
        latent = self.trans_encoder(obs_hist_full)
        mean  = self.actor(latent)
        return mean
    
    def BarlowTwinsLoss(self,obs,obs_hist,priv,weight):
        b = obs.size()[0]
        latent = self.trans_encoder(obs_hist)
        latent = self.obs_projector(latent)

        obs_latent = self.obs_encoder(obs)

        c = self.bn(latent).T @ self.bn(obs_latent)
        c.div_(b)

        on_diag = torch.diagonal(c).add_(-1).pow_(2).sum()
        off_diag = off_diagonal(c).pow_(2).sum()

        loss = on_diag + weight*off_diag
        return loss

def off_diagonal(x):
    n,m = x.shape
    assert n==m
    return x.flatten()[:-1].view(n-1,n+1)[:,1:].flatten()

class AeActor(nn.Module):
    def __init__(self,
                 num_prop,
                 num_hist,
                 encoder_dims,
                 decoder_dims,
                 actor_dims,
                 num_actions,
                 activation,
                 latent_dim) -> None:
        super(AeActor,self).__init__()
        self.ae = AutoEncoder(activation_fn=activation,
                            input_size=num_prop*num_hist,
                            encoder_dims=encoder_dims,
                            decoder_dims=decoder_dims,
                            latent_dim=latent_dim,
                            output_size=num_prop)
        
        self.actor = nn.Sequential(*mlp_factory(activation=activation,
                                 input_dims=latent_dim + num_prop,
                                 out_dims=num_actions,
                                 hidden_dims=actor_dims))

    def forward(self,obs,obs_hist):
        # self.rnn_encoder.reset_hidden()
        obs_hist_full = torch.cat([
                obs_hist[:,1:],
                obs.unsqueeze(1)
            ], dim=1)
        b,t,n = obs_hist_full.size()
        obs_hist_full = obs_hist_full.view(b,-1)
        latent = self.ae.encode(obs_hist_full)
        actor_input = torch.cat([latent,obs],dim=-1)
        mean  = self.actor(actor_input)
        return mean

    def predict_next_state(self,obs_hist):
        b,t,n = obs_hist.size()
        obs_hist_flatten = obs_hist.view(b,-1)
        latent = self.ae.encode(obs_hist_flatten)
        predicted = self.ae.decode(latent)
        return predicted,latent
        
class StateCausalTransformerActor(nn.Module):
    def __init__(self):
        super(StateCausalTransformerActor,self).__init__()
        self.transformer_config = Config()
        self.transformer_config.n_layer = 3
        self.transformer_config.n_action = 12
        self.transformer = StateCausalClsTransformer(self.transformer_config)

    def forward(self,obs,obs_hist):
        obs_hist_full = torch.cat([
                obs_hist[:,1:],
                obs.unsqueeze(1)
            ], dim=1)
        
        action = self.transformer(obs_hist_full[:,5:,:])
        return action
    
    def predict_next_action(self,obs_hist):
        predicted_action = self.transformer(obs_hist[:,5:,:])
        return predicted_action
    
class StateCausalTransformerBarlowTwinsActor(nn.Module):
    def __init__(self):
        super(StateCausalTransformerBarlowTwinsActor,self).__init__()
        self.transformer_config = Config()
        self.transformer_config.n_embd = 32
        self.transformer_config.n_layer = 2
        latent_dim = 16

        self.transformer = StateCausalHeadlessTransformer(self.transformer_config)

        self.action_head = nn.Sequential(
            nn.Linear(self.transformer_config.n_embd, self.transformer_config.n_embd),
            nn.GELU(),
            nn.Linear(self.transformer_config.n_embd, 12)
        )

        self.obs_head = nn.Sequential(
            nn.Linear(self.transformer_config.n_embd, self.transformer_config.n_embd),
            nn.GELU(),
            nn.Linear(self.transformer_config.n_embd, latent_dim)
        )

        self.obs_encoder = nn.Sequential(*mlp_layernorm_factory(activation=get_activation('elu'),
                                 input_dims=self.transformer_config.n_obs,
                                 out_dims=latent_dim,
                                 hidden_dims=[512,256,128]))
        
        self.bn = nn.BatchNorm1d(latent_dim,affine=False)

    def forward(self,obs,obs_hist):
        obs_hist_full = torch.cat([
                obs_hist[:,1:],
                obs.unsqueeze(1)
            ], dim=1)
        
        latent = self.transformer(obs_hist_full[:,5:,:])
        action = self.action_head(latent)
        return action
    
    def BarlowTwinsLoss(self,obs,obs_hist,priv,weight):
        b = obs.size()[0]
        latent = self.transformer(obs_hist[:,5:,:])
        latent = self.obs_head(latent)

        obs_latent = self.obs_encoder(obs)

        c = self.bn(latent).T @ self.bn(obs_latent)
        c.div_(b)

        on_diag = torch.diagonal(c).add_(-1).pow_(2).sum()
        off_diag = off_diagonal(c).pow_(2).sum()

        loss = on_diag + weight*off_diag 
        return loss
    
    def predict_next_action(self,obs_hist):
        #predicted_state = self.transformer(obs_hist[:,5:,:])
        latent= self.transformer(obs_hist[:,5:,:])
        predicted_action = self.action_head(latent)
        return predicted_action
    
class StateCausalTransformerVelActor(nn.Module):
    def __init__(self):
        super(StateCausalTransformerVelActor,self).__init__()
        self.transformer_config = Config()
        self.transformer_config.n_layer = 3

        self.transformer = StateCausalHeadlessTransformer(self.transformer_config)

        self.action_head = nn.Sequential(
            nn.Linear(self.transformer_config.n_embd+6, self.transformer_config.n_embd),
            nn.GELU(),
            nn.Linear(self.transformer_config.n_embd, 12)
        )

        self.vel_head = nn.Sequential(
            nn.Linear(self.transformer_config.n_embd, self.transformer_config.n_embd),
            nn.GELU(),
            nn.Linear(self.transformer_config.n_embd, 3)
        )

    def forward(self,obs,obs_hist):
        obs_hist_full = torch.cat([
                obs_hist[:,1:],
                obs.unsqueeze(1)
            ], dim=1)
        
        latent = self.transformer(obs_hist_full[:,5:,:])
        vel = self.vel_head(latent)
        action_input = torch.cat([latent,vel,obs[:,6:9]],dim=-1)
        action = self.action_head(action_input)
        return action
    
    def predict_next_state(self,obs_hist,cmd):
        latent= self.transformer(obs_hist[:,5:,:])
        vel = self.vel_head(latent)
        action_input = torch.cat([latent,vel,cmd],dim=-1)
        action = self.action_head(action_input)

        return action,vel
    
class ActorCriticRMA(nn.Module):
    is_recurrent = False
    def __init__(self,  num_prop,
                        num_scan,
                        num_critic_obs,
                        num_priv_latent, 
                        num_hist,
                        num_actions,
                        scan_encoder_dims=[256, 256, 256],
                        actor_hidden_dims=[256, 256, 256],
                        critic_hidden_dims=[256, 256, 256],
                        activation='elu',
                        init_noise_std=1.0,
                        **kwargs):
        super(ActorCriticRMA, self).__init__()

        self.kwargs = kwargs
        priv_encoder_dims= kwargs['priv_encoder_dims']
        cost_dims = kwargs['num_costs']
        activation = get_activation(activation)
        self.num_prop = num_prop
        self.num_scan = num_scan
        self.num_hist = num_hist
        self.num_actions = num_actions
        self.num_priv_latent = num_priv_latent
        self.if_scan_encode = scan_encoder_dims is not None and num_scan > 0

        self.teacher_act = kwargs['teacher_act']
        if self.teacher_act:
            print("ppo with teacher actor")
        else:
            print("ppo with student actor")

        self.imi_flag = kwargs['imi_flag']
        if self.imi_flag:
            print("run imitation")
        else:
            print("no imitation")

        if len(priv_encoder_dims) > 0:
            priv_encoder_layers = mlp_factory(activation,num_priv_latent,None,priv_encoder_dims,last_act=True)
            self.priv_encoder = nn.Sequential(*priv_encoder_layers)
            priv_encoder_output_dim = priv_encoder_dims[-1]
        else:
            self.priv_encoder = nn.Identity()
            priv_encoder_output_dim = num_priv_latent

        if self.if_scan_encode:
            scan_encoder_layers = mlp_factory(activation,num_scan,None,scan_encoder_dims,last_act=True)
            self.scan_encoder = nn.Sequential(*scan_encoder_layers)
            self.scan_encoder_output_dim = scan_encoder_dims[-1]
        else:
            self.scan_encoder = nn.Identity()
            self.scan_encoder_output_dim = num_scan

        self.history_encoder = StateHistoryEncoder(activation, num_prop, num_hist, 32)
        # actor_teacher_layers = mlp_factory(activation,num_prop+priv_encoder_output_dim+self.scan_encoder_output_dim,num_actions,actor_hidden_dims,last_act=False)
        actor_teacher_layers = mlp_factory(activation,num_prop+priv_encoder_output_dim+32,num_actions,actor_hidden_dims,last_act=False)

        self.actor_teacher_backbone = nn.Sequential(*actor_teacher_layers)
        self.actor_student_backbone = CnnActor(num_prop=num_prop,
                                               num_hist=num_hist,
                                               num_actions=num_actions,
                                               priv_encoder_output_dim=priv_encoder_output_dim,
                                               actor_hidden_dims=actor_hidden_dims,
                                               activation=activation)#调用init函数

        # Value function
        critic_layers = mlp_factory(activation,num_prop+self.scan_encoder_output_dim+priv_encoder_output_dim+32,1,critic_hidden_dims,last_act=False)
        self.critic = nn.Sequential(*critic_layers)

        # cost function
        cost_layers = mlp_factory(activation,num_prop+self.scan_encoder_output_dim+priv_encoder_output_dim+32,cost_dims,critic_hidden_dims,last_act=False)
        cost_layers.append(nn.Softplus())#last_act=False 最后一层不加激活函数   Softplus 激活函数 保证输出的代价都是正数
        self.cost = nn.Sequential(*cost_layers)

        # Action noise
        self.std = nn.Parameter(init_noise_std * torch.ones(num_actions))
        self.distribution = None
        # disable args validation for speedup
        Normal.set_default_validate_args = False

    @staticmethod
    # not used at the moment
    def init_weights(sequential, scales):
        [torch.nn.init.orthogonal_(module.weight, gain=scales[idx]) for idx, module in
         enumerate(mod for mod in sequential if isinstance(mod, nn.Linear))]
        
    def set_teacher_act(self,flag):
        self.teacher_act = flag
        if self.teacher_act:
            print("acting by teacher")
        else:
            print("acting by student")

    def reset(self, dones=None):
        pass

    def forward(self):
        raise NotImplementedError
    
    def get_std(self):
        return self.std
    
    @property
    def action_mean(self):
        return self.distribution.mean

    @property
    def action_std(self):
        return self.distribution.stddev
    
    @property
    def entropy(self):
        return self.distribution.entropy().sum(dim=-1)

    def update_distribution(self, obs):
        if self.teacher_act:
            mean = self.act_teacher(obs)
        else:
            mean = self.act_student(obs)
        self.distribution = Normal(mean, mean*0. + self.get_std())

    def act(self, obs,**kwargs):
        self.update_distribution(obs)
        return self.distribution.sample()
    
    def get_actions_log_prob(self, actions):
        return self.distribution.log_prob(actions).sum(dim=-1)

    def act_student(self, obs, **kwargs):
        obs_prop = obs[:, :self.num_prop]#从总的观测量截取出当前时刻的本体感受状态
        #num_hist=10 num_prop=48 480 （负号）：表示“倒数” 因此从后先前-240个元素
        hist = obs[:, -self.num_hist*self.num_prop:].view(-1,self.num_hist,self.num_prop)#提取历史观测序列
        mean = self.actor_student_backbone(obs_prop,hist)#调用actor_student_backbone->CnnActor的forward函数
        return mean
    
    def act_teacher(self,obs, **kwargs):
        obs_prop = obs[:, :self.num_prop]

        # scan_latent = self.infer_scandots_latent(obs)
        latent = self.infer_priv_latent(obs)#47维度特权信息
        hist_latent = self.infer_hist_latent(obs)#历史动态特征

        backbone_input = torch.cat([obs_prop,latent,hist_latent], dim=1)
        mean = self.actor_teacher_backbone(backbone_input)
        return mean
        
    def evaluate(self, obs, **kwargs):
        obs_prop = obs[:, :self.num_prop]
        
        scan_latent = self.infer_scandots_latent(obs)
        latent = self.infer_priv_latent(obs)
        hist_latent = self.infer_hist_latent(obs)

        backbone_input = torch.cat([obs_prop,latent,scan_latent,hist_latent], dim=1)
        value = self.critic(backbone_input)
        return value
    
    def evaluate_cost(self,obs, **kwargs):
        obs_prop = obs[:, :self.num_prop]
        
        scan_latent = self.infer_scandots_latent(obs)
        latent = self.infer_priv_latent(obs)
        hist_latent = self.infer_hist_latent(obs)

        backbone_input = torch.cat([obs_prop,latent,scan_latent,hist_latent], dim=1)
        value = self.cost(backbone_input)
        return value
    
    def infer_priv_latent(self, obs):
        priv = obs[:, self.num_prop + self.num_scan: self.num_prop + self.num_scan + self.num_priv_latent]
        return self.priv_encoder(priv)
    
    def infer_scandots_latent(self, obs):
        scan = obs[:, self.num_prop:self.num_prop + self.num_scan]
        return self.scan_encoder(scan)
     
    def infer_hist_latent(self, obs):
        hist = obs[:, -self.num_hist*self.num_prop:]
        return self.history_encoder(hist.view(-1, self.num_hist, self.num_prop))
    
    def imitation_learning_loss(self, obs):
        with torch.no_grad():
            target_mean = self.act_teacher(obs)
        mean = self.act_student(obs)

        loss = F.mse_loss(mean,target_mean.detach())
        return loss
    
    def imitation_mode(self):
        self.actor_teacher_backbone.eval()
        self.scan_encoder.eval()
        self.priv_encoder.eval()
    
    def save_torch_jit_policy(self,path,device):
        obs_demo_input = torch.randn(1,self.num_prop).to(device)
        hist_demo_input = torch.randn(1,self.num_hist,self.num_prop).to(device)
        model_jit = torch.jit.trace(self.actor_student_backbone,(obs_demo_input,hist_demo_input))
        model_jit.save(path)

    
# class Config:
#     def __init__(self):
#         self.n_obs = 45
#         self.block_size = 9
#         self.n_action = 12
#         self.n_layer: int = 4
#         self.n_head: int = 4
#         self.n_embd: int = 32
#         self.dropout: float = 0.0
#         self.bias: bool = True

class ActorCriticRmaTrans(nn.Module):
    is_recurrent = False
    def __init__(self,  num_prop,
                        num_scan,
                        num_critic_obs,
                        num_priv_latent, 
                        num_hist,
                        num_actions,
                        scan_encoder_dims=[256, 256, 256],
                        actor_hidden_dims=[256, 256, 256],
                        critic_hidden_dims=[256, 256, 256],
                        activation='elu',
                        init_noise_std=1.0,
                        **kwargs):
        super(ActorCriticRmaTrans, self).__init__()

        self.kwargs = kwargs
        priv_encoder_dims= kwargs['priv_encoder_dims']
        cost_dims = kwargs['num_costs']
      
        activation = get_activation(activation)
        self.num_prop = num_prop
        self.num_scan = num_scan
        self.num_hist = num_hist
        self.num_actions = num_actions
        self.num_priv_latent = num_priv_latent
        self.if_scan_encode = scan_encoder_dims is not None and num_scan > 0
        
        self.teacher_act = kwargs['teacher_act']
        if self.teacher_act:
            print("ppo with teacher actor")
        else:
            print("ppo with student actor")

        self.imi_flag = kwargs['imi_flag']
        if self.imi_flag:
            print("run imitation")
        else:
            print("no imitation")
        
        
        if len(priv_encoder_dims) > 0:
            priv_encoder_layers = mlp_factory(activation,num_priv_latent,None,priv_encoder_dims,last_act=True)
            self.priv_encoder = nn.Sequential(*priv_encoder_layers)
            priv_encoder_output_dim = priv_encoder_dims[-1]
        else:
            self.priv_encoder = nn.Identity()
            priv_encoder_output_dim = num_priv_latent

        if self.if_scan_encode:
            scan_encoder_layers = mlp_factory(activation,num_scan,None,scan_encoder_dims,last_act=True)
            self.scan_encoder = nn.Sequential(*scan_encoder_layers)
            self.scan_encoder_output_dim = scan_encoder_dims[-1]
        else:
            self.scan_encoder = nn.Identity()
            self.scan_encoder_output_dim = num_scan

        # self.history_encoder = StateHistoryEncoder(activation, num_prop, num_hist, priv_encoder_output_dim)

        # actor_teacher_layers = mlp_factory(activation,num_prop+priv_encoder_output_dim+self.scan_encoder_output_dim+priv_encoder_output_dim,num_actions,actor_hidden_dims,last_act=False)
        actor_teacher_layers = mlp_factory(activation,num_prop+priv_encoder_output_dim+self.scan_encoder_output_dim,num_actions,actor_hidden_dims,last_act=False)
        
        self.actor_teacher_backbone = nn.Sequential(*actor_teacher_layers)
        self.config = Config()
        self.actor_student_backbone = ActionCausalTransformer(self.config)

        # Value function
        # critic_layers = mlp_factory(activation,num_prop+self.scan_encoder_output_dim+priv_encoder_output_dim+priv_encoder_output_dim,1,critic_hidden_dims,last_act=False)
        critic_layers = mlp_factory(activation,num_prop+self.scan_encoder_output_dim+priv_encoder_output_dim,1,critic_hidden_dims,last_act=False)
        self.critic = nn.Sequential(*critic_layers)

        # cost function
        # cost_layers = mlp_factory(activation,num_prop+self.scan_encoder_output_dim+priv_encoder_output_dim+priv_encoder_output_dim,cost_dims,critic_hidden_dims,last_act=False)
        cost_layers = mlp_factory(activation,num_prop+self.scan_encoder_output_dim+priv_encoder_output_dim,cost_dims,critic_hidden_dims,last_act=False)
        cost_layers.append(nn.Softplus())
        self.cost = nn.Sequential(*cost_layers)

        # Action noise
        self.std = nn.Parameter(init_noise_std * torch.ones(num_actions))
        self.distribution = None
        # disable args validation for speedup
        Normal.set_default_validate_args = False

    @staticmethod
    # not used at the moment
    def init_weights(sequential, scales):
        [torch.nn.init.orthogonal_(module.weight, gain=scales[idx]) for idx, module in
         enumerate(mod for mod in sequential if isinstance(mod, nn.Linear))]
        
    def set_teacher_act(self,flag):
        self.teacher_act = flag
        if self.teacher_act:
            print("acting by teacher")
        else:
            print("acting by student")

    def reset(self, dones=None):
        pass

    def forward(self):
        raise NotImplementedError
    
    def get_std(self):
        return self.std
    
    @property
    def action_mean(self):
        return self.distribution.mean

    @property
    def action_std(self):
        return self.distribution.stddev
    
    @property
    def entropy(self):
        return self.distribution.entropy().sum(dim=-1)

    def update_distribution(self, obs):
        if self.teacher_act:
            mean,_ = self.act_teacher(obs)
        else:
            mean,_ = self.act_student(obs)
        self.distribution = Normal(mean, mean*0. + self.get_std())

    def act(self, obs,**kwargs):
        self.update_distribution(obs)
        return self.distribution.sample()
    
    def get_actions_log_prob(self, actions):
        return self.distribution.log_prob(actions).sum(dim=-1)

    def act_student(self, obs, **kwargs):
        obs_history_start = self.num_prop + self.num_priv_latent + self.num_scan + self.num_hist * self.num_prop
        obs_history_end = obs_history_start + self.num_hist*(self.num_prop-self.num_actions)
        action_history_start = obs_history_end

        obs_history = obs[:,obs_history_start:obs_history_end].view(-1,self.num_hist,self.num_prop-self.num_actions)
        action_history = obs[:,action_history_start:].view(-1,self.num_hist,self.num_actions)

        mean = self.actor_student_backbone(obs_history,action_history)
        return mean,None
    
    def act_teacher(self,obs, **kwargs):
        obs_prop = obs[:, :self.num_prop]

        scan_latent = self.infer_scandots_latent(obs)
        # hist_latent = self.infer_hist_latent(obs)
        latent = self.infer_priv_latent(obs)

        # backbone_input = torch.cat([obs_prop,latent,scan_latent,hist_latent], dim=1)
        backbone_input = torch.cat([obs_prop,latent,scan_latent], dim=1)

        mean = self.actor_teacher_backbone(backbone_input)
        return mean,latent
        
    def evaluate(self, obs, **kwargs):
        obs_prop = obs[:, :self.num_prop]
        
        scan_latent = self.infer_scandots_latent(obs)
        # hist_latent = self.infer_hist_latent(obs)
        latent = self.infer_priv_latent(obs)

        # backbone_input = torch.cat([obs_prop,latent,scan_latent,hist_latent], dim=1)
        backbone_input = torch.cat([obs_prop,latent,scan_latent], dim=1)
        value = self.critic(backbone_input)
        return value
    
    def evaluate_cost(self,obs, **kwargs):
        obs_prop = obs[:, :self.num_prop]
        
        scan_latent = self.infer_scandots_latent(obs)
        # hist_latent = self.infer_hist_latent(obs)
        latent = self.infer_priv_latent(obs)

        # backbone_input = torch.cat([obs_prop,latent,scan_latent,hist_latent], dim=1)
        backbone_input = torch.cat([obs_prop,latent,scan_latent], dim=1)
        value = self.cost(backbone_input)
        return value
    
    def infer_priv_latent(self, obs):
        priv = obs[:, self.num_prop + self.num_scan: self.num_prop + self.num_scan + self.num_priv_latent]
        return self.priv_encoder(priv)
    
    def infer_scandots_latent(self, obs):
        scan = obs[:, self.num_prop:self.num_prop + self.num_scan]
        return self.scan_encoder(scan)
    
    # def infer_hist_latent(self, obs):
    #     hist = obs[:, -self.num_hist*self.num_prop:]
    #     return self.history_encoder(hist.view(-1, self.num_hist, self.num_prop))
    
    def imitation_learning_loss(self, obs):
        with torch.no_grad():
            target_mean,_ = self.act_teacher(obs)
        mean,_ = self.act_student(obs)

        loss = F.mse_loss(mean,target_mean.detach())
        return loss
    
    def imitation_mode(self):
        self.actor_teacher_backbone.eval()
        self.scan_encoder.eval()
        self.priv_encoder.eval()
    
    def save_torch_jit_policy(self,path,device):
        action_demo_input = torch.rand(1,5,12).to(device)
        obs_demo_input = torch.rand(1,5,self.config.n_obs).to(device)
        model_jit = torch.jit.trace(self.actor_student_backbone,(obs_demo_input,action_demo_input))
        model_jit.save(path)


class ActorCriticSF(nn.Module):
    is_recurrent = False
    def __init__(self,  num_prop,
                        num_scan,
                        num_critic_obs,
                        num_priv_latent, 
                        num_hist,
                        num_actions,
                        scan_encoder_dims=[256, 256, 256],
                        actor_hidden_dims=[256, 256, 256],
                        critic_hidden_dims=[256, 256, 256],
                        activation='elu',
                        init_noise_std=1.0,
                        **kwargs):
        super(ActorCriticSF, self).__init__()

        self.kwargs = kwargs
        priv_encoder_dims= kwargs['priv_encoder_dims']
        cost_dims = kwargs['num_costs']
        activation = get_activation(activation)
        self.num_prop = num_prop
        self.num_scan = num_scan
        self.num_hist = num_hist
        self.num_actions = num_actions
        self.num_priv_latent = num_priv_latent
        self.if_scan_encode = scan_encoder_dims is not None and num_scan > 0

        self.teacher_act = kwargs['teacher_act']
        if self.teacher_act:
            print("ppo with teacher actor")
        else:
            print("ppo with teacher actor")

        self.imi_flag = kwargs['imi_flag']
        if self.imi_flag:
            print("run imitation")
        else:
            print("no imitation")

        if len(priv_encoder_dims) > 0:
            priv_encoder_layers = mlp_factory(activation,num_priv_latent,None,priv_encoder_dims,last_act=True)
            self.priv_encoder = nn.Sequential(*priv_encoder_layers)
            priv_encoder_output_dim = priv_encoder_dims[-1]
        else:
            self.priv_encoder = nn.Identity()
            priv_encoder_output_dim = num_priv_latent

        if self.if_scan_encode:
            scan_encoder_layers = mlp_factory(activation,num_scan,None,scan_encoder_dims,last_act=True)
            self.scan_encoder = nn.Sequential(*scan_encoder_layers)
            self.scan_encoder_output_dim = scan_encoder_dims[-1]
        else:
            self.scan_encoder = nn.Identity()
            self.scan_encoder_output_dim = num_scan

        self.history_encoder = StateHistoryEncoder(activation, num_prop, num_hist, 32)

        self.actor_teacher_backbone = RnnActor(num_prop=num_prop,
                                      num_actions=num_actions,
                                      encoder_dims=[128],
                                      decoder_dims=[128],
                                      actor_dims=[512,256,128],
                                      encoder_output_dim=32,
                                      hidden_dim=128,
                                      activation=activation)
        print(self.actor_teacher_backbone)

        # Value function
        critic_layers = mlp_factory(activation,num_prop+self.scan_encoder_output_dim+priv_encoder_output_dim+32,1,critic_hidden_dims,last_act=False)
        self.critic = nn.Sequential(*critic_layers)

        # cost function
        cost_layers = mlp_factory(activation,num_prop+self.scan_encoder_output_dim+priv_encoder_output_dim+32,cost_dims,critic_hidden_dims,last_act=False)
        cost_layers.append(nn.Softplus())
        self.cost = nn.Sequential(*cost_layers)

        # Action noise
        self.std = nn.Parameter(init_noise_std * torch.ones(num_actions))
        self.distribution = None
        # disable args validation for speedup
        Normal.set_default_validate_args = False

    @staticmethod
    # not used at the moment
    def init_weights(sequential, scales):
        [torch.nn.init.orthogonal_(module.weight, gain=scales[idx]) for idx, module in
         enumerate(mod for mod in sequential if isinstance(mod, nn.Linear))]
        
    def set_teacher_act(self,flag):
        self.teacher_act = flag
        if self.teacher_act:
            print("acting by teacher")
        else:
            print("acting by student")

    def reset(self, dones=None):
        pass

    def forward(self):
        raise NotImplementedError
    
    def get_std(self):
        return self.std
    
    @property
    def action_mean(self):
        return self.distribution.mean

    @property
    def action_std(self):
        return self.distribution.stddev
    
    @property
    def entropy(self):
        return self.distribution.entropy().sum(dim=-1)

    def update_distribution(self, obs):
        mean = self.act_teacher(obs)
        self.distribution = Normal(mean, mean*0. + self.get_std())

    def act(self, obs,**kwargs):
        self.update_distribution(obs)
        return self.distribution.sample()
    
    def get_actions_log_prob(self, actions):
        return self.distribution.log_prob(actions).sum(dim=-1)
    
    def act_teacher(self,obs, **kwargs):
        obs_prop = obs[:, :self.num_prop]
        obs_hist = obs[:, -self.num_hist*self.num_prop:].view(-1, self.num_hist, self.num_prop)
        mean = self.actor_teacher_backbone(obs_prop,obs_hist)
        return mean
        
    def evaluate(self, obs, **kwargs):
        obs_prop = obs[:, :self.num_prop]
        
        scan_latent = self.infer_scandots_latent(obs)
        latent = self.infer_priv_latent(obs)
        history_latent = self.infer_hist_latent(obs)

        backbone_input = torch.cat([obs_prop,latent,scan_latent,history_latent], dim=1)
        value = self.critic(backbone_input)
        return value
    
    def evaluate_cost(self,obs, **kwargs):
        obs_prop = obs[:, :self.num_prop]
        
        scan_latent = self.infer_scandots_latent(obs)
        latent = self.infer_priv_latent(obs)
        history_latent = self.infer_hist_latent(obs)

        backbone_input = torch.cat([obs_prop,latent,scan_latent,history_latent], dim=1)
        value = self.cost(backbone_input)
        return value
    
    def infer_priv_latent(self, obs):
        priv = obs[:, self.num_prop + self.num_scan: self.num_prop + self.num_scan + self.num_priv_latent]
        return self.priv_encoder(priv)
    
    def infer_scandots_latent(self, obs):
        scan = obs[:, self.num_prop:self.num_prop + self.num_scan]
        return self.scan_encoder(scan)
    
    def infer_hist_latent(self, obs):
        hist = obs[:, -self.num_hist*self.num_prop:]
        return self.history_encoder(hist.view(-1, self.num_hist, self.num_prop))
    
    
    def imitation_learning_loss(self, obs):
        obs_prop = obs[:, :self.num_prop]
        priv = obs[:, self.num_prop + self.num_scan: self.num_prop + self.num_scan + 7]
        target = torch.cat([priv,obs_prop],dim=-1)

        obs_hist = obs[:, -self.num_hist*self.num_prop:].view(-1, self.num_hist, self.num_prop)
        predicted = self.actor_teacher_backbone.predict_next_state(obs_hist)
        loss = F.mse_loss(predicted,target)
        return loss
    
    def imitation_mode(self):
        pass
    
    def save_torch_jit_policy(self,path,device):
        obs_demo_input = torch.randn(1,self.num_prop).to(device)
        hist_demo_input = torch.randn(1,self.num_hist,self.num_prop).to(device)
        model_jit = torch.jit.trace(self.actor_teacher_backbone,(obs_demo_input,hist_demo_input))
        model_jit.save(path)

# class ActorCriticBarlowTwins(nn.Module):
#     is_recurrent = False
#     def __init__(self,  num_prop,
#                         num_scan,
#                         num_critic_obs,
#                         num_priv_latent, 
#                         num_hist,
#                         num_actions,
#                         scan_encoder_dims=[256, 256, 256],
#                         actor_hidden_dims=[256, 256, 256],
#                         critic_hidden_dims=[256, 256, 256],
#                         activation='elu',
#                         init_noise_std=1.0,
#                         **kwargs):
#         super(ActorCriticBarlowTwins, self).__init__()

#         self.kwargs = kwargs
#         priv_encoder_dims= kwargs['priv_encoder_dims']
#         cost_dims = kwargs['num_costs']
#         activation = get_activation(activation)
#         self.num_prop = num_prop
#         self.num_scan = num_scan
#         self.num_hist = num_hist
#         self.num_actions = num_actions
#         self.num_priv_latent = num_priv_latent
#         self.if_scan_encode = scan_encoder_dims is not None and num_scan > 0

#         self.teacher_act = kwargs['teacher_act']
#         if self.teacher_act:
#             print("ppo with teacher actor")
#         else:
#             print("ppo with teacher actor")

#         self.imi_flag = kwargs['imi_flag']
#         if self.imi_flag:
#             print("run imitation")
#         else:
#             print("no imitation")

#         if len(priv_encoder_dims) > 0:
#             priv_encoder_layers = mlp_factory(activation,num_priv_latent,None,priv_encoder_dims,last_act=True)
#             self.priv_encoder = nn.Sequential(*priv_encoder_layers)
#             priv_encoder_output_dim = priv_encoder_dims[-1]
#         else:
#             self.priv_encoder = nn.Identity()
#             priv_encoder_output_dim = num_priv_latent

#         if self.if_scan_encode:
#             # scan_encoder_layers = mlp_factory(activation,num_scan,None,scan_encoder_dims,last_act=True)
#             # self.scan_encoder = nn.Sequential(*scan_encoder_layers)
#             # self.scan_encoder_output_dim = scan_encoder_dims[-1]
#             scan_encoder_layers = mlp_factory(activation,num_scan,scan_encoder_dims[-1],scan_encoder_dims[:-1],last_act=False)
#             self.scan_encoder = nn.Sequential(*scan_encoder_layers)
#             self.scan_encoder_output_dim = scan_encoder_dims[-1]
#         else:
#             print("not using scan encoder")
#             self.scan_encoder = nn.Identity()
#             self.scan_encoder_output_dim = num_scan

#         self.history_encoder = StateHistoryEncoder(activation, num_prop, num_hist, 16)

#         # #MlpBarlowTwinsActor
#         # self.actor_teacher_backbone = MlpBarlowTwinsActor(num_prop=num_prop,
#         #                               num_hist=5,
#         #                               num_actions=num_actions,
#         #                               actor_dims=[512,256,128],
#         #                               mlp_encoder_dims=[512,256,128],
#         #                               activation=activation,
#         #                               latent_dim=16,
#         #                               obs_encoder_dims=[256,128])
#         self.actor_teacher_backbone = MlpVQVAEActor(num_prop=num_prop,
#                                 num_hist=5,
#                                 num_actions=num_actions,
#                                 actor_dims=[512,256,128],
#                                 mlp_encoder_dims=[128,64],
#                                 activation=activation,
#                                 latent_dim=16,
#                                 obs_encoder_dims=[128,64])
#         # self.actor_teacher_backbone = MlpSimSiamActor(num_prop=num_prop,
#         #                         num_hist=5,
#         #                         num_actions=num_actions,
#         #                         actor_dims=[512,256,128],
#         #                         mlp_encoder_dims=[128,64],
#         #                         activation=activation,
#         #                         latent_dim=16,
#         #                         obs_encoder_dims=[128,64])
#         # self.actor_teacher_backbone = MlpMAEActor(num_prop=num_prop,
#         #                         num_hist=5,
#         #                         num_actions=num_actions,
#         #                         actor_dims=[512,256,128],
#         #                         mlp_encoder_dims=[128,64],
#         #                         activation=activation,
#         #                         latent_dim=16,
#         #                         obs_encoder_dims=[128,64])
#         print(self.actor_teacher_backbone)

#         # Value function
#         critic_layers = mlp_factory(activation,num_prop+self.scan_encoder_output_dim+priv_encoder_output_dim,1,critic_hidden_dims,last_act=False)
#         self.critic = nn.Sequential(*critic_layers)

#         # cost function
#         cost_layers = mlp_factory(activation,num_prop+self.scan_encoder_output_dim+priv_encoder_output_dim,cost_dims,critic_hidden_dims,last_act=False)
#         cost_layers.append(nn.Softplus())
#         self.cost = nn.Sequential(*cost_layers)

#         # Action noise
#         self.std = nn.Parameter(init_noise_std * torch.ones(num_actions))
#         self.distribution = None
#         # disable args validation for speedup
#         Normal.set_default_validate_args = False

#     @staticmethod
#     # not used at the moment
#     def init_weights(sequential, scales):
#         [torch.nn.init.orthogonal_(module.weight, gain=scales[idx]) for idx, module in
#          enumerate(mod for mod in sequential if isinstance(mod, nn.Linear))]
        
#     def set_teacher_act(self,flag):
#         self.teacher_act = flag
#         if self.teacher_act:
#             print("acting by teacher")
#         else:
#             print("acting by student")

#     def reset(self, dones=None):
#         pass

#     def forward(self):
#         raise NotImplementedError
    
#     def get_std(self):
#         return self.std
    
#     @property
#     def action_mean(self):
#         return self.distribution.mean

#     @property
#     def action_std(self):
#         return self.distribution.stddev
    
#     @property
#     def entropy(self):
#         return self.distribution.entropy().sum(dim=-1)

#     def update_distribution(self, obs):
#         mean = self.act_teacher(obs)
#         self.distribution = Normal(mean, mean*0. + self.get_std())

#     def act(self, obs,**kwargs):
#         self.update_distribution(obs)
#         return self.distribution.sample()
    
#     def get_actions_log_prob(self, actions):
#         return self.distribution.log_prob(actions).sum(dim=-1)
    
#     def act_teacher(self,obs, **kwargs):
#         obs_prop = obs[:, :self.num_prop]
#         obs_hist = obs[:, -self.num_hist*self.num_prop:].view(-1, self.num_hist, self.num_prop)
#         mean = self.actor_teacher_backbone(obs_prop,obs_hist)
#         return mean
        
#     def evaluate(self, obs, **kwargs):
#         obs_prop = obs[:, :self.num_prop]
        
#         scan_latent = self.infer_scandots_latent(obs)
#         latent = self.infer_priv_latent(obs)
#         #history_latent = self.infer_hist_latent(obs)

#         backbone_input = torch.cat([obs_prop,latent,scan_latent], dim=1)
#         value = self.critic(backbone_input)
#         return value
    
#     def evaluate_cost(self,obs, **kwargs):
#         obs_prop = obs[:, :self.num_prop]
        
#         scan_latent = self.infer_scandots_latent(obs)
#         latent = self.infer_priv_latent(obs)
#         #history_latent = self.infer_hist_latent(obs)

#         backbone_input = torch.cat([obs_prop,latent,scan_latent], dim=1)
#         value = self.cost(backbone_input)
#         return value
    
#     def infer_priv_latent(self, obs):
#         priv = obs[:, self.num_prop + self.num_scan: self.num_prop + self.num_scan + self.num_priv_latent]
#         return self.priv_encoder(priv)
    
#     def infer_scandots_latent(self, obs):
#         scan = obs[:, self.num_prop:self.num_prop + self.num_scan]
#         return self.scan_encoder(scan)
    
#     def infer_hist_latent(self, obs):
#         hist = obs[:, -self.num_hist*self.num_prop:]
#         return self.history_encoder(hist.view(-1, self.num_hist, self.num_prop))
    
#     def imitation_learning_loss(self, obs):
#         obs_prop = obs[:, :self.num_prop]
#         obs_hist = obs[:, -self.num_hist*self.num_prop:].view(-1, self.num_hist, self.num_prop)
#         priv = obs[:, self.num_prop + self.num_scan: self.num_prop + self.num_scan + 3]

#         # loss = self.actor_teacher_backbone.BarlowTwinsLoss(obs_prop,obs_hist,priv,5e-3)
#         # loss = self.actor_teacher_backbone.SimSiamLoss(obs_prop,obs_hist,priv)
#         loss = self.actor_teacher_backbone.VaeLoss(obs_prop,obs_hist,priv)
#         #loss = self.actor_teacher_backbone.maeLoss(obs_prop,obs_hist,priv)
#         # loss = recon_loss + kl_loss + mseloss
#         return loss
    
#     def imitation_mode(self):
#         pass
    
#     def save_torch_jit_policy(self,path,device):
#         self.actor_teacher_backbone.eval()
#         obs_demo_input = torch.randn(1,self.num_prop).half().to(device)
#         hist_demo_input = torch.randn(1,self.num_hist,self.num_prop).half().to(device)
#         model_jit = torch.jit.trace(self.actor_teacher_backbone,(obs_demo_input,hist_demo_input))
#         model_jit.save(path)

# class ActorCriticBarlowTwins(nn.Module):
#     is_recurrent = False
#     def __init__(self,  num_prop,
#                         num_scan,
#                         num_critic_obs,
#                         num_priv_latent, 
#                         num_hist,
#                         num_actions,
#                         scan_encoder_dims=[256, 256, 256],
#                         actor_hidden_dims=[256, 256, 256],
#                         critic_hidden_dims=[256, 256, 256],
#                         activation='elu',
#                         init_noise_std=1.0,
#                         **kwargs):
#         super(ActorCriticBarlowTwins, self).__init__()

#         self.kwargs = kwargs
#         priv_encoder_dims= kwargs['priv_encoder_dims']
#         cost_dims = kwargs['num_costs']
#         activation = get_activation(activation)
#         self.num_prop = num_prop
#         self.num_scan = num_scan
#         self.num_hist = num_hist
#         self.num_actions = num_actions
#         self.num_priv_latent = num_priv_latent
#         self.if_scan_encode = scan_encoder_dims is not None and num_scan > 0

#         self.teacher_act = kwargs['teacher_act']
#         if self.teacher_act:
#             print("ppo with teacher actor")
#         else:
#             print("ppo with teacher actor")

#         self.imi_flag = kwargs['imi_flag']
#         if self.imi_flag:
#             print("run imitation")
#         else:
#             print("no imitation")

#         if len(priv_encoder_dims) > 0:
#             priv_encoder_layers = mlp_factory(activation,num_priv_latent,None,priv_encoder_dims,last_act=True)
#             self.priv_encoder = nn.Sequential(*priv_encoder_layers)
#             priv_encoder_output_dim = priv_encoder_dims[-1]
#         else:
#             self.priv_encoder = nn.Identity()
#             priv_encoder_output_dim = num_priv_latent

#         if self.if_scan_encode:
#             # scan_encoder_layers = mlp_factory(activation,num_scan,None,scan_encoder_dims,last_act=True)
#             # self.scan_encoder = nn.Sequential(*scan_encoder_layers)
#             # self.scan_encoder_output_dim = scan_encoder_dims[-1]
#             scan_encoder_layers = mlp_factory(activation,num_scan,scan_encoder_dims[-1],scan_encoder_dims[:-1],last_act=False)
#             self.scan_encoder = nn.Sequential(*scan_encoder_layers)
#             self.scan_encoder_output_dim = scan_encoder_dims[-1]
#         else:
#             print("not using scan encoder")
#             self.scan_encoder = nn.Identity()
#             self.scan_encoder_output_dim = num_scan

#         self.history_encoder = StateHistoryEncoder(activation, num_prop, num_hist, 16)

#         # #MlpBarlowTwinsActor
#         # self.actor_teacher_backbone = MlpBarlowTwinsActor(num_prop=num_prop,
#         #                               num_hist=5,
#         #                               num_actions=num_actions,
#         #                               actor_dims=[512,256,128],
#         #                               mlp_encoder_dims=[512,256,128],
#         #                               activation=activation,
#         #                               latent_dim=16,
#         #                               obs_encoder_dims=[256,128])
#         self.actor_teacher_backbone = MlpVQVAEActor(num_prop=num_prop-3,
#                                 num_hist=5,
#                                 num_actions=num_actions,
#                                 actor_dims=[512,256,128],
#                                 mlp_encoder_dims=[128,64],
#                                 activation=activation,
#                                 latent_dim=16,
#                                 obs_encoder_dims=[128,64])
#         # self.actor_teacher_backbone = MlpSimSiamActor(num_prop=num_prop-3,
#         #                         num_hist=5,
#         #                         num_actions=num_actions,
#         #                         actor_dims=[512,256,128],
#         #                         mlp_encoder_dims=[128,64],
#         #                         activation=activation,
#         #                         latent_dim=16,
#         #                         obs_encoder_dims=[128,64])
#         # self.actor_teacher_backbone = MlpMAEActor(num_prop=num_prop,
#         #                         num_hist=5,
#         #                         num_actions=num_actions,
#         #                         actor_dims=[512,256,128],
#         #                         mlp_encoder_dims=[128,64],
#         #                         activation=activation,
#         #                         latent_dim=16,
#         #                         obs_encoder_dims=[128,64])
#         print(self.actor_teacher_backbone)

#         # Value function
#         critic_layers = mlp_factory(activation,num_prop+self.scan_encoder_output_dim+priv_encoder_output_dim,1,critic_hidden_dims,last_act=False)
#         self.critic = nn.Sequential(*critic_layers)

#         # cost function
#         cost_layers = mlp_factory(activation,num_prop+self.scan_encoder_output_dim+priv_encoder_output_dim,cost_dims,critic_hidden_dims,last_act=False)
#         cost_layers.append(nn.Softplus())
#         self.cost = nn.Sequential(*cost_layers)

#         # Action noise
#         self.std = nn.Parameter(init_noise_std * torch.ones(num_actions))
#         self.distribution = None
#         # disable args validation for speedup
#         Normal.set_default_validate_args = False

#     @staticmethod
#     # not used at the moment
#     def init_weights(sequential, scales):
#         [torch.nn.init.orthogonal_(module.weight, gain=scales[idx]) for idx, module in
#          enumerate(mod for mod in sequential if isinstance(mod, nn.Linear))]
        
#     def set_teacher_act(self,flag):
#         self.teacher_act = flag
#         if self.teacher_act:
#             print("acting by teacher")
#         else:
#             print("acting by student")

#     def reset(self, dones=None):
#         pass

#     def forward(self):
#         raise NotImplementedError
    
#     def get_std(self):
#         return self.std
    
#     @property
#     def action_mean(self):
#         return self.distribution.mean

#     @property
#     def action_std(self):
#         return self.distribution.stddev
    
#     @property
#     def entropy(self):
#         return self.distribution.entropy().sum(dim=-1)

#     def update_distribution(self, obs):
#         mean = self.act_teacher(obs)
#         self.distribution = Normal(mean, mean*0. + self.get_std())

#     def act(self, obs,**kwargs):
#         self.update_distribution(obs)
#         return self.distribution.sample()
    
#     def get_actions_log_prob(self, actions):
#         return self.distribution.log_prob(actions).sum(dim=-1)
    
#     def act_teacher(self,obs, **kwargs):
#         # obs_prop = obs[:, :self.num_prop]
#         # obs_hist = obs[:, -self.num_hist*self.num_prop:].view(-1, self.num_hist, self.num_prop)
#         obs_prop = obs[:, 3:self.num_prop]
#         obs_hist = obs[:, -self.num_hist*self.num_prop:].view(-1, self.num_hist, self.num_prop)[:,:,3:]
#         mean = self.actor_teacher_backbone(obs_prop,obs_hist)
#         return mean
        
#     def evaluate(self, obs, **kwargs):
#         obs_prop = obs[:, :self.num_prop]
        
#         scan_latent = self.infer_scandots_latent(obs)
#         latent = self.infer_priv_latent(obs)
#         #history_latent = self.infer_hist_latent(obs)

#         backbone_input = torch.cat([obs_prop,latent,scan_latent], dim=1)
#         value = self.critic(backbone_input)
#         return value
    
#     def evaluate_cost(self,obs, **kwargs):
#         obs_prop = obs[:, :self.num_prop]
        
#         scan_latent = self.infer_scandots_latent(obs)
#         latent = self.infer_priv_latent(obs)
#         #history_latent = self.infer_hist_latent(obs)

#         backbone_input = torch.cat([obs_prop,latent,scan_latent], dim=1)
#         value = self.cost(backbone_input)
#         return value
    
#     def infer_priv_latent(self, obs):
#         priv = obs[:, self.num_prop + self.num_scan: self.num_prop + self.num_scan + self.num_priv_latent]
#         return self.priv_encoder(priv)
    
#     def infer_scandots_latent(self, obs):
#         scan = obs[:, self.num_prop:self.num_prop + self.num_scan]
#         return self.scan_encoder(scan)
    
#     def infer_hist_latent(self, obs):
#         hist = obs[:, -self.num_hist*self.num_prop:]
#         return self.history_encoder(hist.view(-1, self.num_hist, self.num_prop))
    
#     def imitation_learning_loss(self, obs):
#         # obs_prop = obs[:, :self.num_prop]
#         # obs_hist = obs[:, -self.num_hist*self.num_prop:].view(-1, self.num_hist, self.num_prop)
#         obs_prop = obs[:, 3:self.num_prop]
#         obs_hist = obs[:, -self.num_hist*self.num_prop:].view(-1, self.num_hist, self.num_prop)
#         priv = obs_hist[:,-1,:3]

#         # loss = self.actor_teacher_backbone.BarlowTwinsLoss(obs_prop,obs_hist,priv,5e-3)
#         # loss = self.actor_teacher_backbone.SimSiamLoss(obs_prop,obs_hist[:,:,3:],priv)
#         loss = self.actor_teacher_backbone.VaeLoss(obs_prop,obs_hist[:,:,3:],priv)
#         #loss = self.actor_teacher_backbone.maeLoss(obs_prop,obs_hist,priv)
#         # loss = recon_loss + kl_loss + mseloss
#         return loss
    
#     def imitation_mode(self):
#         pass
    
#     def save_torch_jit_policy(self,path,device):
#         self.actor_teacher_backbone.eval()
#         obs_demo_input = torch.randn(1,self.num_prop-3).half().to(device)
#         hist_demo_input = torch.randn(1,self.num_hist,self.num_prop-3).half().to(device)
#         model_jit = torch.jit.trace(self.actor_teacher_backbone,(obs_demo_input,hist_demo_input))
#         model_jit.save(path)

class ActorCriticBarlowTwins(nn.Module):
    is_recurrent = False
    def __init__(self,  num_prop,
                        num_scan,
                        num_critic_obs,
                        num_priv_latent, 
                        num_hist,
                        num_actions,
                        scan_encoder_dims=[256, 256, 256],
                        actor_hidden_dims=[256, 256, 256],
                        critic_hidden_dims=[256, 256, 256],
                        activation='elu',
                        init_noise_std=1.0,
                        **kwargs):
        super(ActorCriticBarlowTwins, self).__init__()

        self.kwargs = kwargs
        priv_encoder_dims= kwargs['priv_encoder_dims']
        cost_dims = kwargs['num_costs']
        activation = get_activation(activation)
        self.num_prop = num_prop
        self.num_scan = num_scan
        self.num_hist = num_hist
        self.num_actions = num_actions
        self.num_priv_latent = num_priv_latent
        self.if_scan_encode = scan_encoder_dims is not None and num_scan > 0

        # 对齐 env 配置: n_proprio + n_scan + history_len*n_proprio + n_priv_latent
        #V4
        self.num_obs = num_prop + num_scan + num_hist * num_prop + num_priv_latent
        self.obs_normalize = EmpiricalNormalization(self.num_obs)

        self.teacher_act = kwargs['teacher_act']
        if self.teacher_act:
            print("ppo with teacher actor")
        else:
            print("ppo with teacher actor")

        self.imi_flag = kwargs['imi_flag']
        if self.imi_flag:
            print("run imitation")
        else:
            print("no imitation")

        if len(priv_encoder_dims) > 0:
            priv_encoder_layers = mlp_factory(activation,num_priv_latent,None,priv_encoder_dims,last_act=True)
            self.priv_encoder = nn.Sequential(*priv_encoder_layers)
            priv_encoder_output_dim = priv_encoder_dims[-1]
        else:
            self.priv_encoder = nn.Identity()
            priv_encoder_output_dim = num_priv_latent

        if self.if_scan_encode:
            # scan_encoder_layers = mlp_factory(activation,num_scan,None,scan_encoder_dims,last_act=True)
            # self.scan_encoder = nn.Sequential(*scan_encoder_layers)
            # self.scan_encoder_output_dim = scan_encoder_dims[-1]
            scan_encoder_layers = mlp_factory(activation,num_scan,scan_encoder_dims[-1],scan_encoder_dims[:-1],last_act=False)
            self.scan_encoder = nn.Sequential(*scan_encoder_layers)
            self.scan_encoder_output_dim = scan_encoder_dims[-1]
        else:
            print("not using scan encoder")
            self.scan_encoder = nn.Identity()
            self.scan_encoder_output_dim = num_scan

        self.history_encoder = StateHistoryEncoder(activation, num_prop, num_hist, 16)

        #MlpBarlowTwinsActor
        #V1
        self.actor_teacher_backbone = MlpBarlowTwinsActor(num_prop=num_prop-3,
                                      num_hist=5,
                                      num_scan=187,
                                      num_actions=num_actions,
                                      actor_dims=[512,256,128],
                                      mlp_encoder_dims=[128,64],
                                      activation=activation,
                                      latent_dim=16,
                                      obs_encoder_dims=[128,64])
        print(self.actor_teacher_backbone)

        # Value function
        critic_layers = mlp_factory(activation,num_prop+self.scan_encoder_output_dim+priv_encoder_output_dim,1,critic_hidden_dims,last_act=False)
        self.critic = nn.Sequential(*critic_layers)

        # cost function
        cost_layers = mlp_factory(activation,num_prop+self.scan_encoder_output_dim+priv_encoder_output_dim,cost_dims,critic_hidden_dims,last_act=False)
        cost_layers.append(nn.Softplus())
        self.cost = nn.Sequential(*cost_layers)

        # Action noise
        self.std = nn.Parameter(init_noise_std * torch.ones(num_actions))
        self.distribution = None
        # disable args validation for speedup
        Normal.set_default_validate_args = False

        
    @staticmethod
    # not used at the moment
    def init_weights(sequential, scales):
        [torch.nn.init.orthogonal_(module.weight, gain=scales[idx]) for idx, module in
         enumerate(mod for mod in sequential if isinstance(mod, nn.Linear))]
        
    def set_teacher_act(self,flag):
        self.teacher_act = flag
        if self.teacher_act:
            print("acting by teacher")
        else:
            print("acting by student")

    def reset(self, dones=None):
        pass

    def forward(self):
        raise NotImplementedError
    
    def get_std(self):
        return self.std
    
    @property
    def action_mean(self):
        return self.distribution.mean

    @property
    def action_std(self):
        return self.distribution.stddev
    
    @property
    def entropy(self):
        return self.distribution.entropy().sum(dim=-1)
    #V1   act
    def update_distribution(self, obs):
        mean = self.act_teacher(obs)
        self.distribution = Normal(mean, mean*0. + self.get_std())

    def act(self, obs,**kwargs):
    # def act(self, obs,infos,**kwargs):
        self.update_distribution(obs)
        # self.infos = infos
        return self.distribution.sample()
    
    def get_actions_log_prob(self, actions):
        return self.distribution.log_prob(actions).sum(dim=-1)

    def act_teacher(self,obs, **kwargs):
        # obs_prop = obs[:, :self.num_prop]
        # obs_hist = obs[:, -self.num_hist*self.num_prop:].view(-1, self.num_hist, self.num_prop)
        obs_prop = obs[:, 3:self.num_prop]#不包括机身的线速度
        obs_hist = obs[:, -self.num_hist*self.num_prop:].view(-1, self.num_hist, self.num_prop)[:,:,3:]#不包括机身的线速度
        obs_scan = obs[:,self.num_prop:self.num_prop+self.num_scan]
        # #V4
        # scan_start = self.num_prop
        # scan_length = self.num_hist * self.num_scan  # 比如 10 * 187 = 1870
        # scan_end = scan_start + scan_length
        # # 提取并 reshape 成 3D 张量 (b, 10, 187)
        # obs_scan_hist = obs[:, scan_start:scan_end].view(-1, self.num_hist, self.num_scan)

        mean = self.actor_teacher_backbone(obs_prop,obs_hist,obs_scan)
        return mean
        # # 4. 送入修改后的网络 backbone
        # # 注意：现在传入的是 obs_scan_hist，并且需要解包两个返回值 (mean, memory_state)
        # mean, memory_state = self.actor_teacher_backbone(obs_prop, obs_hist, obs_scan_hist)
        # self.memory_state = memory_state
        # return mean

    def evaluate(self, obs, **kwargs):
        obs = self.obs_normalize(obs)

        obs_prop = obs[:, :self.num_prop]
        
        scan_latent = self.infer_scandots_latent(obs)
        latent = self.infer_priv_latent(obs)
        #history_latent = self.infer_hist_latent(obs)

        backbone_input = torch.cat([obs_prop,latent,scan_latent], dim=1)
        value = self.critic(backbone_input)
        return value
    
    def evaluate_cost(self,obs, **kwargs):
        obs = self.obs_normalize(obs)

        obs_prop = obs[:, :self.num_prop]
        
        scan_latent = self.infer_scandots_latent(obs)
        latent = self.infer_priv_latent(obs)
        #history_latent = self.infer_hist_latent(obs)

        backbone_input = torch.cat([obs_prop,latent,scan_latent], dim=1)
        value = self.cost(backbone_input)
        return value
    
    def infer_priv_latent(self, obs):
        priv = obs[:, self.num_prop + self.num_scan: self.num_prop + self.num_scan + self.num_priv_latent]
        return self.priv_encoder(priv)
    
    def infer_scandots_latent(self, obs):
        scan = obs[:, self.num_prop:self.num_prop + self.num_scan]
        return self.scan_encoder(scan)
    
    def infer_hist_latent(self, obs):
        hist = obs[:, -self.num_hist*self.num_prop:]
        return self.history_encoder(hist.view(-1, self.num_hist, self.num_prop))
    # V1   imitation_learning_loss
    def imitation_learning_loss(self, obs,imi_weight=1):
        # obs_prop = obs[:, :self.num_prop]
        # obs_hist = obs[:, -self.num_hist*self.num_prop:].view(-1, self.num_hist, self.num_prop)
        obs_prop = obs[:, 3:self.num_prop]
        obs_hist = obs[:, -self.num_hist*self.num_prop:].view(-1, self.num_hist, self.num_prop)
        scan = obs[:, self.num_prop:self.num_prop + self.num_scan]
        
        # contact = obs[:, self.num_prop + self.num_scan: self.num_prop + self.num_scan + 4]
        # vel = obs_hist[:,-1,:3]

        # priv = torch.cat([contact,vel],dim=-1)
        priv = obs_hist[:,-1,:3]#从最后一个历史状态中取出机身的线速度作为priv输入
        
        priv_position = obs[:,self.num_prop + self.num_scan:self.num_prop + self.num_scan+12]
        loss = self.actor_teacher_backbone.BarlowTwinsLoss(obs_prop,obs_hist[:,:,3:],priv,5e-3)
        loss1 = self.actor_teacher_backbone.Position_Mseloss(obs_prop,priv_position)
        loss2 = self.actor_teacher_backbone.Scan_layer_Mseloss(scan)

        # loss = self.actor_teacher_backbone.SimSiamLoss(obs_prop,obs_hist[:,:,3:],priv,scan)
        # loss = self.actor_teacher_backbone.VaeLoss(obs_prop,obs_hist[:,:,3:],priv,scan)
        # loss = self.actor_teacher_backbone.VaeLoss(obs_prop,obs_hist[:,:,3:],priv)
        # loss = self.actor_teacher_backbone.maeLoss(obs_prop,obs_hist,priv)
        # loss = recon_loss + kl_loss + mseloss
        return loss + 0.5 * loss1 + 0.5 * loss2,loss1,loss2
        # return loss

    # #V4
    # def imitation_learning_loss(self, obs,imi_weight=1):
    #     # obs_prop = obs[:, :self.num_prop]
    #     # obs_hist = obs[:, -self.num_hist*self.num_prop:].view(-1, self.num_hist, self.num_prop)
    #     obs_prop = obs[:, 3:self.num_prop]
    #     obs_hist = obs[:, -self.num_hist*self.num_prop:].view(-1, self.num_hist, self.num_prop)
    #     # scan = obs[:, self.num_prop:self.num_prop + self.num_scan]
        
        
    #     # contact = obs[:, self.num_prop + self.num_scan: self.num_prop + self.num_scan + 4]
    #     # vel = obs_hist[:,-1,:3]

    #     # priv = torch.cat([contact,vel],dim=-1)
    #     priv = obs_hist[:,-1,:3]#从最后一个历史状态中取出机身的线速度作为priv输入
    #     true_clearance_batch = obs[:, -self.num_hist * self.num_prop - 4 : -self.num_hist * self.num_prop]

    #     # priv_position = obs[:,self.num_prop + self.num_scan:self.num_prop + self.num_scan+12]
    #     loss = self.actor_teacher_backbone.BarlowTwinsLoss(obs_prop,obs_hist[:,:,3:],priv,5e-3)
    #     # loss1 = self.actor_teacher_backbone.Position_Mseloss(obs_prop,priv_position)
    #     # loss2 = self.actor_teacher_backbone.Scan_layer_Mseloss(scan)
    #     clearance_loss = self.actor_teacher_backbone.clearance_loss(self.memory_state,true_clearance_batch)

    #     # loss = self.actor_teacher_backbone.SimSiamLoss(obs_prop,obs_hist[:,:,3:],priv,scan)
    #     # loss = self.actor_teacher_backbone.VaeLoss(obs_prop,obs_hist[:,:,3:],priv,scan)
    #     # loss = self.actor_teacher_backbone.VaeLoss(obs_prop,obs_hist[:,:,3:],priv)
    #     # loss = self.actor_teacher_backbone.maeLoss(obs_prop,obs_hist,priv)
    #     # loss = recon_loss + kl_loss + mseloss
    #     # return loss + 0.5 * loss1 + 0.5 * loss2,loss1,loss2
    #     # print(f"【DEBUG】原始 Clearance Loss 数值: {clearance_loss.item()}")
    #     return loss + 20 * clearance_loss,clearance_loss
    #     # return loss
    
    def imitation_mode(self):
        pass
    #V1
    def save_torch_jit_policy(self,path,device):
        self.actor_teacher_backbone.eval()

        obs_demo_input = torch.randn(1,self.num_prop-3).half().to(device)
        hist_demo_input = torch.randn(1,self.num_hist,self.num_prop-3).half().to(device)
        obs_scan_demo_input = torch.zeros(1, self.num_scan).half().to(device)
        # model_jit = torch.jit.trace(self.actor_teacher_backbone,(obs_demo_input,hist_demo_input))
        model_jit = torch.jit.trace(self.actor_teacher_backbone,(obs_demo_input,hist_demo_input,obs_scan_demo_input))
        model_jit.save(path)

class ActorCriticMixedBarlowTwins(nn.Module):
    is_recurrent = False
    def __init__(self,  num_prop,
                        num_scan,
                        num_critic_obs,
                        num_priv_latent, 
                        num_hist,
                        num_actions,
                        scan_encoder_dims=[256, 256, 256],
                        actor_hidden_dims=[256, 256, 256],
                        critic_hidden_dims=[256, 256, 256],
                        activation='elu',
                        init_noise_std=1.0,
                        **kwargs):
        super(ActorCriticMixedBarlowTwins, self).__init__()

        self.kwargs = kwargs
        priv_encoder_dims= kwargs['priv_encoder_dims']
        cost_dims = kwargs['num_costs']
        activation = get_activation(activation)
        self.num_prop = num_prop
        self.num_scan = num_scan
        self.num_hist = num_hist
        self.num_actions = num_actions
        self.num_priv_latent = num_priv_latent
        self.if_scan_encode = scan_encoder_dims is not None and num_scan > 0

        self.teacher_act = kwargs['teacher_act']
        if self.teacher_act:
            print("ppo with teacher actor")
        else:
            print("ppo with teacher actor")

        self.imi_flag = kwargs['imi_flag']
        if self.imi_flag:
            print("run imitation")
        else:
            print("no imitation")

        if len(priv_encoder_dims) > 0:
            priv_encoder_layers = mlp_factory(activation,num_priv_latent,None,priv_encoder_dims,last_act=True)
            self.priv_encoder = nn.Sequential(*priv_encoder_layers)
            priv_encoder_output_dim = priv_encoder_dims[-1]
        else:
            self.priv_encoder = nn.Identity()
            priv_encoder_output_dim = num_priv_latent

        if self.if_scan_encode:
            # scan_encoder_layers = mlp_factory(activation,num_scan,None,scan_encoder_dims,last_act=True)
            # self.scan_encoder = nn.Sequential(*scan_encoder_layers)
            # self.scan_encoder_output_dim = scan_encoder_dims[-1]
            scan_encoder_layers = mlp_factory(activation,num_scan,scan_encoder_dims[-1],scan_encoder_dims[:-1],last_act=False)
            self.scan_encoder = nn.Sequential(*scan_encoder_layers)
            self.scan_encoder_output_dim = scan_encoder_dims[-1]
        else:
            self.scan_encoder = nn.Identity()
            self.scan_encoder_output_dim = num_scan

        self.history_encoder = StateHistoryEncoder(activation, num_prop, num_hist, 16)

        # #MlpBarlowTwinsActor
        self.actor_teacher_backbone = MixedMlpBarlowTwinsActor(num_prop=num_prop,
                                      num_hist=5,
                                      num_actions=num_actions,
                                      actor_dims=[512,256,128],
                                      mlp_encoder_dims=[128,64],
                                      activation=activation,
                                      latent_dim=16,
                                      obs_encoder_dims=[128,64])
        print(self.actor_teacher_backbone)

        # Value function
        critic_layers = mlp_factory(activation,num_prop+self.scan_encoder_output_dim+priv_encoder_output_dim+16,1,critic_hidden_dims,last_act=False)
        self.critic = nn.Sequential(*critic_layers)

        # cost function
        cost_layers = mlp_factory(activation,num_prop+self.scan_encoder_output_dim+priv_encoder_output_dim+16,cost_dims,critic_hidden_dims,last_act=False)
        cost_layers.append(nn.Softplus())
        self.cost = nn.Sequential(*cost_layers)

        # Action noise
        self.std = nn.Parameter(init_noise_std * torch.ones(num_actions))
        self.distribution = None
        # disable args validation for speedup
        Normal.set_default_validate_args = False

    @staticmethod
    # not used at the moment
    def init_weights(sequential, scales):
        [torch.nn.init.orthogonal_(module.weight, gain=scales[idx]) for idx, module in
         enumerate(mod for mod in sequential if isinstance(mod, nn.Linear))]
        
    def set_teacher_act(self,flag):
        self.teacher_act = flag
        if self.teacher_act:
            print("acting by teacher")
        else:
            print("acting by student")

    def reset(self, dones=None):
        pass

    def forward(self):
        raise NotImplementedError
    
    def get_std(self):
        return self.std
    
    @property
    def action_mean(self):
        return self.distribution.mean

    @property
    def action_std(self):
        return self.distribution.stddev
    
    @property
    def entropy(self):
        return self.distribution.entropy().sum(dim=-1)

    def update_distribution(self, obs):
        mean = self.act_teacher(obs)
        self.distribution = Normal(mean, mean*0. + self.get_std())

    def act(self, obs,**kwargs):
        self.update_distribution(obs)
        return self.distribution.sample()
    
    def get_actions_log_prob(self, actions):
        return self.distribution.log_prob(actions).sum(dim=-1)
    
    def act_teacher(self,obs, **kwargs):
        obs_prop = obs[:, :self.num_prop]
        obs_hist = obs[:, -self.num_hist*self.num_prop:].view(-1, self.num_hist, self.num_prop)
        mean = self.actor_teacher_backbone(obs_prop,obs_hist)
        return mean
        
    def evaluate(self, obs, **kwargs):
        obs_prop = obs[:, :self.num_prop]
        
        scan_latent = self.infer_scandots_latent(obs)
        latent = self.infer_priv_latent(obs)
        history_latent = self.infer_hist_latent(obs)

        backbone_input = torch.cat([obs_prop,latent,scan_latent,history_latent], dim=1)
        value = self.critic(backbone_input)
        return value
    
    def evaluate_cost(self,obs, **kwargs):
        obs_prop = obs[:, :self.num_prop]
        
        scan_latent = self.infer_scandots_latent(obs)
        latent = self.infer_priv_latent(obs)
        history_latent = self.infer_hist_latent(obs)

        backbone_input = torch.cat([obs_prop,latent,scan_latent,history_latent], dim=1)
        value = self.cost(backbone_input)
        return value
    
    def infer_priv_latent(self, obs):
        priv = obs[:, self.num_prop + self.num_scan: self.num_prop + self.num_scan + self.num_priv_latent]
        return self.priv_encoder(priv)
    
    def infer_scandots_latent(self, obs):
        scan = obs[:, self.num_prop:self.num_prop + self.num_scan]
        return self.scan_encoder(scan)
    
    def infer_hist_latent(self, obs):
        hist = obs[:, -self.num_hist*self.num_prop:]
        return self.history_encoder(hist.view(-1, self.num_hist, self.num_prop))
    
    def imitation_learning_loss(self, obs):
        obs_prop = obs[:, :self.num_prop]
        obs_hist = obs[:, -self.num_hist*self.num_prop:].view(-1, self.num_hist, self.num_prop)
        # priv = obs[:, self.num_prop + self.num_scan: self.num_prop + self.num_scan + 7]
        priv = obs[:, self.num_prop + self.num_scan: self.num_prop + self.num_scan + 3]
        loss = self.actor_teacher_backbone.BarlowTwinsLoss(obs_prop,obs_hist,priv,5e-3)
        return loss
    
    def imitation_mode(self):
        pass
    
    def save_torch_jit_policy(self,path,device):
        obs_demo_input = torch.randn(1,self.num_prop).half().to(device)
        hist_demo_input = torch.randn(1,self.num_hist,self.num_prop).half().to(device)
        model_jit = torch.jit.trace(self.actor_teacher_backbone,(obs_demo_input,hist_demo_input))
        model_jit.save(path)

class ActorCriticStateTransformer(nn.Module):
    is_recurrent = False
    def __init__(self,  num_prop,
                        num_scan,
                        num_critic_obs,
                        num_priv_latent, 
                        num_hist,
                        num_actions,
                        scan_encoder_dims=[256, 256, 256],
                        actor_hidden_dims=[256, 256, 256],
                        critic_hidden_dims=[256, 256, 256],
                        activation='elu',
                        init_noise_std=1.0,
                        **kwargs):
        super(ActorCriticStateTransformer, self).__init__()

        self.kwargs = kwargs
        priv_encoder_dims= kwargs['priv_encoder_dims']
        cost_dims = kwargs['num_costs']
        activation = get_activation(activation)
        self.num_prop = num_prop
        self.num_scan = num_scan
        self.num_hist = num_hist
        self.num_actions = num_actions
        self.num_priv_latent = num_priv_latent
        self.if_scan_encode = scan_encoder_dims is not None and num_scan > 0

        self.teacher_act = kwargs['teacher_act']
        if self.teacher_act:
            print("ppo with teacher actor")
        else:
            print("ppo with student actor")

        self.imi_flag = kwargs['imi_flag']
        if self.imi_flag:
            print("run imitation")
        else:
            print("no imitation")

        if len(priv_encoder_dims) > 0:
            priv_encoder_layers = mlp_factory(activation,num_priv_latent,None,priv_encoder_dims,last_act=True)
            self.priv_encoder = nn.Sequential(*priv_encoder_layers)
            priv_encoder_output_dim = priv_encoder_dims[-1]
        else:
            self.priv_encoder = nn.Identity()
            priv_encoder_output_dim = num_priv_latent

        if self.if_scan_encode:
            scan_encoder_layers = mlp_factory(activation,num_scan,None,scan_encoder_dims,last_act=True)
            self.scan_encoder = nn.Sequential(*scan_encoder_layers)
            self.scan_encoder_output_dim = scan_encoder_dims[-1]
        else:
            self.scan_encoder = nn.Identity()
            self.scan_encoder_output_dim = num_scan

        self.history_encoder = StateHistoryEncoder(activation, num_prop, num_hist, 16)

        #state transformer
        self.actor_student_backbone = StateCausalTransformerActor()
        print(self.actor_student_backbone)
        actor_teacher_layers = mlp_factory(activation,num_prop+priv_encoder_output_dim,num_actions,actor_hidden_dims,last_act=False)

        self.actor_teacher_backbone = nn.Sequential(*actor_teacher_layers)

        # Value function
        critic_layers = mlp_factory(activation,num_prop+self.scan_encoder_output_dim+priv_encoder_output_dim+16,1,critic_hidden_dims,last_act=False)
        self.critic = nn.Sequential(*critic_layers)

        # cost function
        cost_layers = mlp_factory(activation,num_prop+self.scan_encoder_output_dim+priv_encoder_output_dim+16,cost_dims,critic_hidden_dims,last_act=False)
        cost_layers.append(nn.Softplus())
        self.cost = nn.Sequential(*cost_layers)

        # Action noise
        self.std = nn.Parameter(init_noise_std * torch.ones(num_actions))
        self.distribution = None
        # disable args validation for speedup
        Normal.set_default_validate_args = False

    @staticmethod
    # not used at the moment
    def init_weights(sequential, scales):
        [torch.nn.init.orthogonal_(module.weight, gain=scales[idx]) for idx, module in
         enumerate(mod for mod in sequential if isinstance(mod, nn.Linear))]
        
    def set_teacher_act(self,flag):
        self.teacher_act = flag
        if self.teacher_act:
            print("acting by teacher")
        else:
            print("acting by student")

    def reset(self, dones=None):
        pass

    def forward(self):
        raise NotImplementedError
    
    def get_std(self):
        return self.std
    
    @property
    def action_mean(self):
        return self.distribution.mean

    @property
    def action_std(self):
        return self.distribution.stddev
    
    @property
    def entropy(self):
        return self.distribution.entropy().sum(dim=-1)

    def update_distribution(self, obs):
        if self.teacher_act:
            mean = self.act_teacher(obs)
        else:
            mean = self.act_student(obs)
        self.distribution = Normal(mean, mean*0. + self.get_std())

    def act(self, obs,**kwargs):
        self.update_distribution(obs)
        return self.distribution.sample()
    
    def get_actions_log_prob(self, actions):
        return self.distribution.log_prob(actions).sum(dim=-1)
    
    def act_teacher(self,obs, **kwargs):
        obs_prop = obs[:, :self.num_prop]

        latent = self.infer_priv_latent(obs)
        #hist_latent = self.infer_hist_latent(obs)
        #scan_latent = self.infer_scandots_latent(obs)

        backbone_input = torch.cat([obs_prop,latent], dim=1)
        mean = self.actor_teacher_backbone(backbone_input)
        return mean
    
    def act_student(self,obs,**kwargs):
        obs_prop = obs[:, :self.num_prop]
        obs_hist = obs[:, -self.num_hist*self.num_prop:].view(-1, self.num_hist, self.num_prop)
        mean = self.actor_student_backbone(obs_prop,obs_hist)
        return mean
        
    def evaluate(self, obs, **kwargs):
        obs_prop = obs[:, :self.num_prop]
        
        scan_latent = self.infer_scandots_latent(obs)
        latent = self.infer_priv_latent(obs)
        hist_latent = self.infer_hist_latent(obs)

        backbone_input = torch.cat([obs_prop,latent,scan_latent,hist_latent], dim=1)
        value = self.critic(backbone_input)
        return value
    
    def evaluate_cost(self,obs, **kwargs):
        obs_prop = obs[:, :self.num_prop]
        
        scan_latent = self.infer_scandots_latent(obs)
        latent = self.infer_priv_latent(obs)
        hist_latent = self.infer_hist_latent(obs)

        backbone_input = torch.cat([obs_prop,latent,scan_latent,hist_latent], dim=1)
        value = self.cost(backbone_input)
        return value
    
    def infer_priv_latent(self, obs):
        priv = obs[:, self.num_prop + self.num_scan: self.num_prop + self.num_scan + self.num_priv_latent]
        return self.priv_encoder(priv)
    
    def infer_scandots_latent(self, obs):
        scan = obs[:, self.num_prop:self.num_prop + self.num_scan]
        return self.scan_encoder(scan)
    
    def infer_hist_latent(self, obs):
        hist = obs[:, -self.num_hist*self.num_prop:]
        return self.history_encoder(hist.view(-1, self.num_hist, self.num_prop))
    
    def imitation_learning_loss(self, obs):
        # obs_prop = obs[:, :self.num_prop]
        # obs_hist = obs[:, -self.num_hist*self.num_prop:].view(-1, self.num_hist, self.num_prop)
        # target_action = obs_prop[:,-12:]
        # priv = obs[:, self.num_prop + self.num_scan: self.num_prop + self.num_scan + 3]

        # predicted_action,predicted_vel = self.actor_student_backbone.predict_next_state(obs_hist,obs_prop[:,6:9])

        # loss = 0.1*F.mse_loss(predicted_action,target_action) + 0.1*F.mse_loss(predicted_vel,priv)
        with torch.no_grad():
            target_action = self.act_teacher(obs)
        predicted_action = self.act_student(obs)

        loss = 0.1*F.mse_loss(predicted_action,target_action.detach())
        return loss
    
    def imitation_mode(self):
        print('turning actor teacher into eval')
        self.actor_teacher_backbone.eval()
        self.scan_encoder.eval()
        self.priv_encoder.eval()
    
    def save_torch_jit_policy(self,path,device):
        obs_demo_input = torch.randn(1,self.num_prop).half().to(device)
        hist_demo_input = torch.randn(1,self.num_hist,self.num_prop).half().to(device)

        self.actor_student_backbone.eval()
        model_jit = torch.jit.trace(self.actor_student_backbone,(obs_demo_input,hist_demo_input))
        print(model_jit.code)
        model_jit.save(path)

class ActorCriticTransBarlowTwins(nn.Module):
    is_recurrent = False
    def __init__(self,  num_prop,
                        num_scan,
                        num_critic_obs,
                        num_priv_latent, 
                        num_hist,
                        num_actions,
                        scan_encoder_dims=[256, 256, 256],
                        actor_hidden_dims=[256, 256, 256],
                        critic_hidden_dims=[256, 256, 256],
                        activation='elu',
                        init_noise_std=1.0,
                        **kwargs):
        super(ActorCriticTransBarlowTwins, self).__init__()

        self.kwargs = kwargs
        priv_encoder_dims= kwargs['priv_encoder_dims']
        cost_dims = kwargs['num_costs']
        activation = get_activation(activation)
        self.num_prop = num_prop
        self.num_scan = num_scan
        self.num_hist = num_hist
        self.num_actions = num_actions
        self.num_priv_latent = num_priv_latent
        self.if_scan_encode = scan_encoder_dims is not None and num_scan > 0

        self.teacher_act = kwargs['teacher_act']
        if self.teacher_act:
            print("ppo with teacher actor")
        else:
            print("ppo with teacher actor")

        self.imi_flag = kwargs['imi_flag']
        if self.imi_flag:
            print("run imitation")
        else:
            print("no imitation")

        if len(priv_encoder_dims) > 0:
            priv_encoder_layers = mlp_factory(activation,num_priv_latent,None,priv_encoder_dims,last_act=True)
            self.priv_encoder = nn.Sequential(*priv_encoder_layers)
            priv_encoder_output_dim = priv_encoder_dims[-1]
        else:
            self.priv_encoder = nn.Identity()
            priv_encoder_output_dim = num_priv_latent

        if self.if_scan_encode:
            scan_encoder_layers = mlp_factory(activation,num_scan,None,scan_encoder_dims,last_act=True)
            self.scan_encoder = nn.Sequential(*scan_encoder_layers)
            self.scan_encoder_output_dim = scan_encoder_dims[-1]
        else:
            self.scan_encoder = nn.Identity()
            self.scan_encoder_output_dim = num_scan

        self.history_encoder = StateHistoryEncoder(activation, num_prop, num_hist, 16)

        # TransBarlowTwinsActor
        self.actor_teacher_backbone = TransMlpBarlowTwinsActor(num_prop=num_prop,
                                      num_hist=5,
                                      num_actions=num_actions,
                                      actor_dims=[256,128],
                                      mlp_encoder_dims=[512,256,128],
                                      activation=activation,
                                      latent_dim=16,
                                      obs_encoder_dims=[256,128])
        print(self.actor_teacher_backbone)

        # Value function
        critic_layers = mlp_factory(activation,num_prop+self.scan_encoder_output_dim+priv_encoder_output_dim+16,1,critic_hidden_dims,last_act=False)
        self.critic = nn.Sequential(*critic_layers)

        # cost function
        cost_layers = mlp_factory(activation,num_prop+self.scan_encoder_output_dim+priv_encoder_output_dim+16,cost_dims,critic_hidden_dims,last_act=False)
        cost_layers.append(nn.Softplus())
        self.cost = nn.Sequential(*cost_layers)

        # Action noise
        self.std = nn.Parameter(init_noise_std * torch.ones(num_actions))
        self.distribution = None
        # disable args validation for speedup
        Normal.set_default_validate_args = False

    @staticmethod
    # not used at the moment
    def init_weights(sequential, scales):
        [torch.nn.init.orthogonal_(module.weight, gain=scales[idx]) for idx, module in
         enumerate(mod for mod in sequential if isinstance(mod, nn.Linear))]
        
    def set_teacher_act(self,flag):
        self.teacher_act = flag
        if self.teacher_act:
            print("acting by teacher")
        else:
            print("acting by student")

    def reset(self, dones=None):
        pass

    def forward(self):
        raise NotImplementedError
    
    def get_std(self):
        return self.std
        # return torch.clamp(self.std,0,1)
    
    @property
    def action_mean(self):
        return self.distribution.mean

    @property
    def action_std(self):
        return self.distribution.stddev
    
    @property
    def entropy(self):
        return self.distribution.entropy().sum(dim=-1)

    def update_distribution(self, obs):
        mean = self.act_teacher(obs)
        self.distribution = Normal(mean, mean*0. + self.get_std())

    def act(self, obs,**kwargs):
        self.update_distribution(obs)
        return self.distribution.sample()
    
    def get_actions_log_prob(self, actions):
        return self.distribution.log_prob(actions).sum(dim=-1)
    
    def act_teacher(self,obs, **kwargs):
        obs_prop = obs[:, :self.num_prop]
        obs_hist = obs[:, -self.num_hist*self.num_prop:].view(-1, self.num_hist, self.num_prop)
        mean = self.actor_teacher_backbone(obs_prop,obs_hist)
        return mean
        
    def evaluate(self, obs, **kwargs):
        obs_prop = obs[:, :self.num_prop]
        
        scan_latent = self.infer_scandots_latent(obs)
        latent = self.infer_priv_latent(obs)
        history_latent = self.infer_hist_latent(obs)

        backbone_input = torch.cat([obs_prop,latent,scan_latent,history_latent], dim=1)
        value = self.critic(backbone_input)
        return value
    
    def evaluate_cost(self,obs, **kwargs):
        obs_prop = obs[:, :self.num_prop]
        
        scan_latent = self.infer_scandots_latent(obs)
        latent = self.infer_priv_latent(obs)
        history_latent = self.infer_hist_latent(obs)

        backbone_input = torch.cat([obs_prop,latent,scan_latent,history_latent], dim=1)
        value = self.cost(backbone_input)
        return value
    
    def infer_priv_latent(self, obs):
        priv = obs[:, self.num_prop + self.num_scan: self.num_prop + self.num_scan + self.num_priv_latent]
        return self.priv_encoder(priv)
    
    def infer_scandots_latent(self, obs):
        scan = obs[:, self.num_prop:self.num_prop + self.num_scan]
        return self.scan_encoder(scan)
    
    def infer_hist_latent(self, obs):
        hist = obs[:, -self.num_hist*self.num_prop:]
        return self.history_encoder(hist.view(-1, self.num_hist, self.num_prop))
    
    def imitation_learning_loss(self, obs):
        obs_prop = obs[:, :self.num_prop]
        obs_hist = obs[:, -self.num_hist*self.num_prop:].view(-1, self.num_hist, self.num_prop)
        priv = obs[:, self.num_prop + self.num_scan: self.num_prop + self.num_scan + 7]

        loss = self.actor_teacher_backbone.BarlowTwinsLoss(obs_prop,obs_hist,priv,5e-3)
        return loss
    
    def imitation_mode(self):
        pass
    
    def save_torch_jit_policy(self,path,device):
        obs_demo_input = torch.randn(1,self.num_prop).to(device)
        hist_demo_input = torch.randn(1,self.num_hist,self.num_prop).to(device)
        model_jit = torch.jit.trace(self.actor_teacher_backbone,(obs_demo_input,hist_demo_input))
        model_jit.save(path)

class ActorCriticRnnBarlowTwins(nn.Module):
    is_recurrent = False
    def __init__(self,  num_prop,
                        num_scan,
                        num_critic_obs,
                        num_priv_latent, 
                        num_hist,
                        num_actions,
                        scan_encoder_dims=[256, 256, 256],
                        actor_hidden_dims=[256, 256, 256],
                        critic_hidden_dims=[256, 256, 256],
                        activation='elu',
                        init_noise_std=1.0,
                        **kwargs):
        super(ActorCriticRnnBarlowTwins, self).__init__()

        self.kwargs = kwargs
        priv_encoder_dims= kwargs['priv_encoder_dims']
        cost_dims = kwargs['num_costs']
        activation = get_activation(activation)
        self.num_prop = num_prop
        self.num_scan = num_scan
        self.num_hist = num_hist
        self.num_actions = num_actions
        self.num_priv_latent = num_priv_latent
        self.if_scan_encode = scan_encoder_dims is not None and num_scan > 0

        self.teacher_act = kwargs['teacher_act']
        if self.teacher_act:
            print("ppo with teacher actor")
        else:
            print("ppo with teacher actor")

        self.imi_flag = kwargs['imi_flag']
        if self.imi_flag:
            print("run imitation")
        else:
            print("no imitation")

        if len(priv_encoder_dims) > 0:
            priv_encoder_layers = mlp_factory(activation,num_priv_latent,None,priv_encoder_dims,last_act=False)
            self.priv_encoder = nn.Sequential(*priv_encoder_layers)
            priv_encoder_output_dim = priv_encoder_dims[-1]
        else:
            self.priv_encoder = nn.Identity()
            priv_encoder_output_dim = num_priv_latent

        if self.if_scan_encode:
            scan_encoder_layers = mlp_factory(activation,num_scan,scan_encoder_dims[-1],scan_encoder_dims[:-1],last_act=False)
            self.scan_encoder = nn.Sequential(*scan_encoder_layers)
            print(self.scan_encoder)
            self.scan_encoder_output_dim = scan_encoder_dims[-1]
        else:
            self.scan_encoder = nn.Identity()
            self.scan_encoder_output_dim = num_scan

        self.history_encoder = StateHistoryEncoder(activation, num_prop, num_hist, 16)

        # #MlpBarlowTwinsActor
        self.actor_teacher_backbone = RnnBarlowTwinsActor(num_prop=num_prop,
                                      num_hist=10,
                                      num_actions=num_actions,
                                      actor_dims=[512,256,128],
                                      rnn_encoder_dims=[64],
                                      activation=activation,
                                      latent_dim=16,
                                      obs_encoder_dims=[256,128])
        print(self.actor_teacher_backbone)

        # Value function
        critic_layers = mlp_factory(activation,num_prop+self.scan_encoder_output_dim+priv_encoder_output_dim+16,1,critic_hidden_dims,last_act=False)
        self.critic = nn.Sequential(*critic_layers)

        # cost function
        cost_layers = mlp_factory(activation,num_prop+self.scan_encoder_output_dim+priv_encoder_output_dim+16,cost_dims,critic_hidden_dims,last_act=False)
        cost_layers.append(nn.Softplus())
        self.cost = nn.Sequential(*cost_layers)

        # Action noise
        self.std = nn.Parameter(init_noise_std * torch.ones(num_actions))
        self.distribution = None
        # disable args validation for speedup
        Normal.set_default_validate_args = False

    @staticmethod
    # not used at the moment
    def init_weights(sequential, scales):
        [torch.nn.init.orthogonal_(module.weight, gain=scales[idx]) for idx, module in
         enumerate(mod for mod in sequential if isinstance(mod, nn.Linear))]
        
    def set_teacher_act(self,flag):
        self.teacher_act = flag
        if self.teacher_act:
            print("acting by teacher")
        else:
            print("acting by student")

    def reset(self, dones=None):
        pass

    def forward(self):
        raise NotImplementedError
    
    def get_std(self):
        return self.std
    
    @property
    def action_mean(self):
        return self.distribution.mean

    @property
    def action_std(self):
        return self.distribution.stddev
    
    @property
    def entropy(self):
        return self.distribution.entropy().sum(dim=-1)

    def update_distribution(self, obs):
        mean = self.act_teacher(obs)
        self.distribution = Normal(mean, mean*0. + self.get_std())

    def act(self, obs,**kwargs):
        self.update_distribution(obs)
        return self.distribution.sample()
    
    def get_actions_log_prob(self, actions):
        return self.distribution.log_prob(actions).sum(dim=-1)
    
    def act_teacher(self,obs, **kwargs):
        obs_prop = obs[:, :self.num_prop]
        obs_hist = obs[:, -self.num_hist*self.num_prop:].view(-1, self.num_hist, self.num_prop)
        mean = self.actor_teacher_backbone(obs_prop,obs_hist)
        return mean
        
    def evaluate(self, obs, **kwargs):
        obs_prop = obs[:, :self.num_prop]
        
        scan_latent = self.infer_scandots_latent(obs)
        latent = self.infer_priv_latent(obs)
        history_latent = self.infer_hist_latent(obs)

        backbone_input = torch.cat([obs_prop,latent,scan_latent,history_latent], dim=1)
        value = self.critic(backbone_input)
        return value
    
    def evaluate_cost(self,obs, **kwargs):
        obs_prop = obs[:, :self.num_prop]
        
        scan_latent = self.infer_scandots_latent(obs)
        latent = self.infer_priv_latent(obs)
        history_latent = self.infer_hist_latent(obs)

        backbone_input = torch.cat([obs_prop,latent,scan_latent,history_latent], dim=1)
        value = self.cost(backbone_input)
        return value
    
    def infer_priv_latent(self, obs):
        priv = obs[:, self.num_prop + self.num_scan: self.num_prop + self.num_scan + self.num_priv_latent]
        return self.priv_encoder(priv)
    
    def infer_scandots_latent(self, obs):
        scan = obs[:, self.num_prop:self.num_prop + self.num_scan]
        return self.scan_encoder(scan)
    
    def infer_hist_latent(self, obs):
        hist = obs[:, -self.num_hist*self.num_prop:]
        return self.history_encoder(hist.view(-1, self.num_hist, self.num_prop))
    
    def imitation_learning_loss(self, obs):
        obs_prop = obs[:, :self.num_prop]
        obs_hist = obs[:, -self.num_hist*self.num_prop:].view(-1, self.num_hist, self.num_prop)
        priv = obs[:, self.num_prop + self.num_scan: self.num_prop + self.num_scan + 3]

        loss = self.actor_teacher_backbone.BarlowTwinsLoss(obs_prop,obs_hist,priv,5e-3)
        return loss
    
    def imitation_mode(self):
        pass
    
    def save_torch_jit_policy(self,path,device):
        obs_demo_input = torch.randn(1,self.num_prop).half().to(device)
        hist_demo_input = torch.randn(1,self.num_hist,self.num_prop).half().to(device)
        model_jit = torch.jit.trace(self.actor_teacher_backbone,(obs_demo_input,hist_demo_input))
        model_jit.save(path)

class ActorCriticVqvae(nn.Module):
    is_recurrent = False
    def __init__(self,  num_prop,
                        num_scan,
                        num_critic_obs,
                        num_priv_latent, 
                        num_hist,
                        num_actions,
                        scan_encoder_dims=[256, 256, 256],
                        actor_hidden_dims=[256, 256, 256],
                        critic_hidden_dims=[256, 256, 256],
                        activation='elu',
                        init_noise_std=1.0,
                        **kwargs):
        super(ActorCriticVqvae, self).__init__()

        self.kwargs = kwargs
        priv_encoder_dims= kwargs['priv_encoder_dims']
        cost_dims = kwargs['num_costs']
        activation = get_activation(activation)
        self.num_prop = num_prop
        self.num_scan = num_scan
        self.num_hist = num_hist
        self.num_actions = num_actions
        self.num_priv_latent = num_priv_latent
        self.if_scan_encode = scan_encoder_dims is not None and num_scan > 0

        self.teacher_act = kwargs['teacher_act']
        if self.teacher_act:
            print("ppo with teacher actor")
        else:
            print("ppo with student actor")

        self.imi_flag = kwargs['imi_flag']
        if self.imi_flag:
            print("run imitation")
        else:
            print("no imitation")

        if len(priv_encoder_dims) > 0:
            priv_encoder_layers = mlp_factory(activation,num_priv_latent,None,priv_encoder_dims,last_act=True)
            self.priv_encoder = nn.Sequential(*priv_encoder_layers)
            priv_encoder_output_dim = priv_encoder_dims[-1]
        else:
            self.priv_encoder = nn.Identity()
            priv_encoder_output_dim = num_priv_latent

        if self.if_scan_encode:
            scan_encoder_layers = mlp_factory(activation,num_scan,None,scan_encoder_dims,last_act=True)
            self.scan_encoder = nn.Sequential(*scan_encoder_layers)
            self.scan_encoder_output_dim = scan_encoder_dims[-1]
        else:
            self.scan_encoder = nn.Identity()
            self.scan_encoder_output_dim = num_scan

        #state transformer
        self.actor_student_backbone = MlpVQVAEActor(num_prop=num_prop-3,
                                num_hist=5,
                                num_actions=num_actions,
                                actor_dims=[512,256,128],
                                mlp_encoder_dims=[128,64],
                                activation=activation,
                                latent_dim=16,
                                obs_encoder_dims=[128,64])
        print(self.actor_student_backbone)
        actor_teacher_layers = mlp_factory(activation,num_prop+priv_encoder_output_dim+self.scan_encoder_output_dim,num_actions,actor_hidden_dims,last_act=False)
        self.actor_teacher_backbone = nn.Sequential(*actor_teacher_layers)
        print(self.actor_teacher_backbone)

        # Value function
        critic_layers = mlp_factory(activation,num_prop+self.scan_encoder_output_dim+priv_encoder_output_dim,1,critic_hidden_dims,last_act=False)
        self.critic = nn.Sequential(*critic_layers)

        # cost function
        cost_layers = mlp_factory(activation,num_prop+self.scan_encoder_output_dim+priv_encoder_output_dim,cost_dims,critic_hidden_dims,last_act=False)
        cost_layers.append(nn.Softplus())
        self.cost = nn.Sequential(*cost_layers)

        # Action noise
        self.std = nn.Parameter(init_noise_std * torch.ones(num_actions))
        self.distribution = None
        # disable args validation for speedup
        Normal.set_default_validate_args = False

    @staticmethod
    # not used at the moment
    def init_weights(sequential, scales):
        [torch.nn.init.orthogonal_(module.weight, gain=scales[idx]) for idx, module in
         enumerate(mod for mod in sequential if isinstance(mod, nn.Linear))]
        
    def set_teacher_act(self,flag):
        self.teacher_act = flag
        if self.teacher_act:
            print("acting by teacher")
        else:
            print("acting by student")

    def reset(self, dones=None):
        pass

    def forward(self):
        raise NotImplementedError
    
    def get_std(self):
        return self.std
    
    @property
    def action_mean(self):
        return self.distribution.mean

    @property
    def action_std(self):
        return self.distribution.stddev
    
    @property
    def entropy(self):
        return self.distribution.entropy().sum(dim=-1)

    def update_distribution(self, obs):
        if self.teacher_act:
            mean = self.act_teacher(obs)
        else:
            mean = self.act_student(obs)
        self.distribution = Normal(mean, mean*0. + self.get_std())

    def act(self, obs,**kwargs):
        self.update_distribution(obs)
        return self.distribution.sample()
    
    def get_actions_log_prob(self, actions):
        return self.distribution.log_prob(actions).sum(dim=-1)
    
    def act_teacher(self,obs, **kwargs):
        obs_prop = obs[:, :self.num_prop]

        latent = self.infer_priv_latent(obs)
        scan_latent = self.infer_scandots_latent(obs)

        backbone_input = torch.cat([obs_prop,latent,scan_latent], dim=1)
        mean = self.actor_teacher_backbone(backbone_input)
        return mean
    
    def act_student(self,obs,**kwargs):
        obs_prop = obs[:, 3:self.num_prop]
        obs_hist = obs[:, -self.num_hist*self.num_prop:].view(-1, self.num_hist, self.num_prop)[:,:,3:]
        mean = self.actor_student_backbone(obs_prop,obs_hist)
        return mean
        
    def evaluate(self, obs, **kwargs):
        obs_prop = obs[:, :self.num_prop]
        
        scan_latent = self.infer_scandots_latent(obs)
        latent = self.infer_priv_latent(obs)

        backbone_input = torch.cat([obs_prop,latent,scan_latent], dim=1)
        value = self.critic(backbone_input)
        return value
    
    def evaluate_cost(self,obs, **kwargs):
        obs_prop = obs[:, :self.num_prop]
        
        scan_latent = self.infer_scandots_latent(obs)
        latent = self.infer_priv_latent(obs)

        backbone_input = torch.cat([obs_prop,latent,scan_latent], dim=1)
        value = self.cost(backbone_input)
        return value
    
    def infer_priv_latent(self, obs):
        priv = obs[:, self.num_prop + self.num_scan: self.num_prop + self.num_scan + self.num_priv_latent]
        return self.priv_encoder(priv)
    
    def infer_scandots_latent(self, obs):
        scan = obs[:, self.num_prop:self.num_prop + self.num_scan]
        return self.scan_encoder(scan)
    
    def imitation_learning_loss(self, obs,imi_weight=1):

        obs_prop = obs[:, 3:self.num_prop]
        obs_hist = obs[:, -self.num_hist*self.num_prop:].view(-1, self.num_hist, self.num_prop)
        priv = obs_hist[:,-1,:3]

        vqvae_loss = self.actor_student_backbone.VaeLoss(obs_prop,obs_hist[:,:,3:],priv)

        # mimic term
        with torch.no_grad():
            target_action = self.act_teacher(obs)
        predicted_action = self.act_student(obs)

        # vqvae update term
        loss = imi_weight*F.mse_loss(predicted_action,target_action.detach()) + 0.1*vqvae_loss
        return loss
    
    def imitation_mode(self):
        print('turning actor teacher into eval')
        self.actor_teacher_backbone.eval()
        self.cost.eval()
        self.critic.eval()
        self.scan_encoder.eval()
        self.priv_encoder.eval()
        #self.actor_student_backbone.Vae.eval()
        self.teacher_act = False
    
    def save_torch_jit_policy(self,path,device):
       
        obs_demo_input = torch.randn(1,self.num_prop-3).to(device)
        hist_demo_input = torch.randn(1,self.num_hist,self.num_prop-3).to(device)
        self.actor_student_backbone.eval()
        model_jit = torch.jit.trace(self.actor_student_backbone,(obs_demo_input,hist_demo_input))
        print(model_jit.code)
        model_jit.save(path)