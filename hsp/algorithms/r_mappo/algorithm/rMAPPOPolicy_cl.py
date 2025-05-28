# 假設在一個新的檔案中，例如 hsp/algorithms/r_mappo_cl/r_mappo_policy_cl.py

import torch
import torch.nn as nn
import torch.optim as optim
from hsp.algorithms.r_mappo.algorithm.rMAPPOPolicy import R_MAPPOPolicy #
# 假設 R_Actor_CL 和 R_Critic_CL 在同一目錄或可導入路徑下
from .r_actor_critic_cl import R_Actor_CL, R_Critic_CL # 或者您的實際路徑
from hsp.algorithms.utils.rnn import RNNLayer # 用於 Partner Encoder
from hsp.algorithms.utils.mlp import MLPLayer # 可能用於 Projection Head
from hsp.utils.util import check #


class PartnerEncoder(nn.Module):
    def __init__(self, args, partner_obs_action_dim, device):
        super(PartnerEncoder, self).__init__()
        self.hidden_size = args.partner_encoder_hidden_size # 新增的 args 參數
        self.representation_dim = args.partner_representation_dim # 新增的 args 參數
        self._recurrent_N = args.recurrent_N # 可以重用現有的 recurrent_N
        self._use_orthogonal = args.use_orthogonal #
        self.device = device
        self.tpdv = dict(dtype=torch.float32, device=device)

        # 假設 partner_obs_action_dim 是夥伴 (觀測+動作) 特徵拼接後的維度
        self.rnn = RNNLayer(partner_obs_action_dim, self.hidden_size, self._recurrent_N, self._use_orthogonal) #
        
        # 從 RNN 的隱藏狀態輸出到夥伴表徵
        # 這裡可以是一個簡單的線性層，或者更複雜的 MLP
        # 為了簡單，我們直接使用 RNN 的最後隱藏狀態的部分作為表徵，或者加一個線性層
        self.fc_out = nn.Linear(self.hidden_size, self.representation_dim)
        if self._use_orthogonal:
            from hsp.algorithms.utils.util import init as weights_init
            init_method = [nn.init.xavier_uniform_, nn.init.orthogonal_][self._use_orthogonal]
            gain = nn.init.calculate_gain('relu') # 假設激活函數是 ReLU
            weights_init(self.fc_out, init_method, lambda x: nn.init.constant_(x, 0), gain=gain)


    def forward(self, partner_oa_history, partner_rnn_states, masks):
        """
        partner_oa_history: (batch, seq_len, partner_obs_action_dim) 或 (batch * seq_len, partner_obs_action_dim)
                          取決於是逐個時間步處理還是整個序列處理
        partner_rnn_states: (batch, recurrent_N, hidden_size)
        masks: (batch, seq_len, 1) 或 (batch * seq_len, 1)
        """
        partner_oa_history = check(partner_oa_history).to(**self.tpdv)
        partner_rnn_states = check(partner_rnn_states).to(**self.tpdv)
        masks = check(masks).to(**self.tpdv)

        # RNNLayer 期望的輸入是 (N, input_dim) 或 (T*N, input_dim)
        # 如果 partner_oa_history 是 (batch, seq_len, dim)，需要 reshape
        # 假設 partner_oa_history 已經是 (N, dim) 或 (T*N, dim) 的形式，masks 也是對應的
        # 或者，如果 RNNLayer 的 forward 能處理序列，則可以直接傳入
        # 參照 R_Actor 中的用法，通常是 (T*N, dim)
        
        encoded_features, new_partner_rnn_states = self.rnn(partner_oa_history, partner_rnn_states, masks)
        
        # 可以取 RNN 序列的最後一個時間步的輸出，或者對序列輸出進行某種池化
        # 如果是 (T*N, hidden_size)，並且 T > 1，需要決定如何獲取單個表徵
        # 簡單起見，假設我們在更上層處理序列，這裡的 encoded_features 是最後一個時間步的輸出
        # 或者，如果 RNNLayer 的輸出是 (T*N, hidden_size)，我們取最後一個時間步對應的 T*N 中的相關部分
        # 為了簡化，這裡假設 encoded_features 已經是每個序列的最終編碼 (N, hidden_size)
        
        partner_representation = self.fc_out(encoded_features) # (N, representation_dim)
        
        return partner_representation, new_partner_rnn_states


class ProjectionHead(nn.Module):
    def __init__(self, args, representation_dim, device):
        super(ProjectionHead, self).__init__()
        self.projection_dim = args.projection_dim # 新增的 args 參數
        self._use_orthogonal = args.use_orthogonal #
        self.device = device
        self.tpdv = dict(dtype=torch.float32, device=device)

        # 一個簡單的MLP作為投影頭
        # 例如： representation_dim -> hidden_dim -> projection_dim
        # 這裡為了簡化，只用一層線性層 + ReLU + 線性層
        # MLPLayer(input_dim, hidden_size, layer_N, use_orthogonal, activation_id)
        # 如果用 MLPLayer，它內部有 LayerNorm
        # 這裡手動實現一個簡單的
        
        # 獲取激活函數，例如ReLU
        # active_func = [nn.Tanh(), nn.ReLU(), nn.LeakyReLU(), nn.ELU()][args.activation_id] #
        # 這裡簡單使用 ReLU
        
        # 假設 projection_hidden_size 也在 args 中定義
        projection_hidden_size = getattr(args, "projection_hidden_size", representation_dim) # 如果未定義，則與輸入相同

        self.fc1 = nn.Linear(representation_dim, projection_hidden_size)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(projection_hidden_size, self.projection_dim)

        if self._use_orthogonal:
            from hsp.algorithms.utils.util import init as weights_init
            init_method = [nn.init.xavier_uniform_, nn.init.orthogonal_][self._use_orthogonal]
            gain = nn.init.calculate_gain('relu')
            weights_init(self.fc1, init_method, lambda x: nn.init.constant_(x, 0), gain=gain)
            weights_init(self.fc2, init_method, lambda x: nn.init.constant_(x, 0), gain=gain)


    def forward(self, x):
        x = check(x).to(**self.tpdv)
        x = self.fc1(x)
        x = self.relu(x)
        x = self.fc2(x)
        return x


class R_MAPPOPolicy_CL(R_MAPPOPolicy):
    def __init__(self, args, obs_space, share_obs_space, act_space, device=torch.device("cpu")):
        # 不能直接調用 super().__init__，因為父類的 __init__ 會創建標準的 Actor 和 Critic
        # 我們需要先獲取 partner_representation_dim
        
        self.device = device
        self.lr = args.lr #
        self.critic_lr = args.critic_lr #
        self.opti_eps = args.opti_eps #
        self.weight_decay = args.weight_decay #

        self.obs_space = obs_space #
        self.share_obs_space = share_obs_space #
        self.act_space = act_space #
        
        # 1. 初始化夥伴編碼器和投影頭
        #    假設夥伴的觀測和動作拼接後的維度由 args.partner_input_dim 提供
        self.partner_input_dim = args.partner_input_dim # 需要在 config.py 中添加
        self.partner_encoder = PartnerEncoder(args, self.partner_input_dim, device)
        self.projection_head = ProjectionHead(args, args.partner_representation_dim, device)

        # 2. 初始化 R_Actor_CL 和 R_Critic_CL，傳入 partner_representation_dim
        # partner_representation_dim 應與 PartnerEncoder 的輸出維度一致
        self.actor = R_Actor_CL(args, self.obs_space, self.act_space, 
                                args.partner_representation_dim, self.device)
        self.critic = R_Critic_CL(args, self.share_obs_space, 
                                 args.partner_representation_dim, self.device)

        # 3. 初始化優化器
        self.actor_optimizer = optim.Adam(self.actor.parameters(), lr=self.lr, eps=self.opti_eps, weight_decay=self.weight_decay) #
        self.critic_optimizer = optim.Adam(self.critic.parameters(), lr=self.critic_lr, eps=self.opti_eps, weight_decay=self.weight_decay) #
        
        # 為 CL 模塊創建獨立的優化器
        cl_params = list(self.partner_encoder.parameters()) + list(self.projection_head.parameters())
        self.cl_optimizer = optim.Adam(cl_params, lr=getattr(args, "cl_learning_rate", self.lr), eps=self.opti_eps, weight_decay=self.weight_decay)


    def _get_partner_representation(self, partner_oa_history, partner_rnn_states, masks):
        # 這裡的 partner_oa_history, partner_rnn_states, masks 需要從 R_MAPPO_CL 的 ppo_update 中
        # 的 sample 裡提取和準備。
        # 假設它們已經被正確地塑形並傳遞過來。
        partner_representation, updated_partner_rnn_states = self.partner_encoder(partner_oa_history, partner_rnn_states, masks)
        return partner_representation, updated_partner_rnn_states

    def get_contrastive_embeddings(self, partner_oa_history, partner_rnn_states, masks):
        # 用於 R_MAPPO_CL 計算 CL loss
        # 1. 獲取夥伴表徵
        partner_representation, _ = self._get_partner_representation(partner_oa_history, partner_rnn_states, masks)
        # 2. 通過投影頭
        contrastive_embedding = self.projection_head(partner_representation)
        return contrastive_embedding

    # --- 覆寫父類 R_MAPPOPolicy 的方法，加入 partner_representation ---
    # 注意：這裡的 partner_oa_history, partner_rnn_states_encoder, masks_partner_encoder 
    # 需要由調用者 (R_MAPPO_CL) 從批次數據中準備好並傳遞。
    # 這些數據是專門用於夥伴編碼器的。

    def get_actions(self, share_obs, obs, rnn_states_actor, rnn_states_critic, masks,
                    partner_oa_history, partner_rnn_states_encoder, masks_partner_encoder, # 新增參數
                    available_actions=None, deterministic=False, task_id=None, **kwargs):
        
        partner_representation, _ = self._get_partner_representation(partner_oa_history, partner_rnn_states_encoder, masks_partner_encoder)
        
        # 調用 R_Actor_CL.forward
        actions, action_log_probs, rnn_states_actor_new = self.actor(obs, rnn_states_actor, masks, partner_representation, available_actions, deterministic)
        # 調用 R_Critic_CL.forward
        values, rnn_states_critic_new = self.critic(share_obs, rnn_states_critic, masks, partner_representation, task_id=task_id)
        
        return values, actions, action_log_probs, rnn_states_actor_new, rnn_states_critic_new

    def evaluate_actions(self, share_obs, obs, rnn_states_actor, rnn_states_critic, action, masks,
                         partner_oa_history, partner_rnn_states_encoder, masks_partner_encoder, # 新增參數
                         available_actions=None, active_masks=None, task_id=None):
        
        partner_representation, _ = self._get_partner_representation(partner_oa_history, partner_rnn_states_encoder, masks_partner_encoder)
        
        # 調用 R_Actor_CL.evaluate_actions
        # 父類 R_Actor.evaluate_actions 返回 action_log_probs, dist_entropy, values, pred_shaped_info
        # R_Actor_CL.evaluate_actions 應該也返回這些
        action_log_probs, dist_entropy, policy_values, pred_shaped_info = self.actor.evaluate_actions(obs, rnn_states_actor, action, masks, partner_representation, available_actions, active_masks)
        
        # 調用 R_Critic_CL.forward
        values, _ = self.critic(share_obs, rnn_states_critic, masks, partner_representation, task_id=task_id) # rnn_states_critic 的更新在 R_MAPPO_CL 中單獨處理
        
        return values, action_log_probs, dist_entropy, policy_values, pred_shaped_info

    def evaluate_transitions(self, share_obs, obs, rnn_states_actor, rnn_states_critic, action, masks,
                             partner_oa_history, partner_rnn_states_encoder, masks_partner_encoder, # 新增參數
                             available_actions=None, active_masks=None, task_id=None):

        partner_representation, _ = self._get_partner_representation(partner_oa_history, partner_rnn_states_encoder, masks_partner_encoder)

        # 調用 R_Actor_CL.evaluate_transitions
        # R_Actor.evaluate_transitions 返回 action_log_probs, dist_entropy, values, rnn_states (更新後的 actor rnn)
        # R_Actor_CL.evaluate_transitions 應該也返回這些
        action_log_probs, dist_entropy, policy_values, rnn_states_actor_new = self.actor.evaluate_transitions(obs, rnn_states_actor, action, masks, partner_representation, available_actions, active_masks)
        
        # 調用 R_Critic_CL.forward
        values, _ = self.critic(share_obs, rnn_states_critic, masks, partner_representation, task_id=task_id) # rnn_states_critic 的更新在 R_MAPPO_CL 中單獨處理

        return values, action_log_probs, dist_entropy, policy_values, rnn_states_actor_new


    def act(self, obs, rnn_states_actor, masks, 
            partner_oa_history, partner_rnn_states_encoder, masks_partner_encoder, # 新增參數
            available_actions=None, deterministic=False, **kwargs):
        
        partner_representation, updated_partner_rnn_states_encoder = self._get_partner_representation(partner_oa_history, partner_rnn_states_encoder, masks_partner_encoder)
        
        # 調用 R_Actor_CL.forward
        actions, _, rnn_states_actor_new = self.actor(obs, rnn_states_actor, masks, partner_representation, available_actions, deterministic)
        
        # 注意：這裡需要一種方式將 updated_partner_rnn_states_encoder 返回或存儲，
        # 因為 act 通常在 rollout 時逐個時間步調用，需要維護夥伴編碼器的RNN狀態。
        # 一個簡單的做法是讓 act 返回 (actions, rnn_states_actor_new, updated_partner_rnn_states_encoder)
        # 或者 R_MAPPO_CL 在調用 act 時負責管理 partner_rnn_states_encoder 的更新和傳遞。
        # 為了與父類 R_MAPPOPolicy.act 的簽名保持一致（返回 actions, rnn_states_actor），
        # updated_partner_rnn_states_encoder 可能需要通過其他方式處理。
        # 這裡我們先不改變返回簽名，假設上層調用者會處理。
        # 如果 `act` 主要用於評估，那麼夥伴RNN狀態的精確更新可能不那麼關鍵。
        # 但如果是用於 `collect` 數據，則需要。
        # 最好的做法可能是修改 `act` 的返回，或者修改 `R_MAPPO_CL` 中 `collect` 的邏輯。
        # 暫時我們先返回原始簽名，並假設夥伴RNN狀態在更上層處理。
        return actions, rnn_states_actor_new


    def get_probs(self, obs, rnn_states_actor, masks,
                  partner_oa_history, partner_rnn_states_encoder, masks_partner_encoder, # 新增參數
                  available_actions=None):

        partner_representation, updated_partner_rnn_states_encoder = self._get_partner_representation(partner_oa_history, partner_rnn_states_encoder, masks_partner_encoder)
        
        # 調用 R_Actor_CL.get_probs
        action_probs, rnn_states_actor_new = self.actor.get_probs(obs, rnn_states_actor, masks, partner_representation, available_actions=available_actions)
        
        # 同 act 方法，updated_partner_rnn_states_encoder 的處理需要考慮
        return action_probs, rnn_states_actor_new

    def get_action_probs(self, obs, rnn_states_actor, action, masks,
                         partner_oa_history, partner_rnn_states_encoder, masks_partner_encoder, # 新增參數
                         available_actions=None, active_masks=None):

        partner_representation, updated_partner_rnn_states_encoder = self._get_partner_representation(partner_oa_history, partner_rnn_states_encoder, masks_partner_encoder)
        
        # 調用 R_Actor_CL.get_action_probs
        # R_Actor_CL.get_action_probs 返回 action_log_probs, dist_entropy, policy_values, rnn_states_actor_new
        action_log_probs, _, _ , rnn_states_actor_new = self.actor.get_action_probs(obs, rnn_states_actor, action, masks, partner_representation, available_actions, active_masks)
        
        # 同 act 方法，updated_partner_rnn_states_encoder 的處理需要考慮
        return action_log_probs.exp(), rnn_states_actor_new

    # lr_decay, load_checkpoint, to, prep_rollout 可以直接繼承父類的方法
    # 但 load_checkpoint 可能需要額外處理 partner_encoder 和 projection_head 的加載（如果它們也需要保存和加載）
    # to 方法也需要確保新的模塊被移動到正確的 device

    def load_checkpoint(self, ckpt_path):
        super().load_checkpoint(ckpt_path) # 調用父類方法加載 actor 和 critic
        if 'partner_encoder' in ckpt_path and hasattr(self, 'partner_encoder'):
            self.partner_encoder.load_state_dict(torch.load(ckpt_path["partner_encoder"], map_location=self.device))
        if 'projection_head' in ckpt_path and hasattr(self, 'projection_head'):
            self.projection_head.load_state_dict(torch.load(ckpt_path["projection_head"], map_location=self.device))

    def to(self, device):
        super().to(device) # 調用父類方法移動 actor 和 critic
        if hasattr(self, 'partner_encoder'):
            self.partner_encoder.to(device)
        if hasattr(self, 'projection_head'):
            self.projection_head.to(device)
        # 更新 tpdv，雖然父類的 to 可能已經做了，但確保新的模塊的 tpdv 也更新（如果它們有）
        if hasattr(self.partner_encoder, 'tpdv'):
            self.partner_encoder.tpdv['device'] = device
        if hasattr(self.projection_head, 'tpdv'):
            self.projection_head.tpdv['device'] = device


    def prep_training(self): # 新增，因為 R_MAPPO.train() 會調用
        super().prep_training() # 如果父類有此方法，則調用
        if hasattr(self, 'partner_encoder'):
            self.partner_encoder.train()
        if hasattr(self, 'projection_head'):
            self.projection_head.train()

    def prep_rollout(self):
        super().prep_rollout() #
        if hasattr(self, 'partner_encoder'):
            self.partner_encoder.eval()
        if hasattr(self, 'projection_head'):
            self.projection_head.eval()