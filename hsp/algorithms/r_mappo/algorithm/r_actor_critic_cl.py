import numpy as np

import torch
import torch.nn as nn
import torch.nn.functional as F

from hsp.algorithms.utils.util import check, init as weights_init
from hsp.algorithms.utils.act import ACTLayer
from hsp.algorithms.utils.popart import PopArt

from hsp.algorithms.r_mappo.algorithm.r_actor_critic import R_Actor, R_Critic

class R_Actor_CL(R_Actor):
    def __init__(self, args, obs_space, action_space, partner_representation_dim, device=torch.device("cpu")):
        super(R_Actor_CL, self).__init__(args, obs_space, action_space, device)

        # 記錄夥伴表徵的維度
        self.partner_representation_dim = partner_representation_dim

        # 修改 R_Actor 中依賴於輸入維度的部分
        # 原本的 actor_features 來自 self.base 或 self.rnn
        # 現在需要考慮加入 partner_representation 後的維度變化

        # 獲取原始 Actor 特徵的輸出大小
        original_actor_features_dim = self.base.output_size #
        if self._use_naive_recurrent_policy or self._use_recurrent_policy: #
            original_actor_features_dim = self.hidden_size #
        
        # 如果 Actor 使用了 influence policy，其輸入維度也會增加
        # 這部分邏輯在父類中已經處理，這裡的 original_actor_features_dim 應該是 self.mlp 之前的 actor_features 維度
        # 或者更準確地說，是 self.act 輸入層之前的維度
        
        # 新的融合後特徵維度
        # 父類的 self.act 輸入維度是 input_size
        # input_size 在父類中是這樣計算的：
        # actor_features = self.base(obs)
        # input_size = self.base.output_size
        # if self._use_naive_recurrent_policy or self._use_recurrent_policy:
        #     self.rnn = RNNLayer(input_size, self.hidden_size, ...)
        #     input_size = self.hidden_size
        # if self._use_influence_policy:
        #     self.mlp = MLPLayer(...)
        #     input_size += self.hidden_size
        # 所以，我們需要在這個父類的 input_size 基礎上再加上 partner_representation_dim

        # 重新定義 self.act 層，使其接收融合後的特徵
        # 獲取父類計算出的預期輸入給 self.act 的維度
        final_features_dim_before_partner_rep = original_actor_features_dim
        if self._use_influence_policy: #
            # 父類中 influence policy 的 mlp 輸出維度是 self.hidden_size
            final_features_dim_before_partner_rep += self.hidden_size #

        # 新的 self.act 輸入維度
        new_act_input_dim = final_features_dim_before_partner_rep + self.partner_representation_dim
        
        # 覆寫或重新初始化 self.act
        # ACTLayer 的定義在 hsp/algorithms/utils/act.py
        self.act = ACTLayer(action_space, new_act_input_dim, self._use_orthogonal, self._gain) #

        # 如果父類有 self.v_out (use_policy_vhead) 或 self.pred_shaped_info，
        # 它們的輸入維度也需要相應調整
        if self._use_policy_vhead: #
            # 假設它們也使用融合了夥伴表徵的特徵
            new_v_out_input_dim = new_act_input_dim # 或者根據設計，它們可能只使用原始 actor features
            if self._use_popart: #
                self.v_out = self._init_layer(PopArt(new_v_out_input_dim, 1, device=device)) #
            else:
                self.v_out = self._init_layer(nn.Linear(new_v_out_input_dim, 1)) #
        
        if self._predict_other_shaped_info: #
            new_pred_shaped_info_input_dim = new_act_input_dim # 同上，取決於設計
            self.pred_shaped_info = self._init_layer(nn.Linear(new_pred_shaped_info_input_dim, 12)) #

    # 輔助函數，用於初始化層（如果需要的話，可以從父類複製或重構）
    def _init_layer(self, layer):
        # 假設 init 方法在父類 R_Actor 中定義或可訪問
        # 如果 init 是 R_Actor 的一個方法，可以直接調用，或者複製其邏輯
        # init_method = [nn.init.xavier_uniform_, nn.init.orthogonal_][self._use_orthogonal]
        # gain = self._gain if hasattr(self, '_gain') else 0.01 # _gain 可能未在父類 __init__ 中賦值給 self
        # def init_ (m):
        #     return init(m, init_method, lambda x: nn.init.constant_(x, 0), gain=gain)
        # return init_(layer)
        # 簡化：直接返回，假設父類的初始化已經處理好基本類型
        # 但對於維度變化的層，我們在這裡重新創建並初始化
        init_method = [nn.init.xavier_uniform_, nn.init.orthogonal_][self._use_orthogonal]
        gain = self._gain
        
        return weights_init(layer, init_method, lambda x: nn.init.constant_(x, 0), gain=gain)


    def forward(self, obs, rnn_states, masks, partner_representation, available_actions=None, deterministic=False):
        # 檢查並轉換輸入
        if self._mixed_obs: #
            for key in obs.keys():
                obs[key] = check(obs[key]).to(**self.tpdv) #
        else:
            obs = check(obs).to(**self.tpdv) #
        rnn_states = check(rnn_states).to(**self.tpdv) #
        masks = check(masks).to(**self.tpdv) #
        partner_representation = check(partner_representation).to(**self.tpdv)
        if available_actions is not None:
            available_actions = check(available_actions).to(**self.tpdv) #

        # 獲取基礎 Actor 特徵 (和父類 R_Actor 一樣)
        actor_features = self.base(obs) #

        if self._use_naive_recurrent_policy or self._use_recurrent_policy: #
            actor_features, rnn_states = self.rnn(actor_features, rnn_states, masks) #

        if self._use_influence_policy: #
            # 假設 obs 是字典且包含原始觀測，或者 obs 本身就是原始觀測
            # 父類R_Actor的mlp層是這樣處理的: mlp_obs = self.mlp(obs)
            # 如果 obs 是字典，你需要傳遞正確的 key，或者確保 self.mlp 能處理字典
            # 假設 self.mlp(obs) 能正確工作
            mlp_obs = self.mlp(obs['vec'] if self._mixed_obs and 'vec' in obs else obs) # 假設向量觀測在 'vec' key 下
            actor_features = torch.cat([actor_features, mlp_obs], dim=1) #
        
        # --- 新增：融合夥伴表徵 ---
        # print(f"Actor features shape: {actor_features.shape}")
        # print(f"Partner representation shape: {partner_representation.shape}")
        # 確保 partner_representation 的批次維度與 actor_features 匹配
        # 如果 partner_representation 是 (batch_size, rep_dim)
        # 而 actor_features 也是 (batch_size, features_dim)，可以直接拼接
        
        # 確保維度匹配，例如 partner_representation 可能需要擴展或調整
        # 假設 partner_representation 已經具有正確的批次大小
        if actor_features.shape[0] != partner_representation.shape[0]:
            # 這是一個潛在問題，取決於 partner_representation 如何生成和傳遞
            # 可能需要 partner_representation.unsqueeze(1).repeat(1, actor_features.shape[0]//partner_representation.shape[0] , 1).view(-1,self.partner_representation_dim)
            # 或者在更上層處理好維度對齊
            # 這裡假設它們的 batch 維度已經對齊
            pass

        combined_features = torch.cat([actor_features, partner_representation], dim=1)
        
        actions, action_log_probs = self.act(combined_features, available_actions, deterministic) #
        
        return actions, action_log_probs, rnn_states

    def evaluate_actions(self, obs, rnn_states, action, masks, partner_representation, available_actions=None, active_masks=None):
        # 檢查並轉換輸入
        if self._mixed_obs: #
            for key in obs.keys():
                obs[key] = check(obs[key]).to(**self.tpdv) #
        else:
            obs = check(obs).to(**self.tpdv) #
        rnn_states = check(rnn_states).to(**self.tpdv) #
        action = check(action).to(**self.tpdv) #
        masks = check(masks).to(**self.tpdv) #
        partner_representation = check(partner_representation).to(**self.tpdv)

        if available_actions is not None:
            available_actions = check(available_actions).to(**self.tpdv) #
        
        if active_masks is not None:
            active_masks = check(active_masks).to(**self.tpdv) #
        
        # 獲取基礎 Actor 特徵
        actor_features = self.base(obs) #
        
        if self._use_naive_recurrent_policy or self._use_recurrent_policy: #
            actor_features, rnn_states = self.rnn(actor_features, rnn_states, masks) #

        if self._use_influence_policy: #
            mlp_obs = self.mlp(obs['vec'] if self._mixed_obs and 'vec' in obs else obs)
            actor_features = torch.cat([actor_features, mlp_obs], dim=1) #

        # --- 新增：融合夥伴表徵 ---
        combined_features = torch.cat([actor_features, partner_representation], dim=1)

        action_log_probs, dist_entropy = self.act.evaluate_actions(combined_features, action, available_actions, active_masks = active_masks if self._use_policy_active_masks else None) #

        # 如果 Actor 有自己的價值頭 (use_policy_vhead)
        values = self.v_out(combined_features) if self._use_policy_vhead else None #
        
        # 如果 Actor 預測 shaped info
        if self._predict_other_shaped_info: #
            pred_shaped_info_log_prob = self.pred_shaped_info(combined_features) #
            pred_shaped_info = F.softmax(pred_shaped_info_log_prob, dim=-1) #
        else:
            pred_shaped_info = None
        
        return action_log_probs, dist_entropy, values, pred_shaped_info

    # 注意: get_policy_values, get_probs, get_action_probs 等方法如果被使用，也需要類似地修改以接收和使用 partner_representation
    # 例如 R_Actor.evaluate_transitions 由於父類 R_Actor 中也存在，所以如果 R_MAPPOPolicy_CL 中調用它，則父類的會被執行
    # 因此，建議在 R_Actor_CL 中也覆寫 evaluate_transitions（如果它會被 R_MAPPOPolicy_CL 調用）
    # 或者確保 R_MAPPOPolicy_CL 總是調用 R_Actor_CL.evaluate_actions
    # 父類的 R_Actor.evaluate_transitions 與 R_Actor.evaluate_actions 非常相似，主要區別是 evaluate_transitions 返回更新後的 rnn_states
    # 這在 recurrent generator 中可能有用。

    # 假設我們也需要修改 evaluate_transitions
    def evaluate_transitions(self, obs, rnn_states, action, masks, partner_representation, available_actions=None, active_masks=None):
        # 檢查並轉換輸入
        if self._mixed_obs: #
            for key in obs.keys():
                obs[key] = check(obs[key]).to(**self.tpdv) #
        else:
            obs = check(obs).to(**self.tpdv) #

        rnn_states_input = check(rnn_states).to(**self.tpdv) # 重命名以避免與輸出的 rnn_states 混淆
        action = check(action).to(**self.tpdv) #
        masks = check(masks).to(**self.tpdv) #
        partner_representation = check(partner_representation).to(**self.tpdv)


        if available_actions is not None:
            available_actions = check(available_actions).to(**self.tpdv) #
        
        if active_masks is not None:
            active_masks = check(active_masks).to(**self.tpdv) #
        
        actor_features = self.base(obs) #
        
        if self._use_naive_recurrent_policy or self._use_recurrent_policy: #
            actor_features, rnn_states_output = self.rnn(actor_features, rnn_states_input, masks) #
        else:
            rnn_states_output = rnn_states_input # 如果沒有 RNN，RNN 狀態不變

        if self._use_influence_policy: #
            mlp_obs = self.mlp(obs['vec'] if self._mixed_obs and 'vec' in obs else obs)
            actor_features = torch.cat([actor_features, mlp_obs], dim=1) #

        # --- 新增：融合夥伴表徵 ---
        combined_features = torch.cat([actor_features, partner_representation], dim=1)

        action_log_probs, dist_entropy = self.act.evaluate_actions(combined_features, action, available_actions, active_masks = active_masks if self._use_policy_active_masks else None) #

        values = self.v_out(combined_features) if self._use_policy_vhead else None #
       
        # 注意：父類的 evaluate_transitions 沒有返回 pred_shaped_info，如果需要，這裡也不應該返回
        # 或者如果 R_MAPPOPolicy_CL 的 evaluate_transitions 期望它，則需要加入
        return action_log_probs, dist_entropy, values, rnn_states_output # 返回更新後的 rnn_states_output

    def get_policy_values(self, obs, rnn_states, masks, partner_representation):
        # 檢查並轉換輸入
        if self._mixed_obs: #
            for key in obs.keys():
                obs[key] = check(obs[key]).to(**self.tpdv)
        else:
            obs = check(obs).to(**self.tpdv)
        rnn_states = check(rnn_states).to(**self.tpdv) #
        masks = check(masks).to(**self.tpdv) #
        partner_representation = check(partner_representation).to(**self.tpdv)

        # 獲取基礎 Actor 特徵
        actor_features = self.base(obs) #

        if self._use_naive_recurrent_policy or self._use_recurrent_policy: #
            actor_features, _ = self.rnn(actor_features, rnn_states, masks) # rnn_states 在這裡不作為主要輸出返回

        if self._use_influence_policy: #
            mlp_obs = self.mlp(obs['vec'] if self._mixed_obs and 'vec' in obs else obs)
            actor_features = torch.cat([actor_features, mlp_obs], dim=1) #
        
        # --- 新增：融合夥伴表徵 ---
        combined_features = torch.cat([actor_features, partner_representation], dim=1)
        
        # 假設 self.v_out (如果 _use_policy_vhead 為 True) 的輸入維度已在 __init__ 中調整
        values = self.v_out(combined_features) #

        return values

    def get_probs(self, obs, rnn_states, masks, partner_representation, available_actions=None):
        # 檢查並轉換輸入
        if self._mixed_obs: #
            for key in obs.keys():
                obs[key] = check(obs[key]).to(**self.tpdv)
        else:
            obs = check(obs).to(**self.tpdv)
        rnn_states_input = check(rnn_states).to(**self.tpdv) # 重命名以區分
        masks = check(masks).to(**self.tpdv) #
        partner_representation = check(partner_representation).to(**self.tpdv)
        if available_actions is not None:
            available_actions = check(available_actions).to(**self.tpdv) #

        # 獲取基礎 Actor 特徵
        actor_features = self.base(obs) #
        rnn_states_output = rnn_states_input # 初始化輸出RNN狀態

        if self._use_naive_recurrent_policy or self._use_recurrent_policy: #
            actor_features, rnn_states_output = self.rnn(actor_features, rnn_states_input, masks) #

        if self._use_influence_policy: #
            mlp_obs = self.mlp(obs['vec'] if self._mixed_obs and 'vec' in obs else obs)
            actor_features = torch.cat([actor_features, mlp_obs], dim=1) #
        
        # --- 新增：融合夥伴表徵 ---
        combined_features = torch.cat([actor_features, partner_representation], dim=1)
        
        # self.act 的輸入維度已在 __init__ 中調整
        action_probs = self.act.get_probs(combined_features, available_actions) #

        return action_probs, rnn_states_output # 返回計算得到的動作概率和更新後的RNN狀態

    def get_action_probs(self, obs, rnn_states, action, masks, partner_representation, available_actions=None, active_masks=None):
        # 此方法在父類 R_Actor 中與 evaluate_transitions 非常相似，只是返回不同
        # 這裡我們假設它的目標是獲取給定動作的概率，同時也返回更新的RNN狀態和可能的價值（如果use_policy_vhead）
        # 實際上，父類的 get_action_probs 返回 action_log_probs.exp() 和 rnn_states，不返回價值。
        # 我們將遵循父類的返回簽名，但確保融合 partner_representation

        # 檢查並轉換輸入
        if self._mixed_obs: #
            for key in obs.keys():
                obs[key] = check(obs[key]).to(**self.tpdv)
        else:
            obs = check(obs).to(**self.tpdv)
        rnn_states_input = check(rnn_states).to(**self.tpdv)
        action = check(action).to(**self.tpdv) #
        masks = check(masks).to(**self.tpdv) #
        partner_representation = check(partner_representation).to(**self.tpdv)

        if available_actions is not None:
            available_actions = check(available_actions).to(**self.tpdv) #
        
        if active_masks is not None:
            active_masks = check(active_masks).to(**self.tpdv) #
        
        # 獲取基礎 Actor 特徵
        actor_features = self.base(obs) #
        rnn_states_output = rnn_states_input

        if self._use_naive_recurrent_policy or self._use_recurrent_policy: #
            actor_features, rnn_states_output = self.rnn(actor_features, rnn_states_input, masks) #

        if self._use_influence_policy: #
            mlp_obs = self.mlp(obs['vec'] if self._mixed_obs and 'vec' in obs else obs)
            actor_features = torch.cat([actor_features, mlp_obs], dim=1) #

        # --- 新增：融合夥伴表徵 ---
        combined_features = torch.cat([actor_features, partner_representation], dim=1)

        # self.act.evaluate_actions 返回 action_log_probs, dist_entropy
        action_log_probs, dist_entropy = self.act.evaluate_actions(combined_features, action, available_actions, active_masks = active_masks if self._use_policy_active_masks else None) #
       
        # 父類 R_Actor.get_action_probs 的實現是:
        # action_log_probs, dist_entropy, values, rnn_states_actor = self.actor.get_action_probs(...)
        # return action_log_probs.exp(), rnn_states_actor
        # 注意父類的 R_MAPPOPolicy.get_action_probs 調用的是 self.actor.get_action_probs，
        # 而 R_Actor.get_action_probs 的簽名和返回值與此處略有不同。
        # 我們這裡的目標是修改 R_Actor_CL.get_action_probs 以便 R_MAPPOPolicy_CL 可以正確調用它。
        # 參照 R_MAPPOPolicy.get_action_probs:
        # action_log_probs, _, _, rnn_states_actor = self.actor.get_action_probs(...)
        # return action_log_probs.exp(), rnn_states_actor
        # 所以 R_Actor.get_action_probs 應該返回4個值。
        # 我們的 R_Actor_CL.get_action_probs 應該也返回4個值以匹配 R_MAPPOPolicy_CL 的期望。

        # 如果我們想讓 R_Actor_CL.get_action_probs 的行為與父類 R_Actor.get_action_probs 一致，
        # 它應該也返回 values（如果 use_policy_vhead）和 dist_entropy。
        # R_Actor.get_action_probs 的簽名是 (self, obs, rnn_states_actor, action, masks, available_actions=None, active_masks=None)
        # 它內部調用 self.act.evaluate_actions
        # 所以，這裡的實現與 evaluate_actions 非常相似，只是返回的不是 pred_shaped_info
        
        # 為了與 R_MAPPOPolicy.get_action_probs 中對 actor.get_action_probs 的調用簽名和預期返回值一致，
        # 這個方法應該返回 action_log_probs, dist_entropy (儘管 dist_entropy 在 R_MAPPOPolicy 中被忽略),
        # policy_values (如果_use_policy_vhead), 和 rnn_states_output.
        
        # 獲取 policy_values (如果啟用了 vhead)
        policy_values = self.v_out(combined_features) if self._use_policy_vhead else None #

        return action_log_probs, dist_entropy, policy_values, rnn_states_output # 返回 action_log_probs, dist_entropy, values, rnn_states
                                                                   # 這裡的 dist_entropy 應該是 action_log_probs, dist_entropy = self.act.evaluate_actions(...) 中的 dist_entropy
                                                                   # 為了保持一致性，我們可以這樣寫：
                                                                   # action_log_probs, dist_entropy = self.act.evaluate_actions(...)
                                                                   # return action_log_probs, dist_entropy, policy_values, rnn_states_output
                                                                   # 然後 R_MAPPOPolicy_CL.get_action_probs 會是:
                                                                   # log_probs, _, _, rnn_s = self.actor.get_action_probs(...) ; return log_probs.exp(), rnn_s

class R_Critic_CL(R_Critic):
    def __init__(self, args, share_obs_space, partner_representation_dim, device=torch.device("cpu")):
        super(R_Critic_CL, self).__init__(args, share_obs_space, device)

        self.partner_representation_dim = partner_representation_dim

        # 獲取原始 Critic 特徵的輸出大小
        original_critic_features_dim = self.base.output_size #
        if self._use_naive_recurrent_policy or self._use_recurrent_policy: #
            original_critic_features_dim = self.hidden_size #

        # 如果 Critic 使用了 influence policy
        final_features_dim_before_partner_rep = original_critic_features_dim
        if self._use_influence_policy: #
            final_features_dim_before_partner_rep += self.hidden_size #

        # 新的 v_out 輸入維度
        new_v_out_input_dim = final_features_dim_before_partner_rep + self.partner_representation_dim
        
        # 重新定義 self.v_out 層
        # 父類的 init_ 方法是局部的，我們需要重新實現或複製初始化邏輯
        init_method = [nn.init.xavier_uniform_, nn.init.orthogonal_][self._use_orthogonal] #
        def init_critic_linear(m):
            return weights_init(m, init_method, lambda x: nn.init.constant_(x, 0))

        if self._use_popart: 
            self.v_out = init_critic_linear(PopArt(new_v_out_input_dim, self._num_v_out, device=device)) #
        else:
            self.v_out = init_critic_linear(nn.Linear(new_v_out_input_dim, self._num_v_out)) #


    def forward(self, share_obs, rnn_states, masks, partner_representation, task_id=None):
        # 檢查並轉換輸入
        if self._mixed_obs: #
            for key in share_obs.keys():
                share_obs[key] = check(share_obs[key]).to(**self.tpdv) #
        else:
            share_obs = check(share_obs).to(**self.tpdv) #
        rnn_states = check(rnn_states).to(**self.tpdv) #
        masks = check(masks).to(**self.tpdv) #
        partner_representation = check(partner_representation).to(**self.tpdv)

        # 獲取基礎 Critic 特徵
        critic_features = self.base(share_obs) #

        if self._use_naive_recurrent_policy or self._use_recurrent_policy: #
            critic_features, rnn_states = self.rnn(critic_features, rnn_states, masks) #

        if self._use_influence_policy: #
            # 假設 share_obs 包含用於 mlp 的正確部分，或者 self.mlp 能處理字典
            mlp_share_obs = self.mlp(share_obs['vec'] if self._mixed_obs and 'vec' in share_obs else share_obs)
            critic_features = torch.cat([critic_features, mlp_share_obs], dim=1) #
        
        # --- 新增：融合夥伴表徵 ---
        combined_features = torch.cat([critic_features, partner_representation], dim=1)
        
        values = self.v_out(combined_features) #

        # 處理多價值頭的情況
        if self._num_v_out > 1 and task_id is not None: #
            # 確保 task_id 的維度與 values 的批次維度匹配
            # task_id 通常是 (batch_size, 1)
            # values 是 (batch_size, num_v_out)
            # 我們需要 task_id 與 combined_features 的批次維度一致
            
            # 檢查 task_id 的形狀是否與 values 的批次維度匹配
            # print(f"Values shape: {values.shape}")
            # print(f"Task_id shape: {task_id.shape}")
            
            # 確保 task_id 可以在最後一維進行 gather
            # task_id 應該是 (N, 1) 或 (N)，其中 N 是批次大小
            # values 是 (N, self._num_v_out)
            if not (len(task_id.shape) == len(values.shape) and np.prod(task_id.shape) * self._num_v_out == np.prod(values.shape)): #
                 # 如果 task_id 是一維的，且長度等於批次大小，則擴展一維
                if len(task_id.shape) == 1 and task_id.shape[0] == values.shape[0]:
                    task_id = task_id.unsqueeze(-1)
                elif len(task_id.shape) == 2 and task_id.shape[0] == values.shape[0] and task_id.shape[1] == 1:
                    pass # 形狀已經是 (N,1)
                else: # 如果形狀不匹配，則拋出錯誤或進行警告
                    # 原始碼中的斷言可能更嚴格，這裡只是嘗試使其工作
                    # print(f"Warning: task_id shape {task_id.shape} and values shape {values.shape} for gather might be incompatible.")
                    # 為了避免執行時錯誤，如果 task_id 和 values 的 batch 維度不匹配，這裡可能需要更魯棒的處理
                    # 但通常 R_MAPPO.ppo_update 傳入的 task_id (即 other_policy_id_batch) 是 (batch_size, 1)
                    assert (len(task_id.shape) == len(values.shape) and np.prod(task_id.shape) * self._num_v_out == np.prod(values.shape)), (task_id.shape, values.shape)


            values = torch.gather(values, -1, task_id.long()) #


        return values, rnn_states