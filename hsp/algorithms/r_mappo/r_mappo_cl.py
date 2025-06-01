import numpy as np
import time
import math

from collections import defaultdict

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

from hsp.utils.util import get_gard_norm, huber_loss, mse_loss
from hsp.utils.valuenorm import ValueNorm
from hsp.algorithms.utils.util import check
from .algorithm.rMAPPOPolicy_cl import R_MAPPOPolicy

class R_MAPPO():
    def __init__(self,
                 args,
                 policy: R_MAPPOPolicy,
                 device=torch.device("cpu")):

        self.device = device
        self.tpdv = dict(dtype=torch.float32, device=device)
        self.policy = policy

        self.clip_param = args.clip_param
        self.ppo_epoch = args.ppo_epoch
        self.num_mini_batch = args.num_mini_batch
        self.data_chunk_length = args.data_chunk_length
        self.policy_value_loss_coef = args.policy_value_loss_coef
        self.value_loss_coef = args.value_loss_coef
        self.entropy_coef = args.entropy_coef
        self.shaped_info_coef = getattr(args, "shaped_info_coef", 0.5)
        self.max_grad_norm = args.max_grad_norm
        # ====================  修改開始  ====================
        self._use_contrastive_loss = getattr(args, "use_contrastive_loss", False)
        if self._use_contrastive_loss:
            self.contrastive_loss_coef = getattr(args, "contrastive_loss_coef", 0.1)
            self.contrastive_temperature = getattr(args, "contrastive_temperature", 0.1)
            # 根據您的選擇，如果採用 Memory Bank 方案，可以在這裡初始化 Memory Bank 相關變數
            # 例如:
            # self.memory_bank_size = getattr(args, "memory_bank_size", 4096)
            # embedding_dim = getattr(args, "projection_head_hidden_dim", 128) # 假設 projection_head_hidden_dim 就是嵌入維度
            # self.policy.actor.register_buffer("contrastive_memory_bank", torch.randn(self.memory_bank_size, embedding_dim))
            # self.policy.actor.register_buffer("contrastive_id_bank", torch.zeros(self.memory_bank_size, 1, dtype=torch.long))
            # self.policy.actor.register_buffer("memory_ptr", torch.zeros(1, dtype=torch.long))
        # ====================  修改結束  ====================
        self.huber_delta = args.huber_delta
        self.share_policy = args.share_policy

        self._use_recurrent_policy = args.use_recurrent_policy
        self._use_naive_recurrent = args.use_naive_recurrent_policy
        self._use_max_grad_norm = args.use_max_grad_norm
        self._use_clipped_value_loss = args.use_clipped_value_loss
        self._use_huber_loss = args.use_huber_loss
        self._use_popart = args.use_popart
        self._use_valuenorm = args.use_valuenorm
        self._use_value_active_masks = args.use_value_active_masks
        self._use_policy_active_masks = args.use_policy_active_masks
        self._use_policy_vhead = args.use_policy_vhead
        self._predict_other_shaped_info = (args.env_name == "Overcooked" and getattr(args, "predict_other_shaped_info", False))
        self._policy_group_normalization = (args.env_name == "Overcooked" and getattr(args, "policy_group_normalization", False))
        self._use_task_v_out = getattr(args, "use_task_v_out", False)
        
        assert (self._use_popart and self._use_valuenorm) == False, ("self._use_popart and self._use_valuenorm can not be set True simultaneously")
        
        if self._use_popart:
            self.value_normalizer = self.policy.critic.v_out
            if self._use_policy_vhead:
                self.policy_value_normalizer = self.policy.actor.v_out
        elif self._use_valuenorm:
            self.value_normalizer = ValueNorm(1, device = self.device)
            if self._use_policy_vhead:
                self.policy_value_normalizer = ValueNorm(1, device = self.device)
        else:
            self.value_normalizer = None
            if self._use_policy_vhead:
                self.policy_value_normalizer = None

    def cal_value_loss(self, value_normalizer, values, value_preds_batch, return_batch, active_masks_batch):
        value_pred_clipped = value_preds_batch + (values - value_preds_batch).clamp(-self.clip_param, self.clip_param)
        
        if self._use_popart or self._use_valuenorm:
            value_normalizer.update(return_batch)
            error_clipped = value_normalizer.normalize(return_batch) - value_pred_clipped
            error_original = value_normalizer.normalize(return_batch) - values
        else:
            error_clipped = return_batch - value_pred_clipped
            error_original = return_batch - values

        if self._use_huber_loss:
            value_loss_clipped = huber_loss(error_clipped, self.huber_delta)
            value_loss_original = huber_loss(error_original, self.huber_delta)
        else:
            value_loss_clipped = mse_loss(error_clipped)
            value_loss_original = mse_loss(error_original)

        if self._use_clipped_value_loss:
            value_loss = torch.max(value_loss_original, value_loss_clipped)
        else:
            value_loss = value_loss_original

        if self._use_value_active_masks:
            value_loss = (value_loss * active_masks_batch).sum() / active_masks_batch.sum()
        else:
            value_loss = value_loss.mean()

        return value_loss

    # ====================  修改開始：新增對比損失計算函式  ====================
    def cal_contrastive_loss(self, projections, partner_ids, active_masks_batch):
        """
        計算 NT-Xent 對比損失 (In-Batch 版本)
        projections: (N, embedding_dim) - 來自 actor 的 L2-normalized 嵌入向量
        partner_ids: (N, 1) - 夥伴策略的 ID
        active_masks_batch: (N, 1) - 用於過濾掉 padding 的數據
        """
        # 確保只使用有效的 (非 padding) 樣本
        # projections 和 partner_ids 已經是 mini-batch 的一部分，長度為 N
        # active_masks_batch 用來標識哪些是真實樣本，哪些是 padding（在 recurrent 訓練中可能出現）
        # 我們只對 active_masks_batch 為 True (或 1) 的樣本計算損失

        # 先將 active_masks_batch 展平為 1D 張量，並找到有效的索引
        valid_indices = active_masks_batch.squeeze().bool()
        if not valid_indices.any(): # 如果沒有任何有效樣本
            return torch.tensor(0.0, device=self.device)

        # 篩選出有效的 projections 和 partner_ids
        valid_projections = projections[valid_indices]
        valid_partner_ids = partner_ids[valid_indices]

        if valid_projections.shape[0] < 2: # 如果有效樣本數小於2，無法形成任何對比
            return torch.tensor(0.0, device=self.device)

        # 計算餘弦相似度矩陣 (只在有效樣本之間)
        # valid_projections 已經是 L2-normalized
        similarity_matrix = torch.matmul(valid_projections, valid_projections.T)
        
        # 創建標籤，指示哪些是正樣本對
        labels = (valid_partner_ids.T == valid_partner_ids).float()
        
        # 自己與自己的相似度不是正樣本對，也不是負樣本對，需要從計算中排除
        # labels 中自己對自己的位置已經是 1，但我們不把它當作「正樣本對」來拉近
        # 在 NT-Xent 中，分母是所有其他樣本，分子是正樣本
        mask_self = torch.eye(labels.shape[0], dtype=torch.bool, device=self.device)
        
        # 分子 (Positive Pairs): 來自同一個夥伴的樣本 (不包括自己)
        # 我們希望 labels 中只有 (anchor, positive) 的位置是 1
        labels_no_self = labels.masked_fill(mask_self, 0) # 排除自己跟自己的配對
        
        # 分母 (All Pairs except self): 所有其他的樣本
        logits = similarity_matrix / self.contrastive_temperature
        # 從 logits 中減去最大值以提高數值穩定性 (沿著每個 anchor 的比較維度)
        logits = logits - torch.max(logits, dim=1, keepdim=True)[0].detach()

        # 計算 log_prob
        # log_prob_{i,j} = logits_{i,j} - log(sum_{k!=i}(exp(logits_{i,k})))
        exp_logits = torch.exp(logits)
        # 排除自身對自身的 exp_logits，避免其計入分母的 sum
        log_prob_denominator = torch.log((exp_logits.masked_fill(mask_self, 0)).sum(1, keepdim=True) + 1e-9) # 加上 epsilon 避免 log(0)
        log_prob = logits - log_prob_denominator
        
        # NT-Xent 損失：只針對正樣本對計算 -log_prob，然後取平均
        # labels_no_self 標記了所有的正樣本對
        # mean_log_prob_pos = (labels_no_self * log_prob).sum() / (labels_no_self.sum() + 1e-9) # 全局平均
        
        # 每個 anchor 的正樣本損失
        # (labels_no_self * log_prob).sum(1) 會得到每個 anchor 所有正樣本的 log_prob 之和
        # labels_no_self.sum(1) 是每個 anchor 的正樣本數量
        # 我們只對那些確實有正樣本的 anchor 計算損失
        
        num_positive_pairs_per_anchor = labels_no_self.sum(1)
        has_positive_pairs = num_positive_pairs_per_anchor > 0
        
        if not has_positive_pairs.any(): # 如果這個 mini-batch 中沒有任何 anchor 找到了正樣本
            return torch.tensor(0.0, device=self.device)

        # 計算每個有正樣本的 anchor 的平均 log_prob
        mean_log_prob_pos_per_anchor = (labels_no_self * log_prob).sum(1)[has_positive_pairs] / num_positive_pairs_per_anchor[has_positive_pairs]
        
        loss = -mean_log_prob_pos_per_anchor.mean() # 對所有有效的 anchor 的損失取平均
        
        return loss
    # ====================  修改結束  ====================

    def cal_shaped_info_loss(self, shaped_info_batch, pred_shaped_info):
        loss = - (shaped_info_batch * pred_shaped_info.log()).sum(dim=-1)
        return loss.mean()

    def ppo_update(self, sample, turn_on=True):
        if self.share_policy:
            share_obs_batch, obs_batch, rnn_states_batch, rnn_states_critic_batch, actions_batch, \
            value_preds_batch, return_batch, masks_batch, active_masks_batch, old_action_log_probs_batch, \
            adv_targ, available_actions_batch, shaped_info_batch, other_policy_id_batch = sample
        else:
            share_obs_batch, obs_batch, rnn_states_batch, rnn_states_critic_batch, actions_batch, \
            value_preds_batch, return_batch, masks_batch, active_masks_batch, old_action_log_probs_batch, \
            adv_targ, available_actions_batch = sample
            shaped_info_batch = other_policy_id_batch = None


        old_action_log_probs_batch = check(old_action_log_probs_batch).to(**self.tpdv)
        adv_targ = check(adv_targ).to(**self.tpdv)
        value_preds_batch = check(value_preds_batch).to(**self.tpdv)
        return_batch = check(return_batch).to(**self.tpdv)
        active_masks_batch = check(active_masks_batch).to(**self.tpdv)
        if self._predict_other_shaped_info and shaped_info_batch is not None:
            shaped_info_batch = check(shaped_info_batch).to(**self.tpdv)
        # if self._use_task_v_out and other_policy_id_batch is not None:
        #     other_policy_id_batch = check(other_policy_id_batch).to(**self.tpdv)

        # ==================== 修改開始 ====================
        # 無論 _use_task_v_out 是否為 True，只要 _use_contrastive_loss 為 True，
        # other_policy_id_batch 就需要被轉換成 tensor 並移到正確的 device。
        if other_policy_id_batch is not None:
            if self._use_task_v_out or self._use_contrastive_loss:
                # 如果 other_policy_id_batch 還不是 Tensor，或者不在正確的 device 上，
                # check().to() 會處理這些情況。
                # check() 函數通常能將 numpy 陣列轉換為 tensor。
                other_policy_id_batch = check(other_policy_id_batch).to(**self.tpdv)
        # ==================== 修改結束 ====================
        
        # Reshape to do in a single forward pass for all steps
        # ====================  修改開始：接收新的返回值  ====================
        values, action_log_probs, dist_entropy, policy_values, pred_shaped_info, projections = \
            self.policy.evaluate_actions(share_obs_batch,
                                         obs_batch, 
                                         rnn_states_batch, 
                                         rnn_states_critic_batch, 
                                         actions_batch, 
                                         masks_batch, 
                                         available_actions_batch,
                                         active_masks_batch,
                                         task_id=other_policy_id_batch if self._use_task_v_out else None) # [cite: 1]
        # ====================  修改結束  ====================

        # actor update
        ratio = torch.exp(action_log_probs - old_action_log_probs_batch)

        surr1 = ratio * adv_targ
        surr2 = torch.clamp(ratio, 1.0 - self.clip_param, 1.0 + self.clip_param) * adv_targ

        if self._use_policy_active_masks:
            policy_action_loss = (-torch.sum(torch.min(surr1, surr2), dim=-1, keepdim=True) * active_masks_batch).sum() / active_masks_batch.sum()
        else:
            policy_action_loss = -torch.sum(torch.min(surr1, surr2), dim=-1, keepdim=True).mean()

        if self._use_policy_vhead:
            policy_value_loss = self.cal_value_loss(self.policy_value_normalizer, policy_values, value_preds_batch, return_batch, active_masks_batch)       
            policy_loss = policy_action_loss + policy_value_loss * self.policy_value_loss_coef
        else:
            policy_loss = policy_action_loss

        self.policy.actor_optimizer.zero_grad()

        # ====================  修改開始：加入對比損失到總損失  ====================
        contrastive_loss = torch.tensor(0., device=self.device) # 初始化
        if turn_on: # [cite: 1]
            loss = policy_loss - dist_entropy * self.entropy_coef # [cite: 1]
            
            if self._predict_other_shaped_info and shaped_info_batch is not None: # [cite: 1]
                shaped_info_loss = self.cal_shaped_info_loss(shaped_info_batch, pred_shaped_info) # [cite: 1]
                shaped_info_error = abs(shaped_info_batch - pred_shaped_info) # [cite: 1]
                shaped_info_error = shaped_info_error.mean(dim=list(range(len(shaped_info_error.shape)-1))).cpu().detach() # [cite: 1]
                avg_pred_shaped_info = pred_shaped_info.mean(dim=list(range(len(pred_shaped_info.shape)-1))).cpu().detach() # [cite: 1]
                loss += shaped_info_loss * self.shaped_info_coef # [cite: 1]
            else: # [cite: 1]
                shaped_info_loss = torch.tensor(0.) # [cite: 1]
                avg_pred_shaped_info = shaped_info_error = torch.tensor([0.]) # [cite: 1]

            # 計算並加入對比損失
            if self._use_contrastive_loss and projections is not None:
                # 確保 other_policy_id_batch 也被傳遞和檢查了
                if other_policy_id_batch is None:
                    print("Warning: other_policy_id_batch is None, skipping contrastive loss.")
                else:
                    # 注意：cal_contrastive_loss 內部會處理 active_masks_batch
                    contrastive_loss = self.cal_contrastive_loss(projections, other_policy_id_batch, active_masks_batch)
                    loss += contrastive_loss * self.contrastive_loss_coef
            
            loss.backward() # [cite: 1]
        else: # [cite: 1] # turn_on is False
            shaped_info_loss = torch.tensor(0.) # [cite: 1]
            # contrastive_loss 已經在上面初始化為0
            avg_pred_shaped_info = shaped_info_error = torch.tensor([0.]) # [cite: 1]
        # ====================  修改結束  ====================

        if self._use_max_grad_norm:
            actor_grad_norm = nn.utils.clip_grad_norm_(self.policy.actor.parameters(), self.max_grad_norm)
        else:
            actor_grad_norm = get_gard_norm(self.policy.actor.parameters())

        self.policy.actor_optimizer.step()

        # critic update
        value_loss = self.cal_value_loss(self.value_normalizer, values, value_preds_batch, return_batch, active_masks_batch)

        self.policy.critic_optimizer.zero_grad()

        (value_loss * self.value_loss_coef).backward()

        if self._use_max_grad_norm:
            critic_grad_norm = nn.utils.clip_grad_norm_(self.policy.critic.parameters(), self.max_grad_norm)
        else:
            critic_grad_norm = get_gard_norm(self.policy.critic.parameters())

        self.policy.critic_optimizer.step()

        # ====================  修改開始：返回新的損失項  ====================
        return value_loss, critic_grad_norm, policy_loss, shaped_info_loss, dist_entropy, actor_grad_norm, ratio, shaped_info_error, avg_pred_shaped_info, contrastive_loss
        # ====================  修改結束  ====================

    def update_actor(self):
        if self._use_max_grad_norm:
            actor_grad_norm = nn.utils.clip_grad_norm_(self.policy.actor.parameters(), self.max_grad_norm)
        else:
            actor_grad_norm = get_gard_norm(self.policy.actor.parameters())

        self.policy.actor_optimizer.step()

    def compute_advantages(self, buffer):
        if self._use_popart or self._use_valuenorm:
            advantages = buffer.returns[:-1] - self.value_normalizer.denormalize(buffer.value_preds[:-1])
        else:
            advantages = buffer.returns[:-1] - buffer.value_preds[:-1]
        return advantages

    def train(self, buffer, turn_on=True):
        if self._use_popart or self._use_valuenorm:
            advantages = buffer.returns[:-1] - self.value_normalizer.denormalize(buffer.value_preds[:-1])
        else:
            advantages = buffer.returns[:-1] - buffer.value_preds[:-1]
        advantages_copy = advantages.copy()
        advantages_copy[buffer.active_masks[:-1] == 0.0] = np.nan
        if self._policy_group_normalization:
            other_policy_type = buffer.other_policy_type[:-1]
            for policy_type in range(5):
                mask = (other_policy_type == policy_type).astype(np.int32)
                if mask.sum() == 0:
                    continue
                mean_advantages = np.nanmean(advantages_copy[mask])
                std_advantages = np.nanmean(advantages_copy[mask])
                advantages[mask] = (advantages[mask] - mean_advantages) / (std_advantages + 1e-5)
                # print(f"policy_type={policy_type}, mean_adv={mean_advantages}, std_adv={std_advantages}, mask={mask.sum()}")
        else:
            mean_advantages = np.nanmean(advantages_copy)
            std_advantages = np.nanstd(advantages_copy)
            advantages = (advantages - mean_advantages) / (std_advantages + 1e-5)


        train_info = defaultdict(float)

        train_info['value_loss'] = 0
        train_info['policy_loss'] = 0
        train_info['dist_entropy'] = 0
        train_info['actor_grad_norm'] = 0
        train_info['critic_grad_norm'] = 0
        train_info['ratio'] = 0
        # ====================  修改開始：為新損失項初始化  ====================
        if self._use_contrastive_loss:
            train_info['contrastive_loss'] = 0
        # ====================  修改結束  ====================

        for _ in range(self.ppo_epoch):
            if self._use_recurrent_policy:
                data_generator = buffer.recurrent_generator(advantages, self.num_mini_batch, self.data_chunk_length)
            elif self._use_naive_recurrent:
                data_generator = buffer.naive_recurrent_generator(advantages, self.num_mini_batch)
            else:
                data_generator = buffer.feed_forward_generator(advantages, self.num_mini_batch)

            for sample in data_generator:

                # ====================  修改開始：接收新的損失項  ====================
                value_loss, critic_grad_norm, policy_loss, shaped_info_loss, dist_entropy, actor_grad_norm, ratio, shaped_info_error, avg_pred_shaped_info, contrastive_loss \
                    = self.ppo_update(sample, turn_on)
                # ====================  修改結束  ====================

                train_info['value_loss'] += value_loss.item()
                train_info['policy_loss'] += policy_loss.item()
                train_info['dist_entropy'] += dist_entropy.item()
                train_info['shaped_info_loss'] += shaped_info_loss.item()
                
                # ====================  修改開始：記錄新的損失項  ====================
                if self._use_contrastive_loss:
                    train_info['contrastive_loss'] += contrastive_loss.item()
                # ====================  修改結束  ====================

                for c in range(len(shaped_info_error)):
                    train_info[f"shaped_info_error_class{c}"] += shaped_info_error[c]
                    train_info[f"pred_shaped_info_class{c}"] += avg_pred_shaped_info[c]
                
                if int(torch.__version__[2]) < 5:
                    train_info['actor_grad_norm'] += actor_grad_norm
                    train_info['critic_grad_norm'] += critic_grad_norm
                else:
                    train_info['actor_grad_norm'] += actor_grad_norm.item()
                    train_info['critic_grad_norm'] += critic_grad_norm.item()

                train_info['ratio'] += ratio.mean().item()

        num_updates = self.ppo_epoch * self.num_mini_batch

        for k in train_info.keys():
            train_info[k] /= num_updates
 
        return train_info

    def prep_training(self):
        self.policy.actor.train()
        self.policy.critic.train()

    def prep_rollout(self):
        self.policy.actor.eval()
        self.policy.critic.eval()
    
    def to(self, device):
        self.policy.to(device)
