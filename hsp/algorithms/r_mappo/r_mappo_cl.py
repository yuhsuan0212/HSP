import numpy as np
from collections import defaultdict



import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

from hsp.utils.util import get_gard_norm, huber_loss, mse_loss
from hsp.utils.valuenorm import ValueNorm
from hsp.algorithms.utils.util import check
from hsp.algorithms.r_mappo.r_mappo import R_MAPPO
from .algorithm.rMAPPOPolicy import R_MAPPOPolicy
from .algorithm.rMAPPOPolicy_cl import R_MAPPOPolicy_CL

class R_MAPPO_CL(R_MAPPO):
    def __init__(self, args, policy, device=torch.device("cpu")):
        # policy 參數應該是 R_MAPPOPolicy_CL 的實例
        super(R_MAPPO_CL, self).__init__(args, policy, device)

        # 從 args 中獲取 CL 相關的超參數
        self.cl_loss_coef = args.cl_loss_coef # 需要在 config.py 中定義
        self.cl_temperature = args.cl_temperature # 需要在 config.py 中定義
        
        # 注意：父類 R_MAPPO 的 __init__ 已經初始化了 self.policy，
        # 並且這個 self.policy 就是傳入的 R_MAPPOPolicy_CL 實例。
        # self.policy.cl_optimizer 應該在 R_MAPPOPolicy_CL 中定義好了。

    def ppo_update(self, sample, turn_on=True):
        # 從 sample 中解包數據
        # 這裡的 sample 應該由修改後的 SharedReplayBuffer 的 generator 提供，
        # 它需要包含用於 CL 的額外數據，例如：
        # - partner_oa_history_anchor, partner_rnn_states_anchor, masks_anchor (錨點夥伴軌跡)
        # - partner_oa_history_positive, partner_rnn_states_positive, masks_positive (正樣本夥伴軌跡)
        # - partner_oa_history_negative, partner_rnn_states_negative, masks_negative (負樣本夥伴軌跡，可能有多個)
        # 為了簡化，我們這裡假設 sample 已經包含了這些，並且形狀是正確的。
        # 實際的數據準備會比較複雜。

        # 為了演示，我們假設 sample 的解包如下：
        if self.share_policy: #
            share_obs_batch, obs_batch, rnn_states_batch, rnn_states_critic_batch, actions_batch, \
            value_preds_batch, return_batch, masks_batch, active_masks_batch, old_action_log_probs_batch, \
            adv_targ, available_actions_batch, shaped_info_batch, other_policy_id_batch, \
            partner_oa_history_anchor, partner_rnn_states_anchor, masks_anchor, \
            partner_oa_history_positive, partner_rnn_states_positive, masks_positive, \
            partner_oa_history_negative, partner_rnn_states_negative, masks_negative = sample
        else:
            # 分離策略時的 sample 結構，也需要包含 CL 數據
            share_obs_batch, obs_batch, rnn_states_batch, rnn_states_critic_batch, actions_batch, \
            value_preds_batch, return_batch, masks_batch, active_masks_batch, old_action_log_probs_batch, \
            adv_targ, available_actions_batch, \
            partner_oa_history_anchor, partner_rnn_states_anchor, masks_anchor, \
            partner_oa_history_positive, partner_rnn_states_positive, masks_positive, \
            partner_oa_history_negative, partner_rnn_states_negative, masks_negative = sample
            shaped_info_batch = other_policy_id_batch = None #


        # --- 1. 計算標準的 PPO Actor 和 Critic 損失 ---
        # 將 CL 相關數據從常規 PPO 更新所需的數據中分離出來
        # 這裡需要準備好傳遞給 R_MAPPOPolicy_CL.evaluate_actions 的夥伴表徵相關數據
        # 這一步是最複雜的，因為原始的 sample 格式並沒有直接包含夥伴軌跡的歷史，
        # 而是需要從 buffer 中針對性地提取或在 buffer 生成樣本時就準備好。
        # 為了簡化，我們假設 ppo_update 在調用時，R_MAPPOPolicy_CL 已經有辦法
        # 獲取當前批次中每個樣本對應的 partner_oa_history, partner_rnn_states_encoder, masks_partner_encoder
        # 這可能意味著 R_MAPPOPolicy_CL.evaluate_actions 的參數需要調整，
        # 或者 R_MAPPO_CL.ppo_update 需要先從 sample 中提取這些數據，
        # 然後傳遞給 R_MAPPOPolicy_CL.evaluate_actions。

        # 假設 R_MAPPOPolicy_CL.evaluate_actions 需要以下額外參數：
        # partner_oa_history_for_actor_critic, 
        # partner_rnn_states_for_actor_critic, 
        # masks_for_actor_critic
        # 這些是與 obs_batch 等主數據對齊的、用於生成 actor/critic 輸入的夥伴表徵的歷史數據。
        # 注意：這與用於CL損失的 partner_oa_history_anchor/positive/negative 可能不同或有重疊。

        # 為了簡化演示，我們假設用於 Actor/Critic 的夥伴表徵數據與錨點的CL數據相同
        # 這在實際中可能需要更精細的處理
        partner_oa_history_for_ac = partner_oa_history_anchor
        partner_rnn_states_for_ac = partner_rnn_states_anchor
        masks_for_ac = masks_anchor
        
        # 轉換數據到 Torch Tensor 並移到 device
        old_action_log_probs_batch = check(old_action_log_probs_batch).to(**self.tpdv) #
        adv_targ = check(adv_targ).to(**self.tpdv) #
        value_preds_batch = check(value_preds_batch).to(**self.tpdv) #
        return_batch = check(return_batch).to(**self.tpdv) #
        active_masks_batch = check(active_masks_batch).to(**self.tpdv) #
        if self._predict_other_shaped_info and shaped_info_batch is not None: #
            shaped_info_batch = check(shaped_info_batch).to(**self.tpdv) #
        if self._use_task_v_out and other_policy_id_batch is not None: #
            other_policy_id_batch = check(other_policy_id_batch).to(**self.tpdv) #

        # 調用 R_MAPPOPolicy_CL 的 evaluate_actions，它現在需要夥伴表徵的輸入數據
        values, action_log_probs, dist_entropy, policy_values, pred_shaped_info = self.policy.evaluate_actions(
            share_obs_batch,
            obs_batch, 
            rnn_states_batch, 
            rnn_states_critic_batch, 
            actions_batch, 
            masks_batch, 
            partner_oa_history_for_ac, # 新增
            partner_rnn_states_for_ac, # 新增
            masks_for_ac,              # 新增
            available_actions_batch,
            active_masks_batch,
            task_id=other_policy_id_batch if self._use_task_v_out else None #
        )

        # Actor update (PPO loss) - 與父類 R_MAPPO 相同
        ratio = torch.exp(action_log_probs - old_action_log_probs_batch) #
        surr1 = ratio * adv_targ #
        surr2 = torch.clamp(ratio, 1.0 - self.clip_param, 1.0 + self.clip_param) * adv_targ #

        if self._use_policy_active_masks: #
            policy_action_loss = (-torch.sum(torch.min(surr1, surr2), dim=-1, keepdim=True) * active_masks_batch).sum() / active_masks_batch.sum() #
        else:
            policy_action_loss = -torch.sum(torch.min(surr1, surr2), dim=-1, keepdim=True).mean() #

        if self._use_policy_vhead: #
            # policy_values 是從 R_Actor_CL 的價值頭輸出的
            policy_value_loss = self.cal_value_loss(self.policy_value_normalizer, policy_values, value_preds_batch, return_batch, active_masks_batch) #       
            actor_ppo_loss = policy_action_loss + policy_value_loss * self.policy_value_loss_coef #
        else:
            actor_ppo_loss = policy_action_loss #

        actor_entropy_loss = dist_entropy * self.entropy_coef #
        
        actor_total_loss = actor_ppo_loss - actor_entropy_loss

        if self._predict_other_shaped_info and shaped_info_batch is not None: #
            shaped_info_loss = self.cal_shaped_info_loss(shaped_info_batch, pred_shaped_info) #
            actor_total_loss += shaped_info_loss * self.shaped_info_coef #
        else:
            shaped_info_loss = torch.tensor(0.) #
        
        # Critic update (PPO loss) - 與父類 R_MAPPO 相同
        critic_loss = self.cal_value_loss(self.value_normalizer, values, value_preds_batch, return_batch, active_masks_batch) #
        critic_total_loss = critic_loss * self.value_loss_coef #


        # --- 2. 計算對比學習損失 (CL Loss) ---
        cl_total_loss = torch.tensor(0.0, device=self.device)
        if turn_on and self.cl_loss_coef > 0: # 只有在 turn_on 且係數大於0時才計算
            # a. 獲取錨點、正樣本、負樣本的對比嵌入
            #   注意：這裡的 masks 應該是針對夥伴編碼器 RNN 的
            #   partner_oa_history_*, partner_rnn_states_*, masks_* 都需要是 Torch Tensor
            
            anchor_embeddings = self.policy.get_contrastive_embeddings(
                partner_oa_history_anchor, partner_rnn_states_anchor, masks_anchor
            )
            positive_embeddings = self.policy.get_contrastive_embeddings(
                partner_oa_history_positive, partner_rnn_states_positive, masks_positive
            )
            # 假設 negative_embeddings 是一個列表或一個拼接的張量
            # (num_neg_samples_per_anchor, batch_size, projection_dim)
            # 或者 (batch_size, num_neg_samples, projection_dim)
            # 這裡需要根據 SharedReplayBuffer 如何提供負樣本來調整
            # 為簡單起見，假設 negative_embeddings 已經是 (batch_size, num_neg_samples, projection_dim)
            
            # 假設 partner_oa_history_negative 是一個 (batch_size, num_neg_samples, seq_len, dim) 的張量
            # 或者是一個列表，每個元素是 (batch_size, seq_len, dim)
            # 我們需要遍歷或批處理負樣本
            
            negative_embeddings_list = []
            if isinstance(partner_oa_history_negative, list): # 如果負樣本軌跡是列表
                for i in range(len(partner_oa_history_negative)):
                    neg_emb = self.policy.get_contrastive_embeddings(
                        partner_oa_history_negative[i], 
                        partner_rnn_states_negative[i] if partner_rnn_states_negative is not None else None, # RNN 狀態也可能是列表
                        masks_negative[i]
                    )
                    negative_embeddings_list.append(neg_emb.unsqueeze(1)) # (batch_size, 1, projection_dim)
            else: # 如果負樣本軌跡是一個批次 (例如 (batch_size * num_neg_samples, seq_len, dim))
                  # 這需要 SharedReplayBuffer generator 做很多工作
                  # 一個簡化的方式是，假設我們每個 anchor 只有一個 negative sample，且已對齊
                  # 或者負樣本軌跡是 (batch_size, num_neg_samples, seq_len, dim)
                  # 這裡的實現細節取決於數據如何從buffer中獲取和組織
                  # 為了範例，我們假設 partner_oa_history_negative 是 (batch_size, seq_len, dim) 對應一個負樣本
                  # 且 buffer 的 generator 已經為每個 anchor 提供了一組負樣本的數據
                  # 最簡單的情況：每個 anchor 對應一個 positive 和 K 個 negative
                  # negative_embeddings 的形狀應該是 (batch_size, K, projection_dim)
                pass # 這裡需要根據您的負採樣策略填充 negative_embeddings_list 或直接得到 negative_embeddings

            # 這裡是一個簡化的 InfoNCE 實現，假設 positive_embeddings 是 (batch, dim)
            # negative_embeddings 是 (batch, num_negatives, dim)
            # anchor_embeddings 是 (batch, dim)

            # 讓我們假設 buffer 的 generator 已經為我們準備好了：
            # anchor_embeddings (B, D)
            # positive_embeddings (B, D)
            # negative_embeddings (B, K, D) K是負樣本數量
            # -----------------------------------------------
            # 這一步是核心的CL數據準備，非常依賴 SharedReplayBuffer 的修改
            # 暫時我們跳過這部分數據準備的細節，假設已經得到了正確形狀的嵌入
            # 並且 negative_embeddings 已經是一個 (batch_size, num_neg_samples, projection_dim) 的張量
            # -----------------------------------------------

            # 假設我們現在有了:
            # anchor_embed: (B, embed_dim)
            # positive_embed: (B, embed_dim)
            # negative_embeds: (B, K, embed_dim) K 是負樣本數量

            # 計算 InfoNCE loss
            # l_pos = torch.einsum('nc,nc->n', [anchor_embed, positive_embed]).unsqueeze(-1) # (B, 1)
            # l_neg = torch.einsum('nc,nkc->nk', [anchor_embed, negative_embeds]) # (B, K)
            
            # logits = torch.cat([l_pos, l_neg], dim=1) # (B, 1+K)
            # logits /= self.cl_temperature
            # labels = torch.zeros(logits.shape[0], dtype=torch.long, device=self.device) # 正樣本在索引0
            # cl_loss_instance = F.cross_entropy(logits, labels)
            # cl_total_loss = cl_loss_instance

            # 為了運行，我們先假設 CL loss 為0，因為數據準備很複雜
            # 在實際實現中，您需要從 sample 中獲取 anchor/positive/negative 的夥伴軌跡數據，
            # 然後調用 self.policy.get_contrastive_embeddings 分別計算它們的嵌入，
            # 最後根據這些嵌入計算 InfoNCE loss。
            if anchor_embeddings is not None and positive_embeddings is not None and len(negative_embeddings_list) > 0:
                # 假設 negative_embeddings_list 包含 K 個 (B, 1, D) 的張量
                # 我們需要將它們堆疊成 (B, K, D)
                negative_embeddings_cat = torch.cat(negative_embeddings_list, dim=1) # (B, K, D)

                l_pos = torch.bmm(anchor_embeddings.unsqueeze(1), positive_embeddings.unsqueeze(2)).squeeze(-1) # (B,1)
                # anchor: (B, D) -> (B, 1, D)
                # negative: (B, K, D) -> (B, D, K)
                l_neg = torch.bmm(anchor_embeddings.unsqueeze(1), negative_embeddings_cat.transpose(1,2)) # (B, 1, K)
                l_neg = l_neg.squeeze(1) # (B, K)

                logits = torch.cat([l_pos, l_neg], dim=1) # (B, 1+K)
                logits /= self.cl_temperature
                labels = torch.zeros(logits.shape[0], dtype=torch.long, device=self.device)
                
                # 如果 active_masks_batch 適用於 CL loss (例如，某些樣本可能不參與CL)
                # F.cross_entropy 默認是 mean reduction
                # 如果要用 active_masks，可能需要 elementwise_loss = F.cross_entropy(logits, labels, reduction='none')
                # cl_total_loss = (elementwise_loss * active_masks_cl.squeeze(-1)).sum() / active_masks_cl.sum()
                # 這裡假設所有樣本都參與CL
                cl_total_loss = F.cross_entropy(logits, labels)


        # --- 3. 合併所有損失並進行優化 ---
        # Actor 參數更新
        self.policy.actor_optimizer.zero_grad() #
        if turn_on: #
            # 注意：如果 CL 模塊（夥伴編碼器、投影頭）的參數與 Actor 共享，
            # 那麼 actor_total_loss 應該包含 self.cl_loss_coef * cl_total_loss
            # 但我們之前假設 CL 模塊有獨立的優化器 self.policy.cl_optimizer
            actor_final_loss = actor_total_loss
            actor_final_loss.backward() #
        
        if self._use_max_grad_norm: #
            actor_grad_norm = nn.utils.clip_grad_norm_(self.policy.actor.parameters(), self.max_grad_norm) #
        else:
            actor_grad_norm = get_gard_norm(self.policy.actor.parameters()) #
        self.policy.actor_optimizer.step() #

        # Critic 參數更新
        self.policy.critic_optimizer.zero_grad() #
        critic_total_loss.backward() #
        if self._use_max_grad_norm: #
            critic_grad_norm = nn.utils.clip_grad_norm_(self.policy.critic.parameters(), self.max_grad_norm) #
        else:
            critic_grad_norm = get_gard_norm(self.policy.critic.parameters()) #
        self.policy.critic_optimizer.step() #

        # CL 相關網路參數更新 (如果它們是獨立的)
        if turn_on and self.cl_loss_coef > 0 and hasattr(self.policy, 'cl_optimizer'):
            self.policy.cl_optimizer.zero_grad()
            # CL loss 只應該更新 PartnerEncoder 和 ProjectionHead
            # 如果它們與 Actor/Critic 共享底層 (例如 base network)，則需要小心梯度流
            # 假設它們是完全獨立的，或者其共享部分不應被 CL loss 直接更新（或者其梯度已經通過 actor_final_loss 計算）
            # 最清晰的做法是，如果 PartnerEncoder/ProjectionHead 是獨立的，
            # 則 cl_total_loss 只通過它們反向傳播。
            (cl_total_loss * self.cl_loss_coef).backward()
            if self._use_max_grad_norm and hasattr(self.policy.partner_encoder, 'parameters'): # 假設梯度裁剪也適用於它們
                 nn.utils.clip_grad_norm_(self.policy.partner_encoder.parameters(), self.max_grad_norm)
                 nn.utils.clip_grad_norm_(self.policy.projection_head.parameters(), self.max_grad_norm)
            self.policy.cl_optimizer.step()


        # 返回訓練信息，與父類 R_MAPPO 保持一致，可以額外添加 cl_loss
        # 父類 R_MAPPO.ppo_update 返回:
        # value_loss, critic_grad_norm, policy_loss, shaped_info_loss, dist_entropy, actor_grad_norm, ratio, shaped_info_error, avg_pred_shaped_info
        #
        # shaped_info_error 和 avg_pred_shaped_info 是從 R_Actor.evaluate_actions 返回的 pred_shaped_info 計算的
        if self._predict_other_shaped_info and shaped_info_batch is not None and pred_shaped_info is not None: #
            shaped_info_error = abs(shaped_info_batch - pred_shaped_info) #
            shaped_info_error = shaped_info_error.mean(dim=list(range(len(shaped_info_error.shape)-1))).cpu().detach() #
            avg_pred_shaped_info = pred_shaped_info.mean(dim=list(range(len(pred_shaped_info.shape)-1))).cpu().detach() #
        else:
            avg_pred_shaped_info = shaped_info_error = torch.tensor([0.]) #
            
        # 我們需要返回 critic_loss (父類中的 value_loss), policy_loss (父類中的 actor_ppo_loss)
        # 和 dist_entropy (父類中的 actor_entropy_loss)
        return critic_loss, critic_grad_norm, actor_ppo_loss, shaped_info_loss, dist_entropy, actor_grad_norm, ratio, shaped_info_error, avg_pred_shaped_info, cl_total_loss


    def train(self, buffer, turn_on=True):
        # 與父類 R_MAPPO.train() 的結構基本一致，只是 ppo_update 返回的值多了 cl_total_loss
        # 父類 R_MAPPO.train()
        if self._use_popart or self._use_valuenorm: #
            advantages = buffer.returns[:-1] - self.value_normalizer.denormalize(buffer.value_preds[:-1]) #
        else:
            advantages = buffer.returns[:-1] - buffer.value_preds[:-1] #
        
        # Advantage normalization (與父類 R_MAPPO 相同)
        advantages_copy = advantages.copy() #
        advantages_copy[buffer.active_masks[:-1] == 0.0] = np.nan #
        if self._policy_group_normalization and hasattr(buffer, 'other_policy_type'): #
            other_policy_type = buffer.other_policy_type[:-1] #
            for policy_type_val in range(5): # 假設有5種policy type
                mask = (other_policy_type == policy_type_val).astype(np.int32) #
                if mask.sum() == 0: #
                    continue
                mean_advantages = np.nanmean(advantages_copy[mask]) #
                std_advantages = np.nanstd(advantages_copy[mask]) # 使用 nanstd 以避免影響
                advantages[mask] = (advantages[mask] - mean_advantages) / (std_advantages + 1e-5) #
        else:
            mean_advantages = np.nanmean(advantages_copy) #
            std_advantages = np.nanstd(advantages_copy) #
            advantages = (advantages - mean_advantages) / (std_advantages + 1e-5) #


        train_info = defaultdict(float) #
        # 初始化父類 R_MAPPO.train() 中記錄的指標
        train_info['value_loss'] = 0 #
        train_info['policy_loss'] = 0 #
        train_info['dist_entropy'] = 0 #
        train_info['actor_grad_norm'] = 0 #
        train_info['critic_grad_norm'] = 0 #
        train_info['ratio'] = 0 #
        train_info['shaped_info_loss'] = 0 # 添加在父類中存在的 shaped_info_loss 初始化
        if self._predict_other_shaped_info : # 初始化 shaped_info_error_class* 和 pred_shaped_info_class*
            dummy_pred_shaped_info = torch.rand(1,12) # 假設有12個類別
            shaped_info_error_template, avg_pred_shaped_info_template = abs(torch.rand(1,12) - dummy_pred_shaped_info), dummy_pred_shaped_info
            for c in range(len(shaped_info_error_template[0])):
                    train_info[f"shaped_info_error_class{c}"] = 0
                    train_info[f"pred_shaped_info_class{c}"] = 0


        # 新增 CL loss 的記錄
        train_info['cl_loss'] = 0

        for _ in range(self.ppo_epoch): #
            if self._use_recurrent_policy: #
                # data_generator 需要能夠 yield CL 相關的數據
                data_generator = buffer.recurrent_generator_cl(advantages, self.num_mini_batch, self.data_chunk_length)
            elif self._use_naive_recurrent: #
                data_generator = buffer.naive_recurrent_generator_cl(advantages, self.num_mini_batch)
            else:
                data_generator = buffer.feed_forward_generator_cl(advantages, self.num_mini_batch)

            for sample in data_generator:
                # ppo_update 現在返回額外的 cl_loss_item
                value_loss, critic_grad_norm, policy_loss, shaped_info_loss_item, dist_entropy, \
                actor_grad_norm, ratio, shaped_info_error, avg_pred_shaped_info, cl_loss_item \
                    = self.ppo_update(sample, turn_on)

                train_info['value_loss'] += value_loss.item() #
                train_info['policy_loss'] += policy_loss.item() #
                train_info['dist_entropy'] += dist_entropy.item() #
                train_info['shaped_info_loss'] += shaped_info_loss_item.item() #
                
                if self._predict_other_shaped_info: #
                    for c in range(len(shaped_info_error)): #
                        train_info[f"shaped_info_error_class{c}"] += shaped_info_error[c].item() if torch.is_tensor(shaped_info_error[c]) else shaped_info_error[c] #
                        train_info[f"pred_shaped_info_class{c}"] += avg_pred_shaped_info[c].item() if torch.is_tensor(avg_pred_shaped_info[c]) else avg_pred_shaped_info[c] #
                
                # 父類的 get_gard_norm 返回的是 Python float，所以不需要 .item()
                # actor_grad_norm 和 critic_grad_norm 在父類中直接累加
                if int(torch.__version__.split('.')[1]) < 5 and torch.__version__[0] == '1': # 兼容舊版torch，如1.4
                     train_info['actor_grad_norm'] += actor_grad_norm #
                     train_info['critic_grad_norm'] += critic_grad_norm #
                else: # 適用於 torch >= 1.5
                     train_info['actor_grad_norm'] += actor_grad_norm.item() if torch.is_tensor(actor_grad_norm) else actor_grad_norm #
                     train_info['critic_grad_norm'] += critic_grad_norm.item() if torch.is_tensor(critic_grad_norm) else critic_grad_norm #


                train_info['ratio'] += ratio.mean().item() #
                train_info['cl_loss'] += cl_loss_item.item() if torch.is_tensor(cl_loss_item) else cl_loss_item


        num_updates = self.ppo_epoch * self.num_mini_batch #

        for k in train_info.keys(): #
            train_info[k] /= num_updates
 
        return train_info

    # prep_training, prep_rollout, to, compute_advantages 可以直接繼承父類 R_MAPPO 的方法
    # compute_advantages 在父類中已有實現