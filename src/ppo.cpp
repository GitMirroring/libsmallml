/*
    Proximal Policy Optimization of libsmallml.
    Copyright (C) 2026  axrien

    This program is free software: you can redistribute it and/or modify
    it under the terms of the GNU Affero General Public License as published by
    the Free Software Foundation, either version 3 of the License, or
    (at your option) any later version.

    This program is distributed in the hope that it will be useful,
    but WITHOUT ANY WARRANTY; without even the implied warranty of
    MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
    GNU Affero General Public License for more details.

    You should have received a copy of the GNU Affero General Public License
    along with this program.  If not, see <https://www.gnu.org/licenses/>.
*/

#include <cstddef>
#include <cmath>
#include <algorithm>
#include <span>
#include <numeric>
#include <stdexcept>
#include <utility>
#include <vector>
#include "adam.hpp"
#include "actor_critic.hpp"
#include "matrix.hpp"
#include "ops.hpp"
#include "rng.hpp"
#include "ppo.hpp"
//! Proximal Policy Optimization.
namespace libsmallml {
    /// Sample an action and output the `ActionOutput`, so can action applied.
    /// Note: Legal Index is {} means all indices are legal.
    auto act(
        ActorCritic& model,
        const Matrix<float>& observation,
        const Matrix<float>& hidden,
        Rng& rng,
        std::span<const std::size_t> legal_idx
    ) -> ActionOutput {
        auto output = model.forward_step(observation, hidden);
        auto log_probs = log_softmax_row(output.logits, legal_idx);
        auto probs = std::move(output.logits);
        auto log_prob_data = log_probs.as_slice();
        auto probs_data = probs.as_mut_slice();
        for (std::size_t j = 0; j < probs_data.size(); ++j) {
            probs_data[j] = std::exp(log_prob_data[j]);
        }
        auto action = sample_categorical(probs, rng.uniform());
        auto log_prob = log_probs[0, action];
        return ActionOutput {
            .action = action,
            .log_prob = log_prob,
            .value = output.value,
            .hidden =  std::move(output.hidden),
        };
    }
    /// ```tex
    /// \subsection{Generalized Advantage Estimation}
    /// Notice here is important to use reversed thing of gae.
    /// \begin{align*}
    /// \hat{A}_t^{(1)} &\coloneqq  \delta^V_{t} \\
    /// \hat{A}_t^{(2)} &\coloneqq \delta^V_t + \gamma \delta^V_{t+1} \\
    /// \hat{A}_t^{(3)} &\coloneqq \delta^V_{t} + \gamma \delta^V_{t+1} + \gamma^2 \delta^V_{t+2}
    /// \end{align*}
    /// Therefore, we can absolutely do:
    /// \begin{align*}
    ///	\hat{A}_t^{(3)} &\coloneqq \delta^V_t + \gamma \hat{A}_{t+1}^{(2)} \\
    ///	\hat{A}_t^{\text{GAE}(\gamma,\lambda)}
    ///	&\coloneqq (1-\lambda)( \hat{A}_t^{(1)} + \lambda \hat{A}_t^{(2)} + \lambda^2 \hat{A}_t^{(3)} + \dots ) \\
    /// &= (1-\lambda)( \delta^V_t + \lambda (\delta^V_t + \gamma \delta^V_{t+1}) \\
    /// &\qquad\qquad + \lambda^2 (\delta^V_t + \gamma \delta^V_{t+1} + \gamma^2 \delta^V_{t+2}) + \dots) \\
    /// &= (1-\lambda)\Big( \delta^V_t (1 + \lambda + \lambda^2 + \dots) + \gamma \delta^V_{t+1} (\lambda + \lambda^2 + \dots) \\
    /// &\qquad\qquad + \gamma^2 \delta^V_{t+2} (\lambda^2 + \lambda^3 + \lambda^4 + \dots) + \dots \Big)
    /// \end{align*}
    /// So for $dv_t$, the coeff is $\frac {1} {1-\lambda}$, by geometric series, while $\lambda$ is $< 1$.
    /// so they are all $1 \cdot \lambda ^ k$ because multiplying the $1-\lambda$.
    /// Then we separate the first term, factor out one $\gamma\lambda$, we get
    /// $\hat{A}^{\text{GAE}(\gamma,\lambda)}_t =\delta_t +\gamma\lambda \hat{A}^{\text{GAE(\gamma,\lambda)}}_{t + 1}$.
    /// So to know the $A_t$, we need to know $A_{t + 1}$ first.
    /// ```
    auto gae(
        const Rollout& rollout,
        float gamma,
        float gae_lambda
    ) -> std::pair<std::vector<float>, std::vector<float>> {
        auto n = rollout.steps.size();
        auto advantages = std::vector<float>(n, 0.0f);
        auto returns = std::vector<float>(n, 0.0f);
        auto gae = 0.0;
        auto next_value = rollout.last_value;

        for (std::size_t t = n; t-- > 0;) {
            const auto& step = rollout.steps[t];
            auto not_done = (step.done) ? (0.0f) : (1.0f);
            // bellmann eq.
            auto delta = step.reward + gamma * next_value * not_done - step.value;
            gae = delta + gamma * gae_lambda * not_done * gae;
            advantages[t] = gae;
            returns[t] = gae + step.value;
            next_value = step.value;
        }

        return {std::move(advantages), std::move(returns)};
    }

    /// Normalizes floating-point values inplace using z-score normalization.
    void normalize(std::span<float> values) {
        if (values.empty()) {
            return;
        }

        auto mean = std::accumulate(values.begin(), values.end(), 0.0f)
            / static_cast<float>(values.size());

        auto variance = std::accumulate(
            values.begin(), values.end(), 0.0f,
            [mean](float sum, float value) {
                auto delta = value - mean;
                return sum + delta * delta;
            }
        ) / static_cast<float>(values.size());

        auto std = std::sqrt((variance + 1e-8));
        for (auto& value : values) {
            value = (value - mean) / std;
        }
    }
    /// PPO update.
    /// Note: Legal Index is {} means all indices are legal.
    /// # Panics
    /// Rollout steps is empty.
    /// ```tex
    /// \subsection{Proximal Policy Optimization}
    /// \textbf{Notation}. We define $\theta$ as the Actor Critic network parameters, $\theta_{\text{old}}$ as the
    /// parameters used to do the rollout collection, $\pi_\theta(a_t \mid s_t)$ as the probability of the
    /// action $a_t$, $V_\theta(s_t)$ as the value of that state, $\hat{A}_t$ as the estimated Advantage
    /// function and $R_t$ as the value function training target. Other notations follow the standard RL
    /// definitions: timestamp $t$, action at $t$ $a_t$, terminal flag $d_t$, reward $r_t$, state $s_t$.
    ///
    /// For each step $t$, we sample:
    /// $$a_t \sim \pi_{\theta_{\text{old}}}(\cdot\mid s_t).$$
    ///
    /// We define the likehood ratio:
    /// $$r_t(\theta) \coloneqq \frac{\pi_\theta(a_t \mid s_t)}{\pi_{\theta_{\text{old}}}(a_t \mid s_t)},$$
    /// which is equal to this for a better calculation and faster:
    /// $$r_t(\theta)= e^{\log \pi_\theta(a_t \mid s_t)-\log\pi_{\theta_{\text{old}}}(a_t \mid s_t)}$$
    /// Clipped objective:
    /// $$L^{\text{CLIP}}(\theta)=\hat{\mathbb{E}}_t[\min(r_t(\theta)\hat{A}_t,\operatorname{clip}(r_t(\theta),1-\epsilon,1+\epsilon)\hat{A}_t)],$$
    /// which can be rewritten for a single step as
    /// $$L_t^{\text{CLIP}}(\theta)=\begin{cases}\hat{A}_t\min(r_t(\theta),1+\epsilon),
    /// & \hat{A}_t\geq 0,\\ \hat{A}_t\max(r_t(\theta),1-\epsilon),
    /// & \hat{A}_t<0.
    /// \end{cases}.$$
    /// We have the surrogate losses objective:
    /// $$L^{\text{CLIP+VF+S}}(\theta) = \hat{\mathbb{E}}_t [L_t^{\text{CLIP}}(\theta)-c_1 L_t^{\text{VF}}(\theta)
    /// +c_2S[\pi_\theta](s_t)],$$
    /// where $c_1$ and $c_2$ are coefficients and $S$ is the entropy bonus. The loss is squared-error:
    /// $$L_t^{\text{VF}}(\theta)=(V_\theta(s_t)-R_t)^2.$$
    /// For each action, its information is defined as $-\log\pi_\theta(a \mid s_t)$, therefore the entropy
    /// is the expectation of the action being sampled:
    /// $$S[\pi_\theta](s_t)=\mathbb{E}_{a \sim \pi_\theta(\cdot \mid s_t)}[-\log\pi_\theta(a\mid s_t)],$$
    /// by the previous definitions. The expectation of this discrete random variable is defined as
    /// $\mathbb{E}[f(a)]=\sum_a \pi_\theta(a \mid s_t)f(a)$, by the discrete random variable rule.
    /// And lastly we substitute it:
    /// $$S[\pi_\theta](s_t)=-\sum_a \pi_\theta(a \mid s_t) \log \pi_\theta(a \mid s_t)$$
    /// ```
    auto update(
        ActorCritic& model,
        Adam& adam,
        const Rollout& rollout,
        const PPOConfig& config
    ) -> PPOStats {
        if (rollout.steps.empty()) {
            throw std::runtime_error("cannot update from empty rollout");
        }

        auto [advantages, returns] = gae(rollout, config.gamma, config.gae_lambda);
        normalize(advantages);

        std::vector<bool> dones;
        dones.reserve(rollout.steps.size());
        for (const auto& step : rollout.steps) {
            dones.push_back(step.done);
        }
        const auto inv_n = 1.0f / static_cast<float>(rollout.steps.size());
        const auto lower = 1.0f - config.clip_epsilon;
        const auto upper = 1.0f + config.clip_epsilon;

        auto stats = PPOStats{
            .policy_loss = 0.0,
            .value_loss = 0.0,
            .entropy = 0.0,
            .grad_norm = 0.0,
        };

        for (std::size_t _ = 0; _ < config.epochs; ++_) {
            model.zero_grad();
            auto hidden = rollout.initial_hidden;
            std::vector<StepCache> caches;
            caches.reserve(rollout.steps.size());
            std::vector<Matrix<float>> grad_logits;
            grad_logits.reserve(rollout.steps.size());
            std::vector<float> grad_values;
            grad_values.reserve(rollout.steps.size());
            auto policy_loss = 0.0;
            auto value_loss = 0.0;
            auto entropy_sum = 0.0;

            for (std::size_t t = 0; t < rollout.steps.size(); ++t) {
                const auto& step = rollout.steps[t];
                auto output = model.forward_step(step.observation, hidden);
                hidden = (step.done) ? (model.hidden0()) : (std::move(output.hidden));
                if (step.action >= output.logits.cols()) {
                    throw std::runtime_error("rollout action out of bounds");
                }
                auto log_probs = log_softmax_row(output.logits, step.legal_idx);
                auto probs = std::move(output.logits);
                auto log_prob_data = log_probs.as_slice();
                auto probs_data = probs.as_mut_slice();
                for (std::size_t j = 0; j < probs_data.size(); ++j) {
                    probs_data[j] = std::exp(log_prob_data[j]);
                }
                auto log_prob = log_probs[0, step.action];
                auto ratio = std::exp((log_prob - step.old_log_prob));
                auto advantage = advantages[t];
                auto unclipped = ratio * advantage;
                auto clipped = std::clamp(ratio, lower, upper) * advantage;
                policy_loss -= std::min(unclipped, clipped) * inv_n;

                auto clipped_region =
                    (advantage >= 0.0f && ratio > upper) || (advantage < 0.0f && ratio < lower);
                auto grad_log_prob = (clipped_region) ? (0.0f) : (-advantage * ratio * inv_n);

                auto entropy = entropy_from_probs(probs);
                entropy_sum += entropy * inv_n;
                auto grad_logit = zeros(1, probs.cols());
                for (std::size_t j = 0; j < probs.cols(); ++j) {
                    auto p = probs[0, j];
                    auto indicator = (j == step.action) ? (1.0f) : (0.0f);
                    if (p == 0.0f && indicator == 0.0f) {
                        continue;
                    }
                    auto log_p = log_probs[0, j];
                    grad_logit[0, j] += grad_log_prob * (indicator - p);
                    if (p > 0.0f) {
                        grad_logit[0, j] += config.entropy_coef * inv_n * p * (log_p + entropy);
                    }
                }

                auto value_error = output.value - returns[t];
                value_loss += 0.5 * value_error * value_error * inv_n;
                auto grad_value = config.value_coef * value_error * inv_n;

                caches.push_back(std::move(output.cache));
                grad_logits.push_back(std::move(grad_logit));
                grad_values.push_back(grad_value);
            }

            model.backward_seq(caches, grad_logits, grad_values, dones);
            auto grad_norm = model.clip_grad_norm(config.max_grad_norm);
            model.adam_step(adam, config.learning_rate);

            stats.policy_loss = policy_loss;
            stats.value_loss = value_loss;
            stats.entropy = entropy_sum;
            stats.grad_norm = grad_norm;
        }

        return stats;
    }

}
