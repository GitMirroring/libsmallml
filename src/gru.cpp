/*
    Gated Recurrent Unit of libsmallml.
    Copyright (C) 2025-2026  axrien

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
#include <stdexcept>
#include "matrix.hpp"
#include "gru.hpp"
#include "ops.hpp"
#include "rng.hpp"
//! Gated Recurrent Unit (GRU)
namespace libsmallml {
    /// Create a new Gate Controller.
    GateController::GateController(
        std::size_t d_input,
        std::size_t d_output,
        bool bias,
        Rng& rng
    )
        : input_transform(Linear::xavier_normal(d_input, d_output, bias, rng)),
        hidden_transform(Linear::xavier_normal(d_output, d_output, bias, rng)) {}

    /// Computes the combined Input and Hidden State transformation.
    auto GateController::gate_product(
        const Matrix<float>& input,
        const Matrix<float>& hidden
    ) const -> Matrix<float> {
        auto output = this->input_transform.forward(input);
        add_inplace(output, this->hidden_transform.forward(hidden));
        return output;
    }

    /// Reset to zero.
    void GateController::zero_grad() {
        this->input_transform.zero_grad();
        this->hidden_transform.zero_grad();
    }
    /// Create a new Gated Recurrent Unit with parameters.
    Gru::Gru(std::size_t d_input, std::size_t d_hidden, bool bias, Rng& rng)
        : update_gate(d_input, d_hidden, bias, rng),
        reset_gate(d_input, d_hidden, bias, rng),
        new_gate(d_input, d_hidden, bias, rng),
        d_hidden(d_hidden) {}
    /// Gated Recurrent Unit Forward Computation.
    ///
    /// # Panics
    /// Row of hidden layer is not equal to the input's row, or
    /// column of hidden layer is not equal to the `d_hidden`
    /// ```tex
    /// \subsection{Gated Recurrent Unit}
    /// The GRU things and hidden state needed for backpropagation are stored as cache, while the output
    /// contains action logits, action probabilities, state values, hidden states, training cache.
    /// At each timestamp, the GRU acts like human brain and decides what to store, to remember, to forget
    /// and what new things to remember.
    /// The initial GRU state is $h_0=0_{1 \times H}$.
    ///
    /// \textbf{Notation}. $\sigma$ is the logistic sigmoid function, and $[ . ]_j$ is the $j$th of a
    /// vector. $\mathbf{x}$ is the input vector and $\mathbf{h}_{t-1}$ is the previous hidden state. $\mathbf{W}_r$ and
    /// $\mathbf{U}_r$ are weight matrix. At the same time we define the input dimension as $i$, the
    /// hidden dimension as $h$, and the batch size as $b$. There is:
    /// $$\mathbf{x_t} \in \mathbb{R}^{b \times d}$$
    /// $$\mathbf{h_t} \in \mathbb{R}^{b \times h}$$
    /// Where the $i$, $b$, $h$ are constants by definition.
    ///
    /// The reset gate is computed by
    /// $$r_j = \sigma( [ \mathbf{W}_r \mathbf{x} ]_j + [\mathbf{U}_r \mathbf{h}_{\langle t-1 \rangle}]_j )$$
    /// which the $r_j$ is garanteed to be $(0, 1)$ in order to avoid over sampling of memory. While the $r_j$ is % FIXME: Idk what to use instead of oversampling
    /// closer to $0$, the function force it forget previous information and reset it with new information.
    ///
    /// The update gate is
    /// $$z_j = \sigma( [ \mathbf{W}_z \mathbf{x} ]_j + [\mathbf{U}_z \mathbf{h}_{\langle t-1 \rangle}]_j )$$
    /// while $[ \mathbf{W}_z \mathbf{x} ]_j$ is the current input and $[\mathbf{U}_z \mathbf{h}_{\langle t-1 \rangle}]_j$
    /// was selected past informations. This calculate the percent of how much memory should be preserved
    /// and to forget.
    ///
    /// The activation of the unit $h_j$ is then computed by
    /// $$h_j^{\langle t \rangle} = z_j h_j^{\langle t-1 \rangle} + (1 - z_j) \tilde{h}_j^{\langle t \rangle}$$
    /// where
    /// $$\tilde{h}_j^{\langle t \rangle}=\phi([\mathbf{W}\mathbf{x}]_j+[\mathbf{U}(\mathbf{r}\odot\mathbf{h}_{\langle t-1 \rangle})]_j)$$
    /// Here, we use $\tanh$ as the $\phi$ function. This will be a picture of the unit how it look like, as
    /// a candidate.
    /// ```
    auto Gru::forward_step(
        const Matrix<float>& input,
        const Matrix<float>& hidden
    ) const -> std::pair<Matrix<float>, GruCache>  {
        if (input.rows() != hidden.rows() || hidden.cols() != this->d_hidden) {
            throw std::runtime_error("gru input shape mismatch");
        }
        // reset
        auto reset = this->reset_gate.gate_product(input, hidden);
        sigmoid_inplace(reset);
        // update
        auto update = this->update_gate.gate_product(input, hidden);
        sigmoid_inplace(update);

        auto candidate_sum = this->new_gate.input_transform.forward(input);

        auto reset_hidden = zeros(hidden.rows(), hidden.cols());
        for (std::size_t row = 0; row < hidden.rows(); ++row) {
            for (std::size_t j = 0; j < hidden.cols(); ++j) {
                reset_hidden[row, j] = reset[row, j] * hidden[row, j];
            }
        }
        auto hidden_part = this->new_gate.hidden_transform.forward(reset_hidden);
        add_inplace(candidate_sum, hidden_part);

        auto candidate = std::move(candidate_sum);
        tanh_inplace(candidate);
        auto next_hidden = zeros(hidden.rows(), hidden.cols());

        for (std::size_t row = 0; row < hidden.rows(); ++row) {
            for (std::size_t j = 0; j < hidden.cols(); ++j) {
                next_hidden[row, j] = candidate[row, j] * (1.0f - update[row, j])
                    + update[row, j] * hidden[row, j];
            }
        }

        auto cache = GruCache {
            .input = input,
            .hidden = hidden,
            .update = update,
            .reset = reset,
            .candidate = candidate,
        };

        return {std::move(next_hidden), std::move(cache)};  
    }
    /// Gated Recurrent Unit Backward Computation.
    ///
    /// # Panics
    /// Row of hidden layer gradient is not equal to the cache's row, or
    /// column of hidden layer gradient is not equal to the `d_hidden`
    /// ```tex
    /// \subsection{Backward Computation of Gated Recurrent Unit}
    /// \textbf{Notation}. $g_t = \frac{\partial L}{\partial \mathbf{h_t}}$, which is the gradient. Still, we denote
    /// the loss function as $L$.
    ///
    /// \textbf{Update Gate (Output)}
    /// \begin{proof}
    /// For each $j$, the partial derivative respected to the update gate is
    /// \begin{align*}
    /// \frac{\partial h_{t}}{\partial z_{t}}
    /// &= \frac{\partial}{\partial z_{t}} (z_{t} h_{t-1} + (1-z_{t}) \tilde{h}_{t})\\
    /// &= h_{t-1} \frac{\partial z_{t}}{\partial z_{t}} + \tilde{h}_{t}\frac{\partial(1-z_{t})}{\partial z_{t}}\\
    /// &= h_{t-1} - \tilde{h}_{t}.
    /// \end{align*}
    /// Applying the chain rule gives
    /// $$\frac{\partial L}{\partial z_{t}} = \frac{\partial L}{\partial h_{t}}
    /// \frac{\partial h_{t}}{\partial z_{t}} = g_{t}(h_{t-1}-\tilde{h}_{t})$$ by notation.
    /// \end{proof}
    /// \textbf{Update Gate (Input)}
    /// \begin{proof}
    /// We are given an input $\mathbf{W}_z \mathbf{x}_t + \mathbf{U}_z \mathbf{h}_{t-1}$ by definition.
    /// To make the proof easier, We define $W_z x_t + U_z h_{t-1}$ as $a$.
    /// The derivative of update gate in respect to its input is
    /// $$\frac{\partial z_t}{\partial a} = \sigma'(a)$$
    /// The function is $\sigma(a) = \frac{1}{1 + e^{-a}} = (1 + e^{-a})^{-1}$ by sigmoid.
    /// Let $u = 1 + e^{-a}$, therefore $u' = -e^{-a}$. Hence:
    /// $$\sigma(a)' = (e^{-a})(1 + e^{-a})^{-2} = \frac{e^{-a}}{(1 + e^{-a})^2}$$
    /// by chain rule and u-substitution.
    /// \begin{align*}
    /// \frac{e^{-a}}{(1 + e^{-a})^2} &= \frac{e^{-a}}{(1 + e^{-a})}\cdot\frac{1}{(1 + e^{-a})}\\
    /// &= \frac{1 + e^{-a} - 1}{(1 + e^{-a})}\cdot\frac{1}{(1 + e^{-a})}\\
    /// &= (1 -\frac{1}{(1 + e^{-a})})\cdot\frac{1}{(1 + e^{-a})}\\
    /// &= \sigma(a)(1-\sigma(a))
    /// \end{align*}
    /// by algebra and definition.
    /// Since $z_t = \sigma(a)$, $$\frac{\partial z_t}{\partial a} = z_t(1 - z_t).$$
    /// \begin{align*}
    /// \frac{\partial L}{\partial (W_z x_t + U_z h_{t-1})}
    /// &= \frac{\partial L}{\partial z_t} \frac{\partial z_t}{\partial (W_z x_t + U_z h_{t-1})} \\
    /// &= g_t(h_{t-1} - \tilde{h_t}) z_t(1 - z_t),
    /// \end{align*}
    /// by the chain rule.
    /// \end{proof}
    /// \textbf{Candidate Hidden State}
    /// \begin{proof}
    /// \begin{align*}
    /// \frac{\partial h_t}{\partial \tilde{h_t}}
    /// &= \frac{\partial}{\partial \tilde{h_t}} (z_t h_{t-1}+(1-z_t)\tilde{h_t})\\
    /// &= z_t\frac{\partial h_{t-1}}{\partial \tilde{h}_t} +(1-z_t)\frac{\partial \tilde{h_t}}{\partial \tilde{h_t}}\\
    /// &= 1-z_t,
    /// \end{align*}
    /// by the sum and multiply rule.
    /// Hence,
    /// $$\frac{\partial L}{\partial \tilde{h}_t} = \frac{\partial L}{\partial h_t}
    /// \frac{\partial h_t}{\partial \tilde{h}_t} = g_t(1 - z_t),$$
    /// by the chain rule. The derivative of the candidate hidden state respected to its input is
    /// $$\frac{\partial \tilde{h}_t}{\partial (\mathbf{W}\mathbf{x}_t + \mathbf{U}\mathbf{r}\odot\mathbf{h}_{t-1})},$$
    /// by the definition. We know that we use tanh as the $\phi$ function, so we need to derive $\tanh$ first:
    /// $$\tanh x = \frac{\sinh x}{\cosh x}$$
    /// \begin{align*}
    /// & \frac{d}{dx}\tanh(x)\\
    /// &= 1 - \tanh^2 (x),
    /// \end{align*}
    /// by quetient rule, multiply rule, etc. Therefore,
    /// \begin{align*}
    /// &\frac{\partial \tilde{h}_t}{\partial (\mathbf{W}\mathbf{x}_t + \mathbf{U}\mathbf{r}\odot\mathbf{h}_{t-1})} \\
    /// &=1-(\phi(\mathbf{W}\mathbf{x}_t+\mathbf{U}(\mathbf{r}\odot\mathbf{h}_{t-1})))^2 \\
    /// &=1 - \tilde{h}_t^2,
    /// \end{align*}
    /// by definition and substitution. Hense,
    /// \begin{align*}
    /// &\frac{\partial L}{\partial(\mathbf{W}\mathbf{x}_t + \mathbf{U}\mathbf{r}\odot\mathbf{h}_{t-1})}\\
    /// &=\frac{\partial L}{\partial \tilde{h}_t} \frac{\partial\tilde h_t}{\partial (\mathbf{W}\mathbf{x}_t + \mathbf{U}\mathbf{r}\odot\mathbf{h}_{t-1})}\\
    /// &=g_t(1-z_t)(1-\tilde{h}_t^2),
    /// \end{align*}
    /// by the chain rule.
    /// \end{proof}
    /// \begin{theorem}
    /// Let $Ax = B$ an linear transformation where $A \in \mathbb{R}^{m \times n}, B \in \mathbb{R}^{m}$
    /// and $x \in \mathbb{R}^{n}$. Let $F$ be a scaler function of $B$. There is
    /// $$\frac{\partial F}{\partial x}=\mathbf{A}^\intercal \frac{\partial F}{\partial B}$$
    /// \end{theorem}
    /// \begin{proof}
    /// $$
    /// \begin{pmatrix}
    /// b_1 \\ b_2 \\ \vdots \\ b_m \\
    /// \end{pmatrix}
    /// =
    /// \begin{pmatrix}
    /// a_{11} & a_{12} & \cdots & a_{1n} \\
    /// a_{21} & a_{22} & \cdots & a_{2n} \\
    /// \vdots & \vdots & \ddots & \vdots \\
    /// a_{m1} & a_{m2} & \cdots & a_{mn} \\
    /// \end{pmatrix}
    /// \begin{pmatrix}
    /// x_1 \\  x_2 \\ \vdots \\ x_n \\
    /// \end{pmatrix}
    /// $$
    /// by matrix multiplication rule. Therefore, $\forall b \in B$ there is $b_i = \sum_{k=1}^{n} a_{ik} x_k$.
    /// Consider the partial derivative
    /// $\frac{\partial}{\partial x_j} a_{ik} x_k$.
    ///
    /// Case 1. $k \neq j$. We have
    /// \begin{align*}
    /// \frac{\partial}{\partial x_j} a_{ik} x_k &= a_{ik} \frac{\partial x_k}{\partial x_j} \\
    /// &= a_{ik} \times 0 \\
    /// &= 0,
    /// \end{align*}
    /// since the $x_k$ and $x_j$ are independent.
    ///
    /// Case 2. $k = j$. We have
    /// \begin{align*}
    /// \frac{\partial}{\partial x_j} a_{ik} x_k &= a_{ik} \frac{\partial x_k}{\partial x_j} \\
    /// &= a_{ik} \frac{\partial x_k}{\partial x_k} \\
    /// &= a_{ik} \times 1 \\
    /// &= a_{ik},
    /// \end{align*}
    /// through substitution. Note that $\frac{\partial x_k}{\partial x_j}$ is a Kronecker delta because
    /// $$\delta_{jk} = \begin{cases}
    /// 0 &\text{if } j \neq k, \\
    /// 1 &\text{if } j = k,
    /// \end{cases}$$
    /// by definition. Therefore, $\frac{\partial}{\partial x_j}(a_{ik} x_k) = a_{ik} \delta_{jk}.$
    /// \begin{align*}
    /// \frac{\partial b_i}{\partial x_j}
    /// &= \frac{\partial}{\partial x_j} (\sum_{k=1}^{n} a_{ik} x_k)\\
    /// &= \sum_{k=1}^{n} \frac{\partial}{\partial x_j}(a_{ik} x_k)\\
    /// &= \sum_{k=1}^{n} a_{ik} \delta_{jk}\\
    /// &= a_{ij},
    /// \end{align*}
    /// by the sum rule, substitution from $b_i = \sum_{k=1}^{n} a_{ik} x_k$ and the definitions
    /// of the Kronecker delta. We have this:
    /// $$\frac{\partial F}{\partial x_j} = \sum_{i=1}^{m} \frac{\partial F}{\partial b_i} \frac{\partial b_i}{\partial x_j}$$
    /// Substituting the term we calculated before gives:
    /// $$\frac{\partial F}{\partial x_j} = \sum_{i=1}^{m} \frac{\partial F}{\partial b_i} a_{ij}$$
    /// We can now try to write it into a matrix to make the result clear, by denoting the matrix index of
    /// $x_j$ as $x_n$, which is for every $j \in \{1, 2, \dots, n \}$ true.
    /// \begin{align*}
    /// \frac{\partial F}{\partial x} &= \begin{pmatrix}
    /// \frac{\partial F}{\partial x_1} \\ \frac{\partial F}{\partial x_2} \\ \vdots \\ \frac{\partial F}{\partial x_n} \\
    /// \end{pmatrix} \\
    /// &= \begin{pmatrix}
    /// \sum_{i=1}^{m} \frac{\partial F}{\partial b_i} a_{i1} \\ \sum_{i=1}^{m} \frac{\partial F}{\partial b_i} a_{i2}
    /// \\ \vdots \\ \sum_{i=1}^{m} \frac{\partial F}{\partial b_i} a_{in}
    /// \end{pmatrix} \\
    /// &= \begin{pmatrix}
    /// a_{11} & a_{21} & \cdots & a_{m1} \\
    /// a_{12} & a_{22} & \cdots & a_{m2} \\
    /// \vdots & \vdots & \ddots & \vdots \\
    /// a_{1n} & a_{2n} & \cdots & a_{mn} \\
    /// \end{pmatrix}
    /// \begin{pmatrix}
    /// \frac{\partial F}{\partial b_1} \\ \frac{\partial F}{\partial b_2} \\ \vdots \\ \frac{\partial F}{\partial b_m} \\
    /// \end{pmatrix} \\
    /// &= A^\intercal \frac{\partial F}{\partial B}
    /// \end{align*}
    /// \end{proof}
    /// \textbf{Reset Gate}
    /// \begin{proof}
    /// We are given $r_t = \sigma(\mathbf{W}_r \mathbf{x}_t + \mathbf{U}_r \mathbf{h}_{t-1})$ and
    /// $\tilde{h}_t=\tanh(\mathbf{W} \mathbf{x}_t+\mathbf{U}(\mathbf{r}_t \odot\mathbf{h}_{t-1}))$.
    /// Because $h_{t-1}$ is multiplied by $r_t$, we treat $h_{t-1}$ as constant:
    /// $$\frac{\partial(\mathbf{r}_t \odot\mathbf{h}_{t-1})}{\partial r_t}=h_{t-1},$$
    /// by the constant rule. It must also pass the matrix $U$. There is:
    /// \begin{align*}
    /// \frac{\partial L}{\partial(\mathbf{r}_t \odot\mathbf{h}_{t-1})}
    /// &=\mathbf{U}^{\intercal} \frac{\partial L}{\partial(\mathbf{W} \mathbf{x}_t+\mathbf{U}(\mathbf{r}_t \odot\mathbf{h}_{t-1}))}\\
    /// &=\mathbf{U}^{\intercal} [\mathbf{g}_t \odot (1 - z_t) \odot (1 - \tilde{h}_t^2)],
    /// \end{align*}
    /// by the chain rule, previous calculated gradients, theorem. And there is a similar gradient we need
    /// before the final chain rule, which is the same proof at Update Gate:
    /// $$\frac{\partial\mathbf{r}_t} {\partial (\mathbf{W}_r \mathbf{x}_t + \mathbf{U}_r \mathbf{h}_{t-1})} = \mathbf{r}_t \odot (1 - \mathbf{r}_t)$$
    /// Therefore,
    /// \begin{align*}
    /// & \frac{\partial L}{\partial(\mathbf{W}_r \mathbf{x}_t + \mathbf{U}_r \mathbf{h}_{t-1})} \\
    /// &= \frac{\partial L}{\partial(\mathbf{r}_t \odot \mathbf{h}_{t-1})}
    /// \frac{\partial(\mathbf{r}_t \odot \mathbf{h}_{t-1})}{\partial \mathbf{r}_t}
    /// \frac{\partial \mathbf{r}_t}{\partial (\mathbf{W}_r \mathbf{x}_t + \mathbf{U}_r \mathbf{h}_{t-1})} \\
    /// &= \mathbf{U}^{\intercal} [\mathbf{g}_t \odot (1 - z_t) \odot (1 - \tilde{h}_t^2)] \odot \mathbf{h}_{t-1} \odot \mathbf{r}_t \odot (1 - \mathbf{r}_t),
    /// \end{align*}
    /// by the chain rule previous proven theorem.
    /// \end{proof}
    /// \textbf{Previous Hidden State}
    /// \begin{proof}
    /// The previous hidden state, $\mathbf{h}_{t-1})$, has relationship to the direct collection, the
    /// Candidate Hidden State, the Reset Gate, the Update Gate.
    ///
    /// \medskip
    /// \noindent\textbf{Direct Connection}
    /// $$h_t = z_j \odot  h_{t-1} + (1 - z_t) \odot \tilde{h}_t$$
    /// \begin{align*}
    /// \frac{\partial L}{\partial h_{t-1}}
    /// &= \frac{\partial L}{\partial h_{t}} \frac{\partial h_{t}}{\partial h_{t-1}}\\
    /// &= \frac{\partial L}{\partial h_{t}} \frac{\partial}{\partial h_{t-1}}(z_{t} h_{t-1})\\
    /// &= g_{t} \odot z_{t},
    /// \end{align*}
    /// by the chain rule, definition, and the contant rule.
    ///
    /// \medskip
    /// \noindent\textbf{Candidate Hidden State}
    /// $$\tilde{h}_t = \tanh(\mathbf{W}\mathbf{x}_t+\mathbf{U}(\mathbf{r}\odot\mathbf{h}_{t-1}))),$$
    /// $$\frac{\partial L}{\partial (W_z x_t + U_z h_{t-1})} = g_t(h_{t-1} - \tilde{h_t}) z_t(1 - z_t),$$
    /// $$\frac{\partial L}{\partial(\mathbf{r}_t \odot \mathbf{h}_{t-1})}
    /// = U^\intercal [\mathbf{g}_t \odot (1 - z_t) \odot (1 - \tilde{h}_t^2)], $$
    /// by the previous formulas, proving subprocesses and the theorem.
    /// \begin{align*}
    /// \frac{\partial L}{\partial \mathbf{h}_{t-1}}
    /// &= \frac{\partial L}{\partial(\mathbf{r}_t \odot \mathbf{h}_{t-1})} \frac{\partial(\mathbf{r}_t \odot \mathbf{h}_{t-1})}{\partial \mathbf{h}_{t-1}} \\
    /// &= U^\intercal [\mathbf{g}_t \odot (1 - z_t) \odot (1 - \tilde{h}_t^2)] \odot \mathbf{r}_t,
    /// \end{align*}
    /// by the substitution and chain rule.
    ///
    /// \medskip
    /// \noindent\textbf{Reset State}
    /// \begin{align*}
    /// \frac{\partial L}{\partial \mathbf{h}_{t-1}}
    /// &= U_r^\intercal \frac{\partial L}{\partial(\mathbf{W}_r \mathbf{x}_t + \mathbf{U}_r \mathbf{h}_{t-1})} \\
    /// &= U_r^\intercal (\mathbf{U}^{\intercal} [\mathbf{g}_t \odot (1 - z_t) \odot (1 - \tilde{h}_t^2)] \\
    /// & \odot \mathbf{h}_{t-1} \odot \mathbf{r}_t \odot (1 - \mathbf{r}_t)),
    /// \end{align*}
    /// by the theorem, reset gate derivation.
    ///
    /// \medskip
    /// \noindent\textbf{Update State}
    /// \begin{align*}
    /// \frac{\partial L}{\partial \mathbf{h}_{t-1}}
    /// &= U_z^\intercal \frac{\partial L}{\partial (W_z x_t + U_z h_{t-1})} \\
    /// &= U_z^\intercal [g_t \odot (h_{t-1} - \tilde{h_t}) \odot z_t \odot (1 - z_t)],
    /// \end{align*}
    /// by the theorem, update gate derivation.
    /// \end{proof}
    ///
    /// The result is:
    /// \begin{align*}
    /// \frac{\partial L}{\partial \mathbf{h}_{t-1}} &= g_{t} \odot z_{t}\\
    /// &+ U^\intercal [\mathbf{g}_t \odot (1 - z_t) \odot (1 - \tilde{h}_t^2)] \odot \mathbf{r}_t \\
    /// &+ U_r^\intercal (\mathbf{U}^{\intercal} [\mathbf{g}_t \odot (1 - z_t) \odot (1 - \tilde{h}_t^2)] \\
    /// &\odot \mathbf{h}_{t-1} \odot \mathbf{r}_t \odot (1 - \mathbf{r}_t)) \\
    /// &+ U_z^\intercal [g_t \odot (h_{t-1} - \tilde{h_t}) \odot z_t \odot (1 - z_t)],
    /// \end{align*}
    /// by the subsitution.
    /// ```
    auto Gru::backward_step(
        const GruCache& cache,
        const Matrix<float>& grad_hidden
    ) -> std::pair<Matrix<float>, Matrix<float>> {
        if (grad_hidden.rows() != cache.hidden.rows() || grad_hidden.cols() != this->d_hidden) {
            throw std::runtime_error("gru backward shape mismatch");
        }

        auto rows = cache.hidden.rows();
        auto grad_input = zeros(rows, cache.input.cols());
        auto grad_prev_hidden = zeros(rows, this->d_hidden);
        auto grad_update_pre = zeros(rows, this->d_hidden);
        auto grad_reset = zeros(rows, this->d_hidden);
        auto grad_candidate_pre = zeros(rows, this->d_hidden);

        for (std::size_t row = 0; row < rows; ++row) {
            for (std::size_t j = 0; j < this->d_hidden; ++j) {
                auto grad = grad_hidden[row, j];
                auto update = cache.update[row, j];
                auto candidate = cache.candidate[row, j];
                auto hidden = cache.hidden[row, j];
                auto grad_update = grad * (hidden - candidate);
                auto grad_candidate = grad * (1.0f - update);
                grad_prev_hidden[row, j] += grad * update;
                grad_update_pre[row, j] = grad_update * update * (1.0f - update);
                grad_candidate_pre[row, j] = grad_candidate * (1.0f - candidate * candidate);
            }
        }

        auto grad_candidate_input = 
            this->new_gate
            .input_transform
            .backward(cache.input, grad_candidate_pre);
        add_inplace(grad_input, grad_candidate_input);

        auto reset_hidden = zeros(rows, this->d_hidden);
        for (std::size_t row = 0; row < rows; ++row) {
            for (std::size_t j = 0; j < this->d_hidden; ++j) {
                reset_hidden[row, j] = cache.reset[row, j] * cache.hidden[row, j];
            }
        }
        auto grad_reset_hidden = 
            this->new_gate
            .hidden_transform
            .backward(reset_hidden, grad_candidate_pre);
        for (std::size_t row = 0; row < rows; ++row) {
            for (std::size_t j = 0; j < this->d_hidden; ++j) {
                grad_reset[row, j] += grad_reset_hidden[row, j] * cache.hidden[row, j];
                grad_prev_hidden[row, j] += grad_reset_hidden[row, j] * cache.reset[row, j];
            }
        }

        auto grad_reset_pre = zeros(rows, this->d_hidden);
        for (std::size_t row = 0; row < rows; ++row) {
            for (std::size_t j = 0; j < this->d_hidden; ++j) {
                auto reset = cache.reset[row, j];
                grad_reset_pre[row, j] = grad_reset[row, j] * reset * (1.0f - reset);
            }
        }

        auto grad_reset_input = 
            this->reset_gate
            .input_transform
            .backward(cache.input, grad_reset_pre);
        grad_reset_hidden = 
            this->reset_gate
            .hidden_transform
            .backward(cache.hidden, grad_reset_pre);
        add_inplace(grad_input, grad_reset_input);
        add_inplace(grad_prev_hidden, grad_reset_hidden);

        auto grad_update_input =
            this->update_gate
            .input_transform
            .backward(cache.input, grad_update_pre);
        auto grad_update_hidden =
            this->update_gate
            .hidden_transform
            .backward(cache.hidden, grad_update_pre);
        add_inplace(grad_input, grad_update_input);
        add_inplace(grad_prev_hidden, grad_update_hidden);

        return {std::move(grad_input), std::move(grad_prev_hidden)};
    }

    /// Reset all Gradients to zero.
    void Gru::zero_grad() {
        this->update_gate.zero_grad();
        this->reset_gate.zero_grad();
        this->new_gate.zero_grad();
    }
}
