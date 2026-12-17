#pragma once

namespace roboverse {

constexpr int kAttentionHeadDim = 64;

// Causal scaled dot-product attention. All tensors are heads x seq x kAttentionHeadDim.
void attention_causal(const float* q, const float* k, const float* v, float* out, int heads,
                      int seq);

}  // namespace roboverse
