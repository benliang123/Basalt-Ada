// src/dense/prompt_experts.cpp - double-buffered H2D staging for off-card routed experts during prompt chunks.
#include "internal.hpp"

#include <algorithm>
#include <vector>

namespace basalt::dense {

bool PromptTierStage::init(int layers, int experts, std::string& err) {
    n_layers = layers;
    n_expert = experts;
    if (cudaStreamCreateWithFlags(&copy, cudaStreamNonBlocking) != cudaSuccess ||
        cudaEventCreateWithFlags(&copied[0], cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&copied[1], cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&done[0], cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&done[1], cudaEventDisableTiming) != cudaSuccess ||
        cudaMalloc(&tabs, (size_t) layers * (size_t) experts * sizeof(unsigned long long)) != cudaSuccess) {
        cudaGetLastError();
        destroy();
        err = "out of memory for the prompt's expert staging";
        return false;
    }
    return true;
}

void PromptTierStage::destroy() {
    if (staging) {
        if (copy) cudaStreamSynchronize(copy);
        cudaFree(staging);
        staging = nullptr;
    }
    for (cudaEvent_t& e : copied) {
        if (e) {
            cudaEventDestroy(e);
            e = nullptr;
        }
    }
    for (cudaEvent_t& e : done) {
        if (e) {
            cudaEventDestroy(e);
            e = nullptr;
        }
    }
    if (copy) {
        cudaStreamDestroy(copy);
        copy = nullptr;
    }
    if (tabs) {
        cudaFree(tabs);
        tabs = nullptr;
    }
    stage_n = 0;
    began = false;
}

bool PromptTierStage::begin(Model& m, cudaStream_t st, std::string& err) {
    core::ExpertTier* tier = m.o.expert_tier;
    if (!tier || !m.tier_experts) return true;
    if (!m.tier_experts->prompt_begin(st, err)) return false;
    if (m.o.expert_stage_experts > 0) tier->shrink();
    tier->settle();
    ram.assign((size_t) n_layers, {});
    int most = 0;
    for (int l = 0; l < n_layers; ++l) {
        int n = 0;
        for (int e = 0; e < n_expert; ++e) n += tier->locate(l, e).dev == nullptr;
        most = std::max(most, n);
    }
    if (most > m.o.expert_stage_experts) {
        if (m.o.expert_stage_experts > 0) tier->grow();
        err = m.o.arch + ": the prompt's staging holds " + std::to_string(m.o.expert_stage_experts) +
              " experts a layer, a layer has " + std::to_string(most) + " off the card";
        return false;
    }
    slot = m.o.expert_stage_slot;
    if (most > 0) {
        stage_n = most;
        // zeroed bytes after the last blob: the products' last loads may read past it
        const size_t bytes = 2 * (size_t) most * (size_t) slot + 4096;
        if (cudaMalloc((void**) &staging, bytes) != cudaSuccess || cudaMemset(staging, 0, bytes) != cudaSuccess) {
            cudaGetLastError();
            if (staging) cudaFree(staging);
            staging = nullptr;
            stage_n = 0;
            if (m.o.expert_stage_experts > 0) tier->grow();
            err = m.o.arch + ": no device memory for the prompt's staging of off-card experts (" +
                  std::to_string(bytes >> 20) + " MiB)";
            return false;
        }
    }
    began = true;
    std::vector<unsigned long long> tab((size_t) n_layers * (size_t) n_expert);
    for (int l = 0; l < n_layers; ++l) {
        int k = 0;
        for (int e = 0; e < n_expert; ++e) {
            const core::ExpertTier::Source s = tier->locate(l, e);
            if (s.dev) {
                tab[(size_t) l * (size_t) n_expert + (size_t) e] = (unsigned long long) (uintptr_t) s.dev;
                continue;
            }
            const uint8_t* hb = tier->host_blob(l, e);
            if (!hb) {
                err = m.o.arch + ": expert " + std::to_string(e) + " of layer " + std::to_string(l) + " has no host blob";
                end(m, st);
                return false;
            }
            tab[(size_t) l * (size_t) n_expert + (size_t) e] =
                (unsigned long long) (uintptr_t) (staging + ((size_t) (l & 1) * (size_t) stage_n + (size_t) k) * (size_t) slot);
            ram[(size_t) l].push_back({k++, hb, (size_t) m.o.expert_blob_bytes});
        }
    }
    if (cudaMemcpyAsync(tabs, tab.data(), tab.size() * sizeof(unsigned long long), cudaMemcpyHostToDevice, st) != cudaSuccess ||
        cudaStreamSynchronize(st) != cudaSuccess) {
        cudaGetLastError();
        err = m.o.arch + ": cannot write the prompt's expert tables";
        end(m, st);
        return false;
    }
    return true;
}

void PromptTierStage::issue(int l) {
    if (!staging) return;
    const int b = l & 1;
    cudaStreamWaitEvent(copy, done[b], 0);
    for (const Staged& x : ram[(size_t) l]) {
        cudaMemcpyAsync(staging + ((size_t) b * (size_t) stage_n + (size_t) x.k) * (size_t) slot, x.host, x.bytes,
                        cudaMemcpyHostToDevice, copy);
    }
    cudaEventRecord(copied[b], copy);
}

void PromptTierStage::start_chunk() {
    if (!staging) return;
    for (int l = 0; l < std::min(2, n_layers); ++l) issue(l);
}

void PromptTierStage::wait_layer(int l, cudaStream_t st) {
    if (staging) cudaStreamWaitEvent(st, copied[l & 1], 0);
}

void PromptTierStage::release_layer(int l, int total_layers, cudaStream_t st) {
    if (!staging) return;
    cudaEventRecord(done[l & 1], st);
    if (l + 2 < total_layers) issue(l + 2);
}

const unsigned long long* PromptTierStage::layer_blobs(int l, int experts) const {
    return tabs + (size_t) l * (size_t) experts;
}

void PromptTierStage::end(Model& m, cudaStream_t st) {
    if (!began) return;
    began = false;
    if (staging) {
        if (st) cudaStreamSynchronize(st);
        cudaStreamSynchronize(copy);
        cudaFree(staging);
        staging = nullptr;
        stage_n = 0;
    }
    if (m.o.expert_stage_experts > 0 && m.o.expert_tier) m.o.expert_tier->grow();
}

}  // namespace basalt::dense
