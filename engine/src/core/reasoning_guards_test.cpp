// src/core/reasoning_guards_test.cpp - unit tests for InternalCusumGuard, EatMonitor, and ThinkSpanTracker.
#include "strata/core/reasoning_guards.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

using namespace strata::core;

namespace {

int g_fail = 0;

void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        ++g_fail;
    }
}

void test_shannon_entropy() {
    // 1. Uniform over 4 classes -> ln(4)
    const float u4[4] = {1.0f, 1.0f, 1.0f, 1.0f};
    const float hu4 = EatMonitor::shannon_entropy_f32(u4, 4);
    check(std::fabs(hu4 - std::log(4.0f)) < 1e-5f, "uniform 4-class entropy == ln(4)");

    // 2. Peaked delta -> ~0.0
    const float peak[4] = {50.0f, -50.0f, -50.0f, -50.0f};
    const float hp = EatMonitor::shannon_entropy_f32(peak, 4);
    check(hp < 1e-5f, "peaked entropy == 0");

    // 3. Binary equal -> ln(2), invariant under constant shift
    const float b2[2] = {1234.5f, 1234.5f};
    const float hb2 = EatMonitor::shannon_entropy_f32(b2, 2);
    check(std::fabs(hb2 - std::log(2.0f)) < 1e-5f, "shifted binary entropy == ln(2)");
}

void test_eat_monitor() {
    ReasoningGuardConfig cfg;
    cfg.eat_enable = true;
    cfg.eat_var_thresh = 0.05f;
    cfg.eat_ema_alpha = 0.50f;

    EatMonitor m;
    m.reset(cfg);
    // Probe 1 never triggers
    check(!m.observe(2.50f), "EAT does not trigger on probe 1");
    // High variance probe 2 (diff = 1.5 -> var = 2.25 >= 0.05)
    check(!m.observe(1.00f), "EAT does not trigger on high-variance probe 2");
    // Converged low-variance probes -> triggers
    bool fired = false;
    for (int i = 0; i < 8; ++i) {
        if (m.observe(0.42f)) {
            fired = true;
            break;
        }
    }
    check(fired && m.triggered, "EAT triggers once virtual-</think> entropy stabilizes");
}

void test_cusum_guard() {
    ReasoningGuardConfig cfg;
    cfg.cusum_enable = true;
    cfg.cusum_thresh = 6.0f;
    cfg.cusum_min_think = 32;

    InternalCusumGuard g;
    g.reset(cfg);

    // Phase 1: diverse hidden states + high entropy -> should NOT trigger
    const size_t D = 64;
    std::vector<float> h(D);
    for (int step = 0; step < 60; ++step) {
        for (size_t i = 0; i < D; ++i) {
            h[i] = std::sin((float) (step * 13 + i * 7)) + 0.5f * std::cos((float) (step * 29 - i * 3));
        }
        check(!g.observe(h.data(), D, 1.8f, step + 1), "CUSUM does not trip on diverse thinking");
    }

    // Phase 2: period-4 hidden-state lock-in + entropy collapse
    std::vector<std::vector<float>> cycle(4, std::vector<float>(D));
    for (int c = 0; c < 4; ++c) {
        for (size_t i = 0; i < D; ++i) cycle[c][i] = std::sin((float) (c * 17 + i));
    }
    // Before min_think, must NOT trip even if repeating
    g.reset(cfg);
    for (int step = 0; step < 20; ++step) {
        check(!g.observe(cycle[step % 4].data(), D, 0.08f, step + 1), "CUSUM respects min_think_tokens");
    }
    // Past min_think, must trip rapidly
    bool tripped = false;
    for (int step = 20; step < 50; ++step) {
        if (g.observe(cycle[step % 4].data(), D, 0.08f, step + 20)) {
            tripped = true;
            break;
        }
    }
    check(tripped && g.triggered, "CUSUM trips on period-4 lock-in past min_think");
}

void test_think_span_tracker() {
    ReasoningGuardConfig cfg;
    cfg.eat_enable = true;
    cfg.eat_min_think = 4;

    ThinkSpanTracker tr;
    const int32_t prompt_open_think[] = {248045, 100, 248068, 198};
    tr.init_from_prompt(prompt_open_think, 4, cfg);
    check(tr.in_thinking && tr.think_tokens == 0, "prompt ending with <think>\\n starts in_thinking=true");

    // 3 normal tokens + \n\n at token 4 -> arms pending_eat_probe
    tr.on_token(10, cfg);
    tr.on_token(11, cfg);
    tr.on_token(12, cfg);
    check(!tr.pending_eat_probe, "no probe before min_think");
    tr.on_token(271, cfg);
    check(tr.pending_eat_probe && tr.think_tokens == 4, "token 271 (\\n\\n) arms EAT probe at min_think");

    // Consecutive \n (198) + \n (198) also arms probe
    tr.pending_eat_probe = false;
    tr.on_token(198, cfg);
    check(!tr.pending_eat_probe, "single \\n does not arm EAT probe");
    tr.on_token(198, cfg);
    check(tr.pending_eat_probe, "two consecutive \\n tokens arm EAT probe");

    // </think> exits thinking and clears pending probe
    tr.on_token(248069, cfg);
    check(!tr.in_thinking && !tr.pending_eat_probe, "</think> exits thinking cleanly");

    // Prompt with closed <think>...</think> starts outside thinking
    const int32_t prompt_closed[] = {248068, 10, 248069, 198};
    tr.init_from_prompt(prompt_closed, 4, cfg);
    check(!tr.in_thinking, "prompt with closed </think> starts in_thinking=false");
}

}  // namespace

int main() {
    test_shannon_entropy();
    test_eat_monitor();
    test_cusum_guard();
    test_think_span_tracker();
    if (g_fail == 0) {
        std::printf("reasoning_guards_test: ALL PASS\n");
        return 0;
    }
    std::fprintf(stderr, "reasoning_guards_test: %d FAILED\n", g_fail);
    return 1;
}
