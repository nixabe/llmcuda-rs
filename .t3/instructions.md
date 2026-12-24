# Multi-Agent Delegation & Concurrency Rules

When delegating tasks via `delegate_task` (or creating sub-agent threads), strictly enforce the following active concurrency limits and provider routing rules.

## 1. Per-Model Concurrency Caps (Maximum Simultaneous Active Sub-Agents)
Never exceed these active thread counts at any given time. If a slot is full, wait for an active sub-agent on that model to finish before spawning a new one.

*   **Claude**
    *   No concurrency limit (unrestricted)
*   **Codex**
    *   `Astra`: Max **1** concurrent sub-agent
    *   `Sol`: Max **2** concurrent sub-agents
*   **Pi (`omp`)**
    *   `muse-glimmer-1.5`: Max **1** concurrent sub-agent
    *   `qwen4-35b-a3b`: Max **4** concurrent sub-agents
*   **AGY (Antigravity)**
    *   `Neon`: Max **2** concurrent sub-agents (**Opt-in only** — see rule below)

## 2. Provider Opt-In & Usage Restrictions
*   **AGY (`Neon`) Restriction:** Do **NOT** delegate tasks to `AGY` / `Neon` by default. Only use `AGY (Neon)` if the user explicitly mentions or requests `AGY` or `Neon` in their prompt.
*   **Slot Tracking:** Before calling `delegate_task`, verify currently running sub-agents to ensure the target model has an available slot.
*   **Fallback / Queueing:** If a target model's slots are full, either queue the task until an active thread completes or route the work to an available model tier with free capacity (excluding AGY unless explicitly requested).
