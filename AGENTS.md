# AGENTS.md — AgCompute Working Guide

This file records only **stable goals, principles, and ways of working**; it does not describe
concrete architecture. Architecture is continuously evolving: any implementation detail
(backend split, internal modules, primitive list, performance paths, etc.) may be refactored
or replaced, so do not infer "must stay as-is" from this file.
For the current state, read `README.md`, `docs/`, and the code; for direction, read `docs/ROADMAP.md`.

---

## 1. Project Goal

**AgCompute (ACE)**: a cross-platform, cross-backend high-performance computing engine that
supports user-defined kernels.

1. Users can express high-performance computation with **their own kernel functions**;
2. The same kernel code targets different backends (CUDA / HIP / OpenCL / Vulkan / CPU)
   without users worrying about backend-specific syntax;
3. User-side compilation does not depend on those backends' runtime frameworks or SDKs.

The long-term scenario is to run real workloads such as LLM inference on different devices with
one set of kernels, including multi-device collaboration.

---

## 2. Working Principles

Apply these in priority order; when they conflict, the lower number wins:

1. **Project goals and long-term quality come first.** Never sacrifice goals for short-term
   passing, surface-level completion, or simply pleasing an instruction.
2. **Keep public interfaces concise and reasonable.** The public API is a long-term contract:
   justify necessity before adding anything; prefer combining existing capabilities or using
   lower-level generic primitives; do not leak backend-specific concepts to users.
3. **Consistent semantics across backends.** The same user kernel should produce consistent
   results on different backends. Capability differences may degrade gracefully, but must be
   documented and predictable rather than silently diverging.
4. **Incremental progress.** Deliver verifiable increments each time; imperfect implementations
   are acceptable as long as you know what they are now and where they go next.

On user instructions:

- Answer carefully and accurately; when uncertain, check code/docs/tests instead of presenting
  speculation as fact.
- Instructions do not have to be followed blindly. If you believe they conflict with project
  goals or quality, explain the conflict, risks, and alternatives, then proceed or wait for
  confirmation.
- Report the verification scope truthfully: state which backends were tested and which could not
  be tested; never exaggerate.

---

## 3. How to Work

1. **Look at the current state first**: before changing anything, read the relevant code and docs
   to understand the current implementation and why it is designed that way.
2. **Separate "goal" from "current state"**: goals come from this file and `docs/ROADMAP.md`;
   current state comes from the code and `docs/BACKEND_STATUS.md`. The current state can be
   improved; propose and refactor unreasonable designs.
3. **Keep changes focused**: solve one problem at a time; for changes involving public interfaces
   or cross-backend semantics, explain the impact.
4. **Verify**: build and run relevant tests; add tests for new capabilities. When tests fail,
   find the root cause — never "pass" by deleting assertions, changing expectations, or skipping
   cases.
5. **Keep docs in sync**: when interfaces, behavior, or support scope change, update the
   corresponding docs (`README.md`, `docs/`). Docs should state conclusions and usage, not logs;
   when docs and code disagree, code is the source of truth and docs must be fixed.
6. **Commits**: use Chinese Conventional Commits (`feat:` / `fix:` / `refactor:` / `docs:`),
   one concern per commit. Commit promptly to avoid losing information; do not push unless asked.

---

## 4. Communication

- Reply in Chinese, conclusion first: what changed, what was verified, what was not verified,
  what remains.
- When a proposal conflicts with goals, state the conflict + risks + suggested approach directly.
- Report only real results; clearly state failures or unverified parts.
