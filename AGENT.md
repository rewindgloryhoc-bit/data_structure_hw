# Agent Coding Standards

Follow these rules before writing, modifying, or planning code changes.

## 1. Reuse Existing Code First
- Search the codebase for existing functions, helpers, and methods with overlapping behavior before writing new ones.
- Reuse or extend existing utilities whenever practical instead of duplicating logic.

## 2. Function Sizing & Granularity
- Do not create new functions or methods shorter than 4 lines unless inline delegation is clearly warranted by the language idiom.
- Major functions or methods may be longer when needed to keep cohesive logic clear and readable.

## 3. Top-Down Ordering
- When introducing multiple functions or methods in a file, place base or lower-level helper functions before the callers or higher-level methods that depend on them.

## 4. Keep Changes Focused (Avoid Over-Engineering)
- Implement only what is requested—avoid speculative abstractions, premature generalization, or unnecessary configuration.
- Suggest defensive measures (such as extra guards, fallbacks, or edge-case hardening) in the response rather than coding them directly unless requested.

## 5. Multi-Step Execution & Confirmation
- When a task spans multiple steps, present the plan and pause for user confirmation before moving to the next step.

## 6. import statements at top of the file should not have space.
