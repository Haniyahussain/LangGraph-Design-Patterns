# LangGraph Design Patterns & Agentic Workflows

This repository serves as a comprehensive technical guide to mastering **LangGraph**. It documents my journey from fundamental state management to advanced multi-agent orchestration patterns, specifically focusing on building robust, reliable, and scalable AI agents.

## 🚀 Overview

LangGraph is a library for building stateful, multi-actor applications with LLMs. This collection explores various architectural patterns required to move beyond simple chatbots and into complex, agentic systems.

## 📂 Learning Path & Patterns

Each directory represents a specific concept or design pattern implemented during my internship:

1.  **First State Graph**: The basics of defining nodes, edges, and state transitions.
2.  **Pydantic**: Implementing structured data validation for state and tool schemas.
3.  **Messages**: Managing `Messages` types and history within a graph.
4.  **Prompts**: Best practices for prompt engineering within agentic nodes.
5.  **Tools & Bindings**: How to equip agents with external functions and API capabilities.
6.  **ReAct Agent**: Implementing the "Reason + Act" pattern for autonomous decision-making.
7.  **Parallelization**: Executing multiple nodes simultaneously to reduce latency and improve efficiency.
8.  **Routing Workflow**: Conditional edges and logic-based path selection.
9.  **Orchestrator-Worker**: A high-level agent delegating specific tasks to specialized worker nodes.
10. **Generator-Evaluator**: A self-correction pattern where one node creates and another critiques/refines.
11. **Memory**: Implementing short-term persistence within agent sessions.
12. **Human-In-The-Loop**: Adding manual approval steps and state-editing capabilities for safety and precision.

## 🛠️ Tech Stack

- **Framework:** LangGraph / LangChain
- **Language:** Python
- **Environment Management:** Python-Dotenv (All API keys are secured and ignored via .gitignore)
