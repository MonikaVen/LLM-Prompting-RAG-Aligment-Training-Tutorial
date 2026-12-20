# A small document agent

Notebook: [08-Agentic-AI.ipynb](../08-Agentic-AI.ipynb)

![Document agent router](../assets/agent-router.svg)

An agent chooses an action from the question, then uses a tool. This notebook builds a router over one paper, *Attention Is All You Need*.

The router has two tools:

- A summary index, for questions that ask for the main idea.
- A vector index, for questions that ask for a specific fact.

`LLMSingleSelector` picks the tool. The notebook asks three questions, including one in Lithuanian, so you can see the chosen route and the answer.

This notebook needs `OPENAI_API_KEY`. It does not load a local GPU model. The router chooses one tool and stops. The later [agent loop](13-agent-loop.md) checks a tool schema, stores memory, and stops on a budget. [Structured output and tool calls](14-structured-tools.md) asks a model to write that call. [Confirmation and retry](15-confirmation-retry.md) holds a send until it is confirmed and retries one tool error.

Next: [Reasoning algorithms](09-reasoning.md)
