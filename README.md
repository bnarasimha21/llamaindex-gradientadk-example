# LlamaIndex + Gradient ADK Example

RAG examples using:
- [llama-index-llms-digitalocean-gradientai](https://pypi.org/project/llama-index-llms-digitalocean-gradientai/) - LlamaIndex LLM integration
- [Gradient ADK](https://docs.digitalocean.com/products/gradient/) - Agent Development Kit: provides the `@entrypoint` wrapper and the `trace_*` decorators
- Gradient AI Knowledge Base - Document retrieval for RAG

## Setup

```bash
# Create virtual environment
python -m venv venv
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

## Environment Variables

Create a `.env` file:

```env
GRADIENT_MODEL_ACCESS_KEY=your-model-access-key
DIGITALOCEAN_API_TOKEN=your-api-token
DIGITALOCEAN_KB_ID=your-knowledge-base-uuid
```

## Examples

### Simple Example

Basic RAG with Knowledge Base search and LLM response:

```bash
python simple_example.py
```

### Tool Calling Example

Travel agent with multiple tools (search destinations, compare places, find experiences):

```bash
python tool_calling_example.py
```

## About tracing

Both files decorate functions with `trace_retriever`, `trace_llm` and `trace_tool` from `gradient_adk`. Those decorators only record spans when the agent runs under the Gradient ADK (deployed, or launched with the ADK tooling). Running `python simple_example.py` directly just executes the functions; nothing is sent to a dashboard.

What gets traced:

- `simple_example.py`: the knowledge base search (retriever span), the LLM call (LLM span) and the response formatting (tool span). The LLM span records the call's input and output text; token usage is not attached because the function returns only the text.
- `tool_calling_example.py`: only the tool dispatcher (`tool_execution`) and the model step (`agent_reasoning`). Individual knowledge base lookups are not separate retriever spans. The agent makes one tool-calling round, then one final answer call; it is not a multi-step loop.

## Resources

- [LlamaIndex DigitalOcean GradientAI PyPI](https://pypi.org/project/llama-index-llms-digitalocean-gradientai/)
- [Gradient ADK Documentation](https://docs.digitalocean.com/products/gradient/)
