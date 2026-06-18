"""Basic usage example for llm-router."""
import asyncio
from llm_router import LLMRouter, RouterConfig, ProviderConfig

async def main():
    config = RouterConfig(
        providers=[
            ProviderConfig(
                name="openai",
                api_key="sk-...",  # Set via OPENAI_API_KEY env var
                models=["gpt-3.5-turbo"],
                cost_per_input_token=0.0015,
                cost_per_output_token=0.002,
            ),
            ProviderConfig(
                name="anthropic",
                api_key="sk-ant-...",  # Set via ANTHROPIC_API_KEY env var
                models=["claude-3-haiku"],
                cost_per_input_token=0.00025,
                cost_per_output_token=0.00125,
            ),
        ],
        strategy="latency",
    )

    async with LLMRouter(config=config) as router:
        response = await router.complete(
            messages=[{"role": "user", "content": "Hello! What can you do?"}],
            model="gpt-3.5-turbo",
        )
        print(f"Response: {response.content}")
        print(f"Provider: {response.provider}")
        print(f"Latency: {response.latency_ms:.2f}ms")
        print(f"Cost: ${response.cost_usd:.6f}")
        print(f"Tokens: {response.usage.total_tokens}")

if __name__ == "__main__":
    asyncio.run(main())
