"""Advanced routing example with multiple strategies and failover."""
import asyncio
from llm_router import LLMRouter, RouterConfig, ProviderConfig, RoutingStrategyType
from llm_router.config import BudgetConfig

async def main():
    config = RouterConfig(
        providers=[
            ProviderConfig(
                name="openai", api_key="",
                models=["gpt-4"], priority=1, weight=3.0,
                cost_per_input_token=0.01, cost_per_output_token=0.03,
                max_requests_per_minute=100,
            ),
            ProviderConfig(
                name="anthropic", api_key="",
                models=["claude-3-opus"], priority=2, weight=2.0,
                cost_per_input_token=0.008, cost_per_output_token=0.024,
                max_requests_per_minute=80,
            ),
            ProviderConfig(
                name="gemini", api_key="",
                models=["gemini-pro"], priority=3, weight=1.0,
                cost_per_input_token=0.001, cost_per_output_token=0.002,
                max_requests_per_minute=200,
            ),
        ],
        strategy="priority_failover",
        budget=BudgetConfig(daily_budget_usd=50.0),
    )

    async with LLMRouter(config=config) as router:
        for strategy_name in ("latency", "cost", "priority_failover", "round_robin", "weighted_random"):
            router.config.strategy = strategy_name
            response = await router.complete(
                messages=[{"role": "user", "content": "Explain quantum computing"}],
                model="gpt-4",
            )
            print(f"[{strategy_name}] Routed to: {response.provider} | Cost: ${response.cost_usd:.6f}")

        print("\nProvider Statuses:")
        for status in router.get_all_statuses():
            print(f"  {status.name}: available={status.available}, "
                  f"requests={status.request_count}, errors={status.error_count}")

if __name__ == "__main__":
    asyncio.run(main())
