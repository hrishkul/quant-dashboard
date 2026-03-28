"""
Registry initialization — builds and returns a fully-populated ToolRegistry.
"""

from tools import ToolRegistry
from tools.db_tools import ALL_TOOLS as DB_TOOLS
from tools.market_tools import ALL_TOOLS as MARKET_TOOLS
from tools.gs_quant_tools import ALL_TOOLS as GS_QUANT_TOOLS


def create_registry() -> ToolRegistry:
    """Create and populate the global tool registry.

    Active analytics runtime is GS Quant + open-data compatible tools.
    Legacy quant-engine tool groups are intentionally excluded.
    """
    registry = ToolRegistry()
    all_tools = (
        DB_TOOLS
        + MARKET_TOOLS
        + GS_QUANT_TOOLS
    )
    for tool in all_tools:
        registry.register(tool)
    return registry


# Singleton instance
default_registry = create_registry()
