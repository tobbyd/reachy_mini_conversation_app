import asyncio
import logging
from typing import Any

from reachy_mini_conversation_app.tools.core_tools import Tool, ToolDependencies


logger = logging.getLogger(__name__)


class EnterStandby(Tool):
    """Pause active listening and return to wake word standby without stopping the app."""

    name = "enter_standby"
    description = (
        "Use when the user asks Reachy to stop listening for now, pause the conversation, or wait for the wake word "
        "without shutting down the app. Do not use when the user wants to shut down or put Reachy fully to sleep "
        "(use go_to_sleep for full shutdown)."
    )
    needs_response = False
    parameters_schema = {
        "type": "object",
        "properties": {},
        "required": [],
    }

    async def __call__(self, deps: ToolDependencies, **kwargs: Any) -> dict[str, Any]:
        """Return the conversation gate to wake word standby."""
        if deps.enter_standby is None:
            return {"error": "enter_standby is unavailable in this runtime"}

        logger.info("Tool call: enter_standby")
        try:
            return await asyncio.to_thread(deps.enter_standby)
        except Exception as exc:
            logger.error("enter_standby failed: %s", exc)
            return {"error": f"enter_standby failed: {type(exc).__name__}: {exc}"}
