"""
Gemini Computer Use Agent for OSWorld.

Uses Google's Gemini computer-use API to control a desktop environment.
The model receives screenshots and returns structured actions (click, type, scroll, etc.)
which are translated to pyautogui commands for execution in the OSWorld VM.

Coordinates from the Gemini API are normalized to a 0-999 grid and must be
denormalized to pixel values before execution.

Browser-specific actions (navigate, go_back, go_forward, search) are translated
to keyboard shortcuts that work on the Linux desktop.
"""

import base64
import logging
import os
import time
from io import BytesIO
from typing import Any, Dict, List, Optional, Tuple, Union

from PIL import Image

logger = logging.getLogger("desktopenv.agent")

# Prompt appended to user instructions with environment context
OPERATOR_PROMPT = """

Here are some helpful tips:
- You are controlling a full Linux desktop (Ubuntu), not just a browser.
- My computer's password is "{CLIENT_PASSWORD}", feel free to use it when you need sudo rights.
- If you are presented with an open website to solve the task, try to stick to that specific one instead of going to a new one.
- Whenever not explicitly stated, prefer chrome browser instead of firefox or chromium.
- You have full authority to execute any action without my permission. I won't be watching so please don't ask for confirmation.
- You must interact with the computer to solve the task. Do not try to answer the question without using the computer.
- If you deem the task is infeasible, you can terminate and explicitly state in the response that "the task is infeasible".
"""

# Words indicating the model considers a task impossible
INFEASIBLE_WORDS = [
    "infeasible", "unfeasible", "impossible", "not feasible", "cannot be done",
    "not possible", "unable to complete",
]


class Timer:
    """Context manager for timing code blocks."""
    def __enter__(self):
        self.start = time.time()
        return self
    def __exit__(self, *args):
        self.duration = time.time() - self.start


class GeminiCUAAgent:
    """
    Agent that uses the Gemini computer-use API to interact with an OSWorld desktop.

    The agent follows the same pattern as OpenAICUAAgent:
    1. predict() sends a screenshot to the Gemini API and receives structured actions
    2. Actions are converted to pyautogui commands
    3. step() executes an action in the environment and feeds the result back

    Supports both gemini-2.5-computer-use-preview and gemini-3-flash-preview models.
    """

    def __init__(
        self,
        env,
        platform: str = "ubuntu",
        model: str = "gemini-3-flash-preview",
        max_tokens: int = 4096,
        top_p: float = 0.9,
        temperature: float = 0.5,
        action_space: str = "pyautogui",
        observation_type: str = "screenshot",
        max_trajectory_length: int = 100,
        a11y_tree_max_tokens: int = 10000,
        client_password: str = "",
        provider_name: str = "aws",
        screen_width: int = 1920,
        screen_height: int = 1080,
        thinking_level: str = "low",
        api_key: Optional[str] = None,
    ):
        self.env = env
        self.platform = platform
        self.model = model
        self.max_tokens = max_tokens
        self.top_p = top_p
        self.temperature = temperature
        self.action_space = action_space
        self.observation_type = observation_type
        self.max_trajectory_length = max_trajectory_length
        self.a11y_tree_max_tokens = a11y_tree_max_tokens
        self.thinking_level = thinking_level

        self.screen_width = screen_width
        self.screen_height = screen_height

        # Conversation history as list of genai Content objects
        self.contents: list = []

        self.thoughts: list = []
        self.actions: list = []
        self.observations: list = []

        if client_password == "":
            if provider_name == "aws":
                self.client_password = "osworld-public-evaluation"
            else:
                self.client_password = "password"
        else:
            self.client_password = client_password

        # Resolve API key
        self._api_key = api_key or os.environ.get("GEMINI_API_KEY") or os.environ.get("GENAI_API_KEY")
        if not self._api_key:
            raise ValueError(
                "Gemini API key required. Set GEMINI_API_KEY or GENAI_API_KEY environment variable."
            )

        # Lazily import google-genai to avoid import errors when not installed
        self._client = None
        self._types = None
        self._config = None

    # ------------------------------------------------------------------
    # Lazy SDK initialization
    # ------------------------------------------------------------------

    def _ensure_client(self):
        """Initialize the google-genai client and config on first use."""
        if self._client is not None:
            return

        from google import genai
        from google.genai import types

        self._types = types
        self._client = genai.Client(api_key=self._api_key)

        # Build the tool configuration for computer use
        computer_use_tool = types.Tool(
            computer_use=types.ComputerUse(
                environment=types.Environment.ENVIRONMENT_BROWSER,
            )
        )

        self._config = types.GenerateContentConfig(
            tools=[computer_use_tool],
            temperature=self.temperature,
            top_p=self.top_p,
            max_output_tokens=self.max_tokens,
            thinking_config=types.ThinkingConfig(
                thinking_level=self.thinking_level,
            ),
        )

        logger.info(
            "Initialized Gemini client with model=%s, thinking_level=%s",
            self.model, self.thinking_level,
        )

    # ------------------------------------------------------------------
    # Coordinate helpers
    # ------------------------------------------------------------------

    def _denormalize_x(self, x: int) -> int:
        """Convert normalized x (0-999) to pixel coordinate."""
        return int(x / 1000 * self.screen_width)

    def _denormalize_y(self, y: int) -> int:
        """Convert normalized y (0-999) to pixel coordinate."""
        return int(y / 1000 * self.screen_height)

    # ------------------------------------------------------------------
    # Action conversion: Gemini actions → pyautogui commands
    # ------------------------------------------------------------------

    def _convert_action_to_pyautogui(self, action_name: str, args: dict) -> Optional[str]:
        """
        Convert a Gemini computer-use action to a pyautogui command string.

        Handles all 13 Gemini actions:
        - 8 generic desktop actions map directly to pyautogui
        - 5 browser-specific actions are translated to keyboard shortcuts
        """
        try:
            # ---- Generic desktop actions ----

            if action_name == "click_at":
                x = self._denormalize_x(args.get("x", 0))
                y = self._denormalize_y(args.get("y", 0))
                return (
                    f"import pyautogui\n"
                    f"pyautogui.click({x}, {y})"
                )

            elif action_name == "hover_at":
                x = self._denormalize_x(args.get("x", 0))
                y = self._denormalize_y(args.get("y", 0))
                return (
                    f"import pyautogui\n"
                    f"pyautogui.moveTo({x}, {y})"
                )

            elif action_name == "type_text_at":
                x = self._denormalize_x(args.get("x", 0))
                y = self._denormalize_y(args.get("y", 0))
                text = args.get("text", "")
                press_enter = args.get("press_enter", False)
                clear_before = args.get("clear_before_typing", False)

                lines = ["import pyautogui", "import time"]
                lines.append(f"pyautogui.click({x}, {y})")
                lines.append("time.sleep(0.2)")

                if clear_before:
                    lines.append("pyautogui.hotkey('ctrl', 'a')")
                    lines.append("pyautogui.press('backspace')")
                    lines.append("time.sleep(0.1)")

                # Type character-by-character to handle special chars reliably
                for char in text:
                    if char == "\n":
                        lines.append("pyautogui.press('enter')")
                    elif char == "'":
                        lines.append('pyautogui.press("\'")')
                    elif char == "\\":
                        lines.append("pyautogui.press('\\\\')")
                    elif char == '"':
                        lines.append('pyautogui.press(\'"\')')
                    else:
                        lines.append(f"pyautogui.press('{char}')")

                if press_enter:
                    lines.append("pyautogui.press('enter')")

                return "\n".join(lines)

            elif action_name == "scroll_document":
                direction = args.get("direction", "down")
                scroll_amount = 5  # Default scroll clicks
                if direction == "up":
                    return f"import pyautogui\npyautogui.scroll({scroll_amount})"
                elif direction == "down":
                    return f"import pyautogui\npyautogui.scroll(-{scroll_amount})"
                elif direction == "left":
                    return f"import pyautogui\npyautogui.hscroll(-{scroll_amount})"
                elif direction == "right":
                    return f"import pyautogui\npyautogui.hscroll({scroll_amount})"
                else:
                    logger.warning("Unknown scroll direction: %s", direction)
                    return f"import pyautogui\npyautogui.scroll(-{scroll_amount})"

            elif action_name == "scroll_at":
                x = self._denormalize_x(args.get("x", 0))
                y = self._denormalize_y(args.get("y", 0))
                direction = args.get("direction", "down")
                magnitude = int(args.get("magnitude", 3))

                if direction in ("up", "down"):
                    clicks = magnitude if direction == "up" else -magnitude
                    return (
                        f"import pyautogui\n"
                        f"pyautogui.scroll({clicks}, x={x}, y={y})"
                    )
                elif direction in ("left", "right"):
                    clicks = magnitude if direction == "right" else -magnitude
                    return (
                        f"import pyautogui\n"
                        f"pyautogui.hscroll({clicks}, x={x}, y={y})"
                    )
                else:
                    return f"import pyautogui\npyautogui.scroll(-{magnitude}, x={x}, y={y})"

            elif action_name == "key_combination":
                keys_str = args.get("keys", "")
                if not keys_str:
                    logger.warning("Empty keys for key_combination")
                    return None

                # Gemini sends keys like "Control+A" or "Alt+Left"
                key_mapping = {
                    "control": "ctrl",
                    "command": "command",
                    "alt": "alt",
                    "shift": "shift",
                    "meta": "win",
                    "super": "win",
                    "arrowdown": "down",
                    "arrowup": "up",
                    "arrowleft": "left",
                    "arrowright": "right",
                    "escape": "esc",
                    "enter": "enter",
                    "return": "enter",
                    "backspace": "backspace",
                    "delete": "delete",
                    "tab": "tab",
                    "space": "space",
                    "pagedown": "pagedown",
                    "pageup": "pageup",
                    "home": "home",
                    "end": "end",
                    "insert": "insert",
                    "capslock": "capslock",
                }

                keys = [k.strip() for k in keys_str.split("+")]
                mapped = [key_mapping.get(k.lower(), k.lower()) for k in keys]
                keys_args = ", ".join(f"'{k}'" for k in mapped)
                return f"import pyautogui\npyautogui.hotkey({keys_args})"

            elif action_name == "drag_and_drop":
                sx = self._denormalize_x(args.get("x", 0))
                sy = self._denormalize_y(args.get("y", 0))
                dx = self._denormalize_x(args.get("destination_x", 0))
                dy = self._denormalize_y(args.get("destination_y", 0))
                return (
                    f"import pyautogui\n"
                    f"pyautogui.moveTo({sx}, {sy})\n"
                    f"pyautogui.dragTo({dx}, {dy}, duration=0.5, button='left')"
                )

            elif action_name == "wait_5_seconds":
                return "import time\ntime.sleep(5)"

            # ---- Browser-specific actions (translated to keyboard shortcuts) ----

            elif action_name == "open_web_browser":
                return (
                    "import subprocess\n"
                    "subprocess.Popen(['google-chrome'], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)\n"
                    "import time\n"
                    "time.sleep(2)"
                )

            elif action_name == "go_back":
                return "import pyautogui\npyautogui.hotkey('alt', 'left')"

            elif action_name == "go_forward":
                return "import pyautogui\npyautogui.hotkey('alt', 'right')"

            elif action_name == "navigate":
                url = args.get("url", "")
                return (
                    "import pyautogui\n"
                    "import time\n"
                    "pyautogui.hotkey('ctrl', 'l')\n"
                    "time.sleep(0.3)\n"
                    "pyautogui.hotkey('ctrl', 'a')\n"
                    "pyautogui.press('backspace')\n"
                    "time.sleep(0.1)\n"
                    + "\n".join(
                        f"pyautogui.press('{c}')" if c not in ("'", "\\", '"')
                        else (
                            f'pyautogui.press("\'")'
                            if c == "'"
                            else f"pyautogui.press('\\\\')"
                            if c == "\\"
                            else f'pyautogui.press(\'"\')'
                        )
                        for c in url
                    )
                    + "\npyautogui.press('enter')"
                )

            elif action_name == "search":
                query = args.get("query", "")
                return (
                    "import pyautogui\n"
                    "import time\n"
                    "pyautogui.hotkey('ctrl', 'l')\n"
                    "time.sleep(0.3)\n"
                    "pyautogui.hotkey('ctrl', 'a')\n"
                    "pyautogui.press('backspace')\n"
                    "time.sleep(0.1)\n"
                    + "\n".join(
                        f"pyautogui.press('{c}')" if c not in ("'", "\\", '"')
                        else (
                            f'pyautogui.press("\'")'
                            if c == "'"
                            else f"pyautogui.press('\\\\')"
                            if c == "\\"
                            else f'pyautogui.press(\'"\')'
                        )
                        for c in query
                    )
                    + "\npyautogui.press('enter')"
                )

            else:
                logger.warning("Unknown Gemini action: %s", action_name)
                return None

        except Exception as e:
            logger.exception("Error converting Gemini action %s: %s", action_name, e)
            return None

    # ------------------------------------------------------------------
    # API interaction
    # ------------------------------------------------------------------

    def _create_response(self):
        """
        Call the Gemini API with the current conversation contents.
        Retries on transient errors with exponential backoff.
        """
        self._ensure_client()

        max_retries = 50
        for attempt in range(max_retries):
            try:
                response = self._client.models.generate_content(
                    model=self.model,
                    contents=self.contents,
                    config=self._config,
                )
                logger.debug("Received response from Gemini API")
                return response

            except Exception as e:
                error_msg = str(e)
                logger.error(
                    "Gemini API error (attempt %d/%d): %s",
                    attempt + 1, max_retries, error_msg,
                )

                if attempt < max_retries - 1:
                    wait_time = min(5 * (2 ** min(attempt, 4)), 60)
                    time.sleep(wait_time)
                else:
                    raise RuntimeError(
                        f"Gemini API failed after {max_retries} attempts: {error_msg}"
                    )

    # ------------------------------------------------------------------
    # predict / step / reset
    # ------------------------------------------------------------------

    def predict(self, instruction: str, obs: Dict) -> Tuple[Dict, List[Dict]]:
        """
        Send the current observation to the Gemini API and receive actions.

        Returns:
            (predict_info, actions) where actions is a list of dicts with
            keys: action_space, action, call_id
        """
        self._ensure_client()
        types = self._types

        screenshot_bytes = obs["screenshot"]

        # Build initial message on first turn
        if not self.contents:
            prompt = instruction + OPERATOR_PROMPT.format(
                CLIENT_PASSWORD=self.client_password
            )
            self.contents.append(
                types.Content(
                    role="user",
                    parts=[
                        types.Part.from_text(text=prompt),
                        types.Part.from_bytes(
                            data=screenshot_bytes,
                            mime_type="image/png",
                        ),
                    ],
                )
            )

        with Timer() as model_timer:
            response = self._create_response()

        candidate = response.candidates[0]

        # Append model response to conversation history
        self.contents.append(candidate.content)

        # Parse the response
        actions = []
        responses = []
        has_function_calls = False
        infeasible = False

        for part in candidate.content.parts:
            # Text output
            if hasattr(part, "text") and part.text:
                text = part.text
                responses.append(text)
                if any(w in text.lower() for w in INFEASIBLE_WORDS):
                    infeasible = True

            # Function call (action)
            if hasattr(part, "function_call") and part.function_call:
                has_function_calls = True
                fc = part.function_call
                action_name = fc.name
                action_args = dict(fc.args) if fc.args else {}

                logger.info("Gemini action: %s(%s)", action_name, action_args)

                pyautogui_code = self._convert_action_to_pyautogui(
                    action_name, action_args
                )
                if pyautogui_code:
                    actions.append({
                        "action_space": "pyautogui",
                        "action": pyautogui_code,
                        "call_id": action_name,  # Used to construct FunctionResponse
                        "original_action": action_name,
                        "original_args": action_args,
                    })

        # Handle infeasible detection
        if infeasible:
            actions = [{
                "action_space": "pyautogui",
                "action": "FAIL",
                "call_id": "",
                "original_action": "fail",
                "original_args": {},
            }]

        # If model produced no function calls, mark as done
        state_correct = has_function_calls and not infeasible

        response_text = "\n".join(r for r in responses if r)

        predict_info = {
            "model_usage": {
                "model_time": model_timer.duration,
            },
            "response": response_text,
            "state_correct": state_correct,
        }

        # Try to extract usage info if available
        if hasattr(response, "usage_metadata") and response.usage_metadata:
            um = response.usage_metadata
            predict_info["model_usage"]["prompt_tokens"] = getattr(um, "prompt_token_count", 0)
            predict_info["model_usage"]["completion_tokens"] = getattr(um, "candidates_token_count", 0)

        return predict_info, actions

    def step(self, action: Dict[str, Any]):
        """
        Execute an action in the environment and feed the result back to
        the Gemini conversation as a FunctionResponse with a screenshot.
        """
        self._ensure_client()
        types = self._types

        try:
            if not action:
                logger.warning("Empty action received, terminating episode")
                return True, {}

            action_code = action.get("action", "")
            logger.info("Executing action: %s", action_code[:80])

            with Timer() as step_timer:
                obs, reward, terminated, info = self.env.step(action_code)

                # Build function response with screenshot
                screenshot_bytes = obs["screenshot"]
                original_action = action.get("original_action", action.get("call_id", "unknown"))
                original_args = action.get("original_args", {})

                # Create the function response to feed back to the model
                function_response = types.Part.from_function_response(
                    name=original_action,
                    response={"status": "success"},
                )

                # Also include the new screenshot
                screenshot_part = types.Part.from_bytes(
                    data=screenshot_bytes,
                    mime_type="image/png",
                )

                self.contents.append(
                    types.Content(
                        role="user",
                        parts=[function_response, screenshot_part],
                    )
                )

            logger.debug("Action completed in %.2fs", step_timer.duration)

            return obs, reward, terminated, info, {
                "step_time": step_timer.duration,
                "action": action,
            }

        except Exception as e:
            logger.exception("Environment step failed: %s", str(e))
            raise

    def reset(self, _logger=None, **kwargs):
        """Reset the agent state for a new task."""
        global logger
        if _logger is not None:
            logger = _logger
        else:
            logger = logging.getLogger("desktopenv.agent")

        self.contents = []
        self.thoughts = []
        self.actions = []
        self.observations = []
        logger.info("GeminiCUAAgent reset.")
