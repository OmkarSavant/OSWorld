"""
Tests for GeminiCUAAgent action conversion logic.

Validates that all 13 Gemini computer-use actions are correctly
translated to pyautogui commands with proper coordinate denormalization.
"""

import os
import sys

# Ensure repo root is on the path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

# Set a dummy API key so the agent can be constructed without a real key
os.environ["GEMINI_API_KEY"] = "test-dummy-key"


class FakeEnv:
    """Minimal fake environment for testing."""
    pass


def make_agent(screen_width=1920, screen_height=1080):
    from mm_agents.gemini_cua_agent import GeminiCUAAgent
    return GeminiCUAAgent(
        env=FakeEnv(),
        screen_width=screen_width,
        screen_height=screen_height,
    )


def test_denormalize():
    agent = make_agent(1920, 1080)
    # 500/1000 * 1920 = 960
    assert agent._denormalize_x(500) == 960
    # 500/1000 * 1080 = 540
    assert agent._denormalize_y(500) == 540
    # Edge cases
    assert agent._denormalize_x(0) == 0
    assert agent._denormalize_y(0) == 0
    assert agent._denormalize_x(999) == int(999 / 1000 * 1920)  # 1918
    assert agent._denormalize_y(999) == int(999 / 1000 * 1080)  # 1079
    print("  PASS: denormalize")


def test_click_at():
    agent = make_agent()
    code = agent._convert_action_to_pyautogui("click_at", {"x": 500, "y": 250})
    assert "pyautogui.click(960, 270)" in code
    print("  PASS: click_at")


def test_hover_at():
    agent = make_agent()
    code = agent._convert_action_to_pyautogui("hover_at", {"x": 100, "y": 100})
    assert "pyautogui.moveTo(192, 108)" in code
    print("  PASS: hover_at")


def test_type_text_at():
    agent = make_agent()
    code = agent._convert_action_to_pyautogui("type_text_at", {
        "x": 500, "y": 500,
        "text": "hello",
        "press_enter": True,
        "clear_before_typing": True,
    })
    assert "pyautogui.click(960, 540)" in code
    assert "pyautogui.hotkey('ctrl', 'a')" in code
    assert "pyautogui.press('h')" in code
    assert "pyautogui.press('e')" in code
    assert "pyautogui.press('l')" in code
    assert "pyautogui.press('o')" in code
    # Last press('enter') for press_enter=True
    lines = code.strip().split("\n")
    assert lines[-1] == "pyautogui.press('enter')"
    print("  PASS: type_text_at")


def test_scroll_document():
    agent = make_agent()
    code = agent._convert_action_to_pyautogui("scroll_document", {"direction": "up"})
    assert "pyautogui.scroll(5)" in code

    code = agent._convert_action_to_pyautogui("scroll_document", {"direction": "down"})
    assert "pyautogui.scroll(-5)" in code

    code = agent._convert_action_to_pyautogui("scroll_document", {"direction": "left"})
    assert "pyautogui.hscroll(-5)" in code

    code = agent._convert_action_to_pyautogui("scroll_document", {"direction": "right"})
    assert "pyautogui.hscroll(5)" in code
    print("  PASS: scroll_document")


def test_scroll_at():
    agent = make_agent()
    code = agent._convert_action_to_pyautogui("scroll_at", {
        "x": 500, "y": 500, "direction": "down", "magnitude": 10,
    })
    assert "pyautogui.scroll(-10, x=960, y=540)" in code

    code = agent._convert_action_to_pyautogui("scroll_at", {
        "x": 250, "y": 250, "direction": "right", "magnitude": 3,
    })
    assert "pyautogui.hscroll(3, x=480, y=270)" in code
    print("  PASS: scroll_at")


def test_key_combination():
    agent = make_agent()
    code = agent._convert_action_to_pyautogui("key_combination", {"keys": "Control+A"})
    assert "pyautogui.hotkey('ctrl', 'a')" in code

    code = agent._convert_action_to_pyautogui("key_combination", {"keys": "Alt+ArrowLeft"})
    assert "pyautogui.hotkey('alt', 'left')" in code

    code = agent._convert_action_to_pyautogui("key_combination", {"keys": "Shift+Enter"})
    assert "pyautogui.hotkey('shift', 'enter')" in code
    print("  PASS: key_combination")


def test_drag_and_drop():
    agent = make_agent()
    code = agent._convert_action_to_pyautogui("drag_and_drop", {
        "x": 100, "y": 100,
        "destination_x": 500, "destination_y": 500,
    })
    assert "pyautogui.moveTo(192, 108)" in code
    assert "pyautogui.dragTo(960, 540" in code
    print("  PASS: drag_and_drop")


def test_wait_5_seconds():
    agent = make_agent()
    code = agent._convert_action_to_pyautogui("wait_5_seconds", {})
    assert "time.sleep(5)" in code
    print("  PASS: wait_5_seconds")


def test_open_web_browser():
    agent = make_agent()
    code = agent._convert_action_to_pyautogui("open_web_browser", {})
    assert "google-chrome" in code
    assert "subprocess.Popen" in code
    print("  PASS: open_web_browser")


def test_go_back():
    agent = make_agent()
    code = agent._convert_action_to_pyautogui("go_back", {})
    assert "pyautogui.hotkey('alt', 'left')" in code
    print("  PASS: go_back")


def test_go_forward():
    agent = make_agent()
    code = agent._convert_action_to_pyautogui("go_forward", {})
    assert "pyautogui.hotkey('alt', 'right')" in code
    print("  PASS: go_forward")


def test_navigate():
    agent = make_agent()
    code = agent._convert_action_to_pyautogui("navigate", {"url": "https://example.com"})
    # Should open address bar
    assert "pyautogui.hotkey('ctrl', 'l')" in code
    # Should type the URL character by character and press enter
    assert "pyautogui.press('h')" in code
    assert "pyautogui.press('enter')" in code
    print("  PASS: navigate")


def test_search():
    agent = make_agent()
    code = agent._convert_action_to_pyautogui("search", {"query": "test query"})
    assert "pyautogui.hotkey('ctrl', 'l')" in code
    assert "pyautogui.press('t')" in code
    assert "pyautogui.press('enter')" in code
    print("  PASS: search")


def test_unknown_action():
    agent = make_agent()
    code = agent._convert_action_to_pyautogui("nonexistent_action", {})
    assert code is None
    print("  PASS: unknown_action returns None")


def test_different_screen_sizes():
    """Verify denormalization works correctly at different resolutions."""
    agent_1440 = make_agent(1440, 900)
    code = agent_1440._convert_action_to_pyautogui("click_at", {"x": 500, "y": 500})
    assert "pyautogui.click(720, 450)" in code

    agent_1280 = make_agent(1280, 720)
    code = agent_1280._convert_action_to_pyautogui("click_at", {"x": 500, "y": 500})
    assert "pyautogui.click(640, 360)" in code
    print("  PASS: different_screen_sizes")


def test_reset():
    agent = make_agent()
    # Simulate some state
    agent.contents = [{"fake": "data"}]
    agent.thoughts = ["thought"]
    agent.actions = ["action"]
    agent.observations = ["obs"]

    agent.reset()

    assert agent.contents == []
    assert agent.thoughts == []
    assert agent.actions == []
    assert agent.observations == []
    print("  PASS: reset")


if __name__ == "__main__":
    print("Testing GeminiCUAAgent action conversion...\n")

    test_denormalize()
    test_click_at()
    test_hover_at()
    test_type_text_at()
    test_scroll_document()
    test_scroll_at()
    test_key_combination()
    test_drag_and_drop()
    test_wait_5_seconds()
    test_open_web_browser()
    test_go_back()
    test_go_forward()
    test_navigate()
    test_search()
    test_unknown_action()
    test_different_screen_sizes()
    test_reset()

    print("\nAll 17 tests passed!")
