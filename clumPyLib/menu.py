from simple_term_menu import TerminalMenu
from typing import Literal

def select_option(options: list[str], prompt: str = "") -> str:
    """Generic terminal menu selection."""
    terminal_menu = TerminalMenu(options, title=prompt)
    menu_entry_index = terminal_menu.show()
    selection = options[menu_entry_index]
    print(f'You have selected {selection}')
    return selection

def menu_main() -> Literal["yes", "no"]:
    """Ask user if they want to continue."""
    return select_option(["yes", "no"], prompt="Select an answer:")

def HR_instrument()-> Literal["HR", "Instrument"]:
    """Choose between HR and Instrument."""
    return select_option(["HR", "Instrument"], prompt="Select observation type:")

def choose_color()-> Literal["R", "G", "B"]:
    """Choose a color: R, G, or B."""
    return select_option(["R", "G", "B"], prompt="Select a color:")

def choose_telescope() -> Literal["JWST_SW", "JWST_LW", "HST_ACS", "HST_WFC3"]:
    """Choose a telescope."""
    return select_option(["JWST_SW", "JWST_LW", "HST_ACS", "HST_WFC3"], prompt="Select a telescope:")

def choose_filter(telescope: str) -> str:
    """Choose a filter based on the selected telescope."""
    filters_dict = {
        "JWST_SW": ["F090W", "F150W", "F200W", "F115W"],
        "JWST_LW": ["F277W", "F356W", "F444W", "F410M"],
        "HST_WFC3": ["F105W", "F125W", "F160W"],
        "HST_ACS": ["F435W", "F606W", "F814W"]
    }
    if telescope not in filters_dict:
        raise ValueError(f"Unknown telescope: {telescope}")
    return select_option(filters_dict[telescope], prompt=f"Select a filter for {telescope}:")
