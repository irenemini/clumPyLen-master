from simple_term_menu import TerminalMenu
from typing import Literal, List

def select_option(options: List[str], prompt: str = "") -> str:
    """
    Display an interactive terminal menu and return the selected option.

    Parameters
    ----------
    options : list of str
        Available menu options.
    prompt : str
        Title displayed above the menu.

    Returns
    -------
    str
        Selected option.

    Raises
    ------
    KeyboardInterrupt
        If the user cancels the menu.
    """
    terminal_menu = TerminalMenu(options, title=prompt)
    menu_entry_index = terminal_menu.show()

    if menu_entry_index is None:
        raise KeyboardInterrupt("Menu selection cancelled by the user.")

    return options[menu_entry_index]


def menu_main() -> Literal["yes", "no"]:
    """
    Ask the user whether to generate a new clump catalogue.
    Return 'yes' to generate new clumps or 'no' to reuse
    an existing catalogue.
    """
    return select_option(["yes", "no"], prompt="Select an answer:")


def include_observed_clumps() -> Literal["yes", "no"]:
    """Ask whether to include observed clumps from the literature."""
    return select_option(
        ["yes", "no"],
        prompt="Include observed clumps from the literature?"
    )

def choose_telescope(telescopes: List[str]) -> str:
    """
    Ask the user to select a telescope or instrument.
    """

    return select_option(
        telescopes,
        prompt="Select a telescope:"
    )

def choose_filter(telescope: str, filters: List[str]) -> str:
    """
    Ask the user to select a filter for the selected instrument.
    """
    
    return select_option(
        filters,
        prompt=f"Select a filter for {telescope}:"
    )
