"""Stand-ins for the withheld in-game pause policy (gga/browser.py imports these
for any game that has a reader). Locally we neither strip nor inject anything."""


def without_pause(reader):
    return reader


def pause_input_script(game_id: str) -> str | None:
    return None
