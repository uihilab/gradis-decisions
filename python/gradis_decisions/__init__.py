"""gradis-decisions: flood forecasts hours ahead from a two-dimensional flood simulation's state at the hand-off, with
small decision networks that choose among candidate water surfaces built by deterministic hydraulics.

    from gradis_decisions import Emulator, Domain, State
    emu = Emulator(handoff=30)             # networks for a 5, 10, 15, 20, 25, or 30 min hand-off
    fc = emu.forecast(domain, issue, (h_1h, h_2h), handoff, record, event)
    fc.leads                               # [1, 3, 6, 12, 24, 48] h (those within the event)
    fc.at(6.0)                             # {'h', 'u', 'v', 'pw'}: depth, velocity, P(wet) 6 h after the issue time
"""
from .emulator import Domain, Emulator, Forecast, State

__all__ = ["Domain", "Emulator", "Forecast", "State"]
__version__ = "0.1.0"
