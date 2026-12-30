from datetime import date
from typing import NamedTuple


class ListedVault(NamedTuple):
    address: str
    hotkey: str
    added_on: date
    replaced_on: date | None


# oldest first: numi signs nothing for any other address
VAULTS: dict[str, list[ListedVault]] = {
    "prod": [
        ListedVault(
            "0x20ca10D50Bd81CB2772a173a66767fAbcfA5C308",
            "5CFh6n8YUPr3ARF5fBLantmEuYKSfpYQBvQ3ZrH8zDGFG1TD",
            added_on=date(2026, 12, 28),
            replaced_on=None,
        ),
    ],
    "test": [
        ListedVault(
            "0x022e7371d763608D63d32810b695B22cb2783B7f",
            "5Eg9EUALyaqXWfFGJ31i6nr1wHDsRmUQzSeQQzToj13FzeKQ",
            added_on=date(2026, 12, 21),
            replaced_on=date(2026, 12, 22),
        ),
        ListedVault(
            "0x054677B71b090750FC1C1968d78860D63a772FA7",
            "5HXVvAPHQkAJSPwoinF9tPVzjw9fVsEy78PQmzNXoWqwXCMM",
            added_on=date(2026, 12, 21),
            replaced_on=None,
        ),
    ],
}


def listed_vault(env: str, address: str) -> ListedVault | None:
    return next((vault for vault in VAULTS[env] if vault.address.lower() == address.lower()), None)
