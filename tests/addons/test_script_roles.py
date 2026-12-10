import unicodedata

import pytest

from vizipvoice_addons import script_roles


def test_nfd_parse_roles_and_apply_cast_round_trip():
    nfc_script = "Hùng: [trầm] Xin chào.\nThảo: [nhấn] Chào anh!\nTiếp tục lời Thảo."
    nfd_script = unicodedata.normalize("NFD", nfc_script)

    roles_nfd = script_roles.parse_roles(nfd_script)
    assert roles_nfd == ["Hùng", "Thảo"]
    assert all(unicodedata.is_normalized("NFC", r) for r in roles_nfd)

    nfd_cast = {
        unicodedata.normalize("NFD", "Hùng"): "Alpha",
        unicodedata.normalize("NFD", "Thảo"): "Beta",
    }
    nfc_cast = {"Hùng": "Alpha", "Thảo": "Beta"}

    out_from_nfd_cast = script_roles.apply_cast(nfc_script, nfd_cast)
    out_from_nfd_both = script_roles.apply_cast(nfd_script, nfd_cast)
    out_from_nfc_cast = script_roles.apply_cast(nfd_script, nfc_cast)

    expected = "[voice=Alpha] [trầm] Xin chào.\n[voice=Beta] [nhấn] Chào anh!\n[voice=Beta] Tiếp tục lời Thảo."
    assert out_from_nfd_cast == expected
    assert out_from_nfd_both == expected
    assert out_from_nfc_cast == expected


def test_nfd_and_nfc_duplicate_roles_and_cast_keys_collide_cleanly():
    mixed_script = (
        unicodedata.normalize("NFD", "Hùng: Câu một.")
        + "\n"
        + unicodedata.normalize("NFC", "Hùng: Câu hai.")
    )
    assert script_roles.parse_roles(mixed_script) == ["Hùng"]

    # When both NFD and NFC keys exist in cast, exact NFC key wins regardless of insertion order
    nfd_key = unicodedata.normalize("NFD", "Hùng")
    nfc_key = unicodedata.normalize("NFC", "Hùng")
    cast_a = {nfd_key: "OldVoice", nfc_key: "Alpha"}
    cast_b = {nfc_key: "Alpha", nfd_key: "OldVoice"}
    assert script_roles.apply_cast(mixed_script, cast_a) == "[voice=Alpha] Câu một.\n[voice=Alpha] Câu hai."
    assert script_roles.apply_cast(mixed_script, cast_b) == "[voice=Alpha] Câu một.\n[voice=Alpha] Câu hai."

    with pytest.raises(KeyError) as exc:
        script_roles.apply_cast(unicodedata.normalize("NFD", "Hùng: A\nThảo: B"), {nfd_key: "Alpha"})
    assert exc.value.args[0] == ["Thảo"]


def test_role_of_redos_linear_time_on_whitespace_lines():
    import time

    assert script_roles._role_of("  Hùng  :   Xin chào  ") == ("Hùng", "Xin chào  ")
    assert script_roles._role_of("   : hello") is None

    n = 24000
    for line in (" " * n, "a" + " " * n, "a b" + " " * n):
        t0 = time.perf_counter()
        assert script_roles._role_of(line) is None
        dt = time.perf_counter() - t0
        assert dt < 0.05, f"ReDoS regression in script_roles._role_of: {dt:.4f}s"
