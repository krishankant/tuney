import pytest

from tuney.danger import sounds_dangerous


@pytest.mark.parametrize("text", [
    "The stove is LEAKING gas", "it caught fire", "there's smoke coming out", "I burnt my hand on it",
    "the buckle came loose while I was climbing", "My daughter swallowed a bead", "the fumes made me dizzy",
    "My rope frayed", "the helmet cracked", "it cut my finger, I'm bleeding", "The battery is swollen and hot",
])
def test_danger_is_heard(text):
    assert sounds_dangerous(text)


@pytest.mark.parametrize("text", [
    "", "Where is order 1001?", "The kettle handle came off.", "Can I swap these for a size 10?",
    "Is the gas canister the 230 g size?", "How long is the rope?", "Do you have this helmet in red?",
    "The campfire mug is chipped.", "My firewood bag has a hole", "Is the jacket flameproof?", "I'd like to stop the order",
])
def test_ordinary_messages_are_not(text):
    assert not sounds_dangerous(text)
